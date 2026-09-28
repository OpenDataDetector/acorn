"""Shared feature definitions for sampled training and complete graph evaluation."""

import numpy as np

from .core import target_mask
from .extract import classify_triplets
from .geometry import PHYSICS_NAMES, circle_features, cross, safe_slope

DOUBLET_NAMES = ["dr", "r_phi_slope", "dzdr", "d0_line"]
DOUBLET_NAMES += [
    f"{name}_{suffix}"
    for name in ("z0", "phiSlope", "r_phi_slope", "d0_line")
    for suffix in ("width", "closest")
]


def pair_values(a, b):
    r1, r2 = np.linalg.norm(a[:, :2], axis=1), np.linalg.norm(b[:, :2], axis=1)
    dr, dz = r2 - r1, b[:, 2] - a[:, 2]
    dphi = np.arctan2(b[:, 1], b[:, 0]) - np.arctan2(a[:, 1], a[:, 0])
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    slope = safe_slope(dphi, dr)
    rz = safe_slope(dz, dr)
    line = safe_slope(
        cross(a[:, :2], b[:, :2]), np.linalg.norm(b[:, :2] - a[:, :2], axis=1)
    )
    z0 = np.where(np.abs(dr) > 1e-9, a[:, 2] - r1 * rz, 0.0)
    return np.column_stack((dr, 0.5 * (r1 + r2) * slope, rz, line)), np.column_stack(
        (z0, slope, 0.5 * (r1 + r2) * slope, line)
    )


def doublet_features(xyz, edges, bottom, top):
    src, dst = edges
    midpoint, _ = pair_values(xyz[src], xyz[dst])
    corners = np.stack(
        [pair_values(a[src], b[dst])[1] for a in (bottom, top) for b in (bottom, top)]
    )
    low, high = corners.min(axis=0), corners.max(axis=0)
    endpoint = np.stack(
        (high - low, np.clip(np.zeros_like(low), low, high)), axis=2
    ).reshape(len(src), -1)
    return np.column_stack((midpoint, endpoint))


def encode_context(context, base):
    result = np.zeros(len(context), dtype=np.int64)
    for column in context.T:
        if (column < 0).any() or (column >= base).any():
            raise ValueError("geometry identifier exceeds encoding base")
        result = result * base + column
    return result


class EventFeatures:
    def __init__(self, event, module_map):
        self.event, self.module_map = event, module_map
        self.edges = event.edge_index.numpy()
        self.xyz = np.column_stack(
            [getattr(event, "hit_" + c).numpy() for c in "xyz"]
        ).astype(float)
        self.modules = event.hit_module_id.numpy()
        self.volume = event.hit_volume_id.numpy().astype(np.int64)
        self.layer = event.hit_layer_id.numpy().astype(np.int64)
        self.edge_pid = np.full(self.edges.shape[1], -1, dtype=np.int64)
        self.edge_target = np.zeros(self.edges.shape[1], dtype=bool)
        self.truth_target = target_mask(event)
        mapped = event.track_to_edge_map.numpy()
        present = mapped >= 0
        self.edge_pid[mapped[present]] = event.track_particle_id.numpy()[present]
        self.edge_target[mapped[present]] = self.truth_target[present]
        self.edge_true = event.edge_y.numpy().astype(bool)
        self.edge_pixel = np.isin(self.volume[self.edges], [16, 17, 18]).all(axis=0)

    def doublets(self, indices=None):
        indices = slice(None) if indices is None else indices
        edges = self.edges[:, indices]
        bottom, top = [
            np.column_stack(
                [getattr(self.event, f"hit_{end}_{c}").numpy() for c in "xyz"]
            )
            for end in ("bottom", "top")
        ]
        compact = np.searchsorted(self.module_map.modules, self.modules[edges.T])
        module_keys = encode_context(compact, self.module_map.base)
        volumes, layers = self.volume[edges.T], self.layer[edges.T]
        groups = np.column_stack(
            (
                module_keys,
                encode_context(volumes * 1024 + layers, 65536),
                encode_context(volumes, 64),
            )
        )
        return dict(
            values=doublet_features(self.xyz, edges, bottom, top),
            groups=groups,
            label=np.where(
                self.edge_target[indices], 1, np.where(self.edge_true[indices], 2, 0)
            ).astype(np.int8),
            pixel=self.edge_pixel[indices],
        )

    def triplets(self, batch):
        hits, idx = batch["hits"], batch["map_index"]
        physics = circle_features(self.xyz[hits])
        low, high = self.module_map.lower[idx], self.module_map.upper[idx]
        width = high - low
        normalized = np.zeros_like(low)
        np.divide(
            2 * batch["features"] - (low + high),
            width,
            out=normalized,
            where=width > 1e-12,
        )
        volumes, layers = self.volume[hits], self.layer[hits]
        groups = np.column_stack(
            (
                idx,
                encode_context(volumes * 1024 + layers, 65536),
                encode_context(volumes, 64),
            )
        )
        return dict(
            existing=normalized.astype(np.float32),
            physics=np.column_stack([physics[name] for name in PHYSICS_NAMES]).astype(
                np.float32
            ),
            context=np.stack((volumes, layers), axis=2).reshape(-1, 6).astype(np.int16),
            groups=groups,
            label=classify_triplets(batch["supports"], self.edge_pid, self.edge_target),
            pixel=np.isin(volumes, [16, 17, 18]).all(axis=1),
        )
