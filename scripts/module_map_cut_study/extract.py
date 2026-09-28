"""Bounded-memory reconstruction of triplets accepted by the frozen map."""

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

from .core import target_mask
from .geometry import EXISTING_NAMES, circle_features, safe_slope


class MapIndex:
    def __init__(self, modules, lower, upper):
        self.modules = np.unique(modules)
        self.base = len(self.modules) + 1
        if self.base**3 >= np.iinfo(np.int64).max:
            raise ValueError("module key exceeds int64 capacity")
        compact = np.searchsorted(self.modules, modules)
        keys = self.encode(compact)
        order = np.argsort(keys)
        self.keys = keys[order]
        if np.any(np.diff(self.keys) == 0):
            raise ValueError("duplicate module triplets in frozen map")
        self.lower = lower[order]
        self.upper = upper[order]

    def encode(self, modules):
        return (modules[:, 0] * self.base + modules[:, 1]) * self.base + modules[:, 2]

    @classmethod
    def read(cls, path):
        import uproot

        columns = ["Module1", "Module2", "Module3"]
        low_cols, high_cols = [], []
        for name in EXISTING_NAMES:
            if name.startswith("diff_"):
                low, high = name + "_min", name + "_max"
            else:
                variable, leg = name.rsplit("_", 1)
                low, high = variable + "min_" + leg, variable + "max_" + leg
            low_cols.append(low)
            high_cols.append(high)
        with uproot.open(path) as f:
            tree = f[f.keys()[0]]
            arrays = tree.arrays(columns + low_cols + high_cols, library="np")
        return cls(
            np.column_stack([arrays[c] for c in columns]),
            np.column_stack([arrays[c] for c in low_cols]),
            np.column_stack([arrays[c] for c in high_cols]),
        )


def classify_triplets(supports, edge_pid, edge_target):
    a, b = supports.T
    true = (edge_pid[a] >= 0) & (edge_pid[a] == edge_pid[b])
    target = true & edge_target[a] & edge_target[b]
    return np.where(target, 1, np.where(true, 2, 0)).astype(np.int8)


def reconstruct(
    edge_index, module_id, xyz, module_map, chunk_size=250000, geometry=None
):
    src, dst = np.asarray(edge_index)
    n = len(xyz)
    in_order, out_order = np.argsort(dst, kind="stable"), np.argsort(src, kind="stable")
    ni, no = np.bincount(dst, minlength=n), np.bincount(src, minlength=n)
    ip, op = np.r_[0, ni.cumsum()], np.r_[0, no.cumsum()]
    combinations = ni * no
    cp = np.r_[0, combinations.cumsum()]
    compact = np.searchsorted(module_map.modules, module_id)
    covered = compact < len(module_map.modules)
    covered &= (
        module_map.modules[np.minimum(compact, len(module_map.modules) - 1)]
        == module_id
    )
    compact = np.where(covered, compact, module_map.base - 1)

    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz.T
    r2 = x * x + y * y
    r = np.sqrt(r2)
    # NumPy's vector atan2 differs at map boundaries from the scalar backend.
    phi = np.fromiter(
        (math.atan2(yi, xi) for xi, yi in zip(x, y)), dtype=float, count=n
    )
    # Match the GPU hit-constant calculation, using reconstructed x/y/z in double precision.
    theta = z / np.sqrt(r2 + z * z)
    eta = 0.5 * np.fromiter(
        (math.log(t) for t in (1 + theta) / (1 - theta)), dtype=float, count=n
    )
    dr, dz = r[dst] - r[src], z[dst] - z[src]
    dphi = phi[dst] - phi[src]
    dphi = np.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
    dphi = np.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)
    zr = safe_slope(dz, dr, 1e-12)
    xy = safe_slope(y[dst] - y[src], x[dst] - x[src], 1e-12)
    pair_features = np.column_stack(
        (
            np.where(
                np.abs(dr) > 1e-12, z[src] - safe_slope(r[src] * dz, dr, 1e-12), 0.0
            ),
            dphi,
            safe_slope(dphi, dr, 1e-12),
            eta[dst] - eta[src],
        )
    )
    if geometry is not None:
        r, pair_features = geometry(xyz, np.asarray(edge_index))
        zr = safe_slope(dz, r[dst] - r[src], 1e-12)
    for start in range(0, int(cp[-1]), chunk_size):
        flat = np.arange(start, min(start + chunk_size, cp[-1]))
        middle = np.searchsorted(cp, flat, side="right") - 1
        offset = flat - cp[middle]
        left = in_order[ip[middle] + offset // no[middle]]
        right = out_order[op[middle] + offset % no[middle]]
        hits = np.column_stack((src[left], middle, dst[right]))
        keys = module_map.encode(compact[hits])
        idx = np.searchsorted(module_map.keys, keys)
        mapped = idx < len(module_map.keys)
        mapped &= module_map.keys[np.minimum(idx, len(module_map.keys) - 1)] == keys
        if not mapped.any():
            continue
        left, right, hits, idx = left[mapped], right[mapped], hits[mapped], idx[mapped]
        features = np.column_stack(
            (
                pair_features[left],
                pair_features[right],
                xy[left] - xy[right],
                zr[left] - zr[right],
            )
        )
        accepted = np.all(
            (features >= module_map.lower[idx]) & (features <= module_map.upper[idx]),
            axis=1,
        )
        if accepted.any():
            yield {
                "supports": np.column_stack((left[accepted], right[accepted])),
                "hits": hits[accepted],
                "map_index": idx[accepted],
                "features": features[accepted],
            }


def load_event(path):
    import torch

    torch.set_num_threads(1)
    if str(path).endswith(".gz"):
        import io

        with gzip.open(path, "rb") as f:
            return torch.load(
                io.BytesIO(f.read()), map_location="cpu", weights_only=False
            )
    return torch.load(path, map_location="cpu", weights_only=False)


def audit_event(path, module_map, max_chunks=None, geometry=None):
    start = time.monotonic()
    event = load_event(path)
    loaded = time.monotonic()
    edges = event.edge_index.numpy()
    xyz = np.column_stack([getattr(event, "hit_" + c).numpy() for c in "xyz"])
    mid = event.hit_module_id.numpy()
    supported = np.zeros(edges.shape[1], dtype=bool)
    edge_pid = np.full(edges.shape[1], -1, dtype=np.int64)
    edge_target = np.zeros(edges.shape[1], dtype=bool)
    truth_map = event.track_to_edge_map.numpy()
    found = truth_map >= 0
    edge_pid[truth_map[found]] = event.track_particle_id.numpy()[found]
    edge_target[truth_map[found]] = target_mask(event)[found]
    counts = np.zeros(3, dtype=np.int64)
    pixel_counts = np.zeros(3, dtype=np.int64)
    invalid_physics = 0
    n_chunks = 0
    for batch in reconstruct(edges, mid, xyz, module_map, geometry=geometry):
        supported[batch["supports"].ravel()] = True
        labels = classify_triplets(batch["supports"], edge_pid, edge_target)
        counts += np.bincount(labels, minlength=3)
        pixels = np.all(np.isin(mid[batch["hits"]] >> 48, [16, 17, 18]), axis=1)
        pixel_counts += np.bincount(labels[pixels], minlength=3)
        physics = circle_features(xyz[batch["hits"][pixels]])
        invalid_physics += int((~physics["valid"]).sum())
        n_chunks += 1
        if max_chunks is not None and n_chunks >= max_chunks:
            break
    return {
        "event": str(event.event_id),
        "path": str(path),
        "load_seconds": loaded - start,
        "reconstruction_seconds": time.monotonic() - loaded,
        "n_edges": edges.shape[1],
        "supported_edges": int(supported.sum()),
        "missing_edges": int((~supported).sum()),
        "triplets_fake_target_other": counts.tolist(),
        "pixel_fake_target_other": pixel_counts.tolist(),
        "invalid_pixel_physics": invalid_physics,
        "complete": max_chunks is None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--event", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--kernel", help="PTX extracted from the installed PyMMG library"
    )
    args = parser.parse_args()
    start = time.monotonic()
    module_map = MapIndex.read(args.map)
    print(
        f"Map loaded in {time.monotonic()-start:.2f}s; {len(module_map.keys)} triplets",
        flush=True,
    )
    from .cuda_geometry import InstalledGeometry

    geometry = InstalledGeometry(args.kernel) if args.kernel else None
    result = audit_event(args.event, module_map, geometry=geometry)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if result["missing_edges"]:
        raise SystemExit("Baseline graph reproduction failed; see audit output.")


if __name__ == "__main__":
    main()
