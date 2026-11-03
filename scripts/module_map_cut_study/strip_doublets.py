"""Stream pre-triplet doublets with native four-cut and truth-edge semantics."""

import math

import numpy as np
from numba import njit

NAMES = ["z0", "dphi", "phiSlope", "deta", "dr", "dz", "dzdr", "r_phi_slope"]
RANGES = np.array(
    [
        [-2000, 2000],
        [-0.3, 0.3],
        [-0.003, 0.003],
        [-0.5, 0.5],
        [-250, 500],
        [-1000, 1000],
        [-30, 30],
        [-2, 2],
    ],
    dtype=float,
)
VOLUMES = [16, 17, 18, 23, 24, 25, 28, 29, 30]
REGIONS = [
    "Pixel -endcap",
    "Pixel barrel",
    "Pixel +endcap",
    "Short strip -endcap",
    "Short strip barrel",
    "Short strip +endcap",
    "Long strip -endcap",
    "Long strip barrel",
    "Long strip +endcap",
    "Mixed volumes",
]
STAGES = ["All cuts", "Without z0", "Without dphi", "Without phiSlope", "Without deta"]


@njit(cache=True)
def coordinates(xyz):
    result = np.empty((len(xyz), 4))
    for i in range(len(xyz)):
        x, y, z = xyz[i]
        r2 = x * x + y * y
        theta = z / math.sqrt(r2 + z * z)
        result[i] = (
            math.sqrt(r2),
            z,
            math.atan2(y, x),
            0.5 * math.log((1 + theta) / (1 - theta)),
        )
    return result


@njit(cache=True)
def pair_values(a, b):
    dr, dz = b[0] - a[0], b[1] - a[1]
    phi = b[2] - a[2]
    if phi > math.pi:
        phi -= 2 * math.pi
    elif phi < -math.pi:
        phi += 2 * math.pi
    slope, z0, dzdr = 0.0, 0.0, 0.0
    if abs(dr) > 1e-12:
        slope, z0, dzdr = phi / dr, a[1] - a[0] * dz / dr, dz / dr
    return np.array(
        [z0, phi, slope, b[3] - a[3], dr, dz, dzdr, 0.5 * (a[0] + b[0]) * slope]
    )


@njit(cache=True)
def stage_masks(mask):
    return np.array(
        [
            mask == 15,
            (mask | 1) == 15,
            (mask | 2) == 15,
            (mask | 4) == 15,
            (mask | 8) == 15,
        ]
    )


@njit(cache=True)
def bin_index(value, low, high, bins):
    if not math.isfinite(value):
        return bins + 2
    if value < low:
        return 0
    if value >= high:
        return bins + 1
    return 1 + int((value - low) / (high - low) * bins)


@njit(cache=True)
def scan(
    coords,
    offsets,
    pairs,
    bounds,
    present,
    regions,
    layer_ids,
    truth_ptr,
    truth_dst,
    truth_labels,
    ranges,
    bins,
    n_layers,
):
    """Count exact truth adjacency; retain flow bins and all sixteen cut masks."""
    nm = len(bounds)
    counts = np.zeros((nm, 10, 3, 16), np.int64)
    hist = np.zeros((nm, 5, 10, 3, 8, bins + 3), np.int64)
    joint = np.zeros((nm, 10, 3, bins + 3, bins + 3), np.int64)
    layers = np.zeros((nm, n_layers, 3, 16), np.int64)
    for p in range(len(pairs)):
        ma, mb = pairs[p]
        region, layer = regions[p], layer_ids[p]
        for a in range(offsets[ma], offsets[ma + 1]):
            for b in range(offsets[mb], offsets[mb + 1]):
                label = 0
                for t in range(truth_ptr[a], truth_ptr[a + 1]):
                    if truth_dst[t] == b:
                        label = max(label, truth_labels[t])
                values = pair_values(coords[a], coords[b])
                for m in range(nm):
                    if not present[m, p]:
                        continue
                    mask = 0
                    for v in range(4):
                        if bounds[m, p, v, 0] <= values[v] <= bounds[m, p, v, 1]:
                            mask |= 1 << v
                    counts[m, region, label, mask] += 1
                    layers[m, layer, label, mask] += 1
                    if mask == 15:
                        eta_bin = bin_index(values[3], ranges[3, 0], ranges[3, 1], bins)
                        phi_bin = bin_index(values[1], ranges[1, 0], ranges[1, 1], bins)
                        joint[m, region, label, eta_bin, phi_bin] += 1
                    for stage in range(5):
                        required = 15 if stage == 0 else 15 ^ (1 << (stage - 1))
                        if mask & required != required:
                            continue
                        for v in range(8):
                            j = bin_index(values[v], ranges[v, 0], ranges[v, 1], bins)
                            hist[m, stage, region, label, v, j] += 1
    return counts, hist, joint, layers
