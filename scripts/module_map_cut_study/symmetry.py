"""Feature-wise sufficient-statistic pooling for module-map symmetries."""

import numpy as np


def pool_statistics(stats, groups, signs):
    """Pool original [count, min, max, sum, sumSq] rows in canonical coordinates."""
    stats = np.asarray(stats, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    signs = np.asarray(signs)
    if not np.isin(signs, [-1, 1]).all():
        raise ValueError("Only identity and sign reversal are supported")
    n = int(groups.max()) + 1
    result = np.zeros((n, 5), dtype=np.float64)
    result[:, 1], result[:, 2] = np.inf, -np.inf
    valid = stats[:, 0] > 0
    lo = np.where(signs > 0, stats[:, 1], -stats[:, 2])
    hi = np.where(signs > 0, stats[:, 2], -stats[:, 1])
    np.add.at(result[:, 0], groups, stats[:, 0])
    np.minimum.at(result[:, 1], groups[valid], lo[valid])
    np.maximum.at(result[:, 2], groups[valid], hi[valid])
    np.add.at(result[:, 3], groups, signs * stats[:, 3])
    np.add.at(result[:, 4], groups, stats[:, 4])
    pooled = result[groups]
    low, high = pooled[:, 1].copy(), pooled[:, 2].copy()
    pooled[:, 1] = np.where(signs > 0, low, -high)
    pooled[:, 2] = np.where(signs > 0, high, -low)
    pooled[:, 3] *= signs
    return pooled


def rms_bounds(stats, n=4):
    count, low, high, total, squares = np.asarray(stats, dtype=np.float64).T
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    second = np.divide(squares, count, out=np.zeros_like(total), where=count > 0)
    rms = np.sqrt(np.maximum(0, second - mean * mean))
    return (
        np.where(count > 0, np.maximum(low, mean - n * rms), -np.inf),
        np.where(count > 0, np.minimum(high, mean + n * rms), np.inf),
    )
