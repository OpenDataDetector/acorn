"""Training-only hierarchical windows; calibration adjusts their common width."""

import numpy as np


class WindowModel:
    def __init__(self, tables):
        self.tables = tables

    @classmethod
    def fit(cls, values, groups, events, min_count=32, min_events=5):
        tables = []
        for column in range(3):
            keys, indices = np.unique(groups[:, column], return_inverse=True)
            order = np.argsort(indices, kind="stable")
            boundaries = np.r_[0, np.bincount(indices).cumsum()]
            kept, centres, scales = [], [], []
            for i, key in enumerate(keys):
                rows = order[boundaries[i] : boundaries[i + 1]]
                rows = rows[np.isfinite(values[rows]).all(axis=1)]
                if len(rows) < min_count or len(np.unique(events[rows])) < min_events:
                    continue
                low, high = np.quantile(values[rows], [0.005, 0.995], axis=0)
                kept.append(key)
                centres.append((low + high) / 2)
                scales.append(np.maximum((high - low) / 2, 1e-12))
            width = values.shape[1]
            tables.append(
                {
                    "keys": np.asarray(kept, dtype=np.int64),
                    "centre": np.asarray(centres).reshape(-1, width),
                    "scale": np.asarray(scales).reshape(-1, width),
                }
            )
        return cls(tables)

    def score(self, values, groups, direction="window"):
        # Higher is more compatible. Unknown/invalid coordinates remain uncut.
        scores = np.full(values.shape, np.inf)
        levels = np.full(len(values), 3, dtype=np.int8)
        for level, table in enumerate(self.tables):
            if not len(table["keys"]):
                continue
            indices = np.searchsorted(table["keys"], groups[:, level])
            safe = np.minimum(indices, len(table["keys"]) - 1)
            covered = (levels == 3) & (table["keys"][safe] == groups[:, level])
            rows = np.flatnonzero(covered)
            distance = (values[rows] - table["centre"][safe[rows]]) / table["scale"][
                safe[rows]
            ]
            scores[rows] = {
                "window": lambda: -np.abs(distance),
                "lower": lambda: distance,
                "upper": lambda: -distance,
            }[direction]()
            levels[rows] = level
        scores[~np.isfinite(values)] = np.inf
        return scores, levels

    def save(self, path):
        np.savez(
            path,
            **{
                f"{i}_{name}": arr
                for i, table in enumerate(self.tables)
                for name, arr in table.items()
            },
        )

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(
                [
                    {name: data[f"{i}_{name}"] for name in ("keys", "centre", "scale")}
                    for i in range(3)
                ]
            )
