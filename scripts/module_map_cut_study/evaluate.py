"""Exact graph-support scores and independent-event uncertainty summaries."""

import numpy as np
from numba import njit


@njit(cache=True)
def accumulate_scores(graph_scores, supports, scores):
    """Update every method in one pass over shared triplet support."""
    for row in range(len(supports)):
        for leg in range(2):
            edge = supports[row, leg]
            for method in range(scores.shape[1]):
                if scores[row, method] > graph_scores[edge, method]:
                    graph_scores[edge, method] = scores[row, method]


def largest_components(truth_edges, particle_id, accepted):
    return TruthConnectivity(truth_edges, particle_id)(accepted)


class TruthConnectivity:
    def __init__(self, truth_edges, particle_id):
        particles, particle = np.unique(particle_id, return_inverse=True)
        self.n_particles = len(particles)
        # Particle/hit pairs keep truth from different particles separate.
        identities = np.column_stack((np.repeat(particle, 2), truth_edges.T.ravel()))
        self.nodes, inverse = np.unique(identities, axis=0, return_inverse=True)
        self.edges = inverse.reshape(-1, 2)

    def __call__(self, accepted):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        if not self.n_particles:
            return np.empty(0, dtype=np.int64)
        edges = self.edges[accepted]
        matrix = coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(len(self.nodes), len(self.nodes)),
        )
        _, labels = connected_components(matrix, directed=False)
        sizes = np.bincount(labels)
        result = np.zeros(self.n_particles, dtype=np.int64)
        np.maximum.at(result, self.nodes[:, 0], sizes[labels])
        return result


def edge_scores(supports, scores, n_edges):
    result = np.full(n_edges, -np.inf)
    np.maximum.at(result, np.asarray(supports).ravel(), np.repeat(scores, 2))
    return result


def retention_threshold(target_scores, retention):
    if not 0 < retention <= 1 or len(target_scores) == 0:
        raise ValueError("retention must be in (0, 1] and targets must exist")
    if np.isnan(target_scores).any():
        raise ValueError("NaN target score")
    # An inclusive cut at this order statistic loses at most floor(N*(1-r)).
    rank = min(
        int(np.floor(len(target_scores) * (1 - retention) + 1e-10)),
        len(target_scores) - 1,
    )
    return float(np.partition(target_scores, rank)[rank])


def bootstrap_ratio(numerator, denominator, seed=42, repetitions=1000):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    if not denominator.sum():
        return {"value": None, "interval95": [None, None]}
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(numerator), size=(repetitions, len(numerator)))
    den = denominator[draws].sum(axis=1)
    values = numerator[draws].sum(axis=1) / np.maximum(den, 1)
    return {
        "value": float(numerator.sum() / denominator.sum()),
        "interval95": np.quantile(values[den > 0], [0.025, 0.975]).tolist(),
    }
