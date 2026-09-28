"""Population and graph-support invariants shared by extraction and evaluation."""

import numpy as np


def supported_edges(supports, accepted, n_edges):
    mask = np.zeros(n_edges, dtype=bool)
    mask[np.asarray(supports)[np.asarray(accepted, dtype=bool)].ravel()] = True
    return mask


def validate_splits(splits, map_training):
    map_training = set(map_training)
    seen = set()
    for name, ids in splits.items():
        ids = list(ids)
        values = set(ids)
        if len(values) != len(ids) or values & seen:
            raise ValueError(f"event overlap in {name}")
        if name != "train" and values & map_training:
            raise ValueError(f"map-training overlap in {name}")
        seen |= values


def target_mask(event):
    def arr(name):
        return getattr(event, "track_particle_" + name).numpy()

    return (
        (arr("pt") >= 1)
        & (arr("nhits") >= 3)
        & arr("primary").astype(bool)
        & ~np.isin(arr("pdg_id"), [11, -11])
        & (arr("radius") >= 0)
        & (arr("radius") <= 260)
        & (np.abs(arr("d0")) <= 2)
        & (np.abs(arr("z0")) <= 150)
        & (np.abs(arr("eta")) <= 3)
    )
