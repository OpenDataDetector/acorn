from types import SimpleNamespace

import numpy as np
import pytest
import uproot

from acorn.stages.graph_construction.models.pymmg_graph_builder import (
    NEW_TRIPLET_CUTS,
    validate_native_cut_support,
)


def write_map(path, columns):
    with uproot.recreate(path) as f:
        f.mktree("TreeModuleTriplet", {c: "float64" for c in columns})
        f["TreeModuleTriplet"].extend({c: np.array([0.0]) for c in columns})


def test_legacy_map_without_backend_capabilities(tmp_path):
    path = tmp_path / "legacy.root"
    write_map(path, ["diff_dydx_min", "diff_dydx_max"])
    assert validate_native_cut_support(path, SimpleNamespace()) == []


def test_inference_bounds_do_not_require_training_counts(tmp_path):
    path = tmp_path / "native.root"
    write_map(path, [n + s for n in NEW_TRIPLET_CUTS for s in ("_min", "_max")])
    backend = SimpleNamespace(supported_triplet_cuts=NEW_TRIPLET_CUTS)
    assert validate_native_cut_support(path, backend) == list(NEW_TRIPLET_CUTS)
    with pytest.raises(RuntimeError, match="silently ignored"):
        validate_native_cut_support(path, SimpleNamespace())


def test_incomplete_bounds_rejected(tmp_path):
    path = tmp_path / "invalid.root"
    write_map(path, ["circle_d0_min"])
    with pytest.raises(ValueError, match="Incomplete"):
        validate_native_cut_support(
            path, SimpleNamespace(supported_triplet_cuts=NEW_TRIPLET_CUTS)
        )
