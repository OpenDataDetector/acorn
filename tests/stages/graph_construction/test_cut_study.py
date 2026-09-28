import os
import numpy as np
import pytest

from scripts.module_map_cut_study.geometry import circle_features, existing_features
from scripts.module_map_cut_study.core import supported_edges, validate_splits
from scripts.module_map_cut_study.extract import (
    MapIndex,
    reconstruct,
    classify_triplets,
)


@pytest.mark.skipif(
    not os.environ.get("CUT_STUDY_PTX"), reason="explicit GPU kernel fixture required"
)
def test_original_gpu_kernel_reproduces_saved_boundary():
    from scripts.module_map_cut_study.cuda_geometry import InstalledGeometry

    geometry = InstalledGeometry(os.environ["CUT_STUDY_PTX"])
    xyz = np.array(
        [
            [779.84130859375, 262.9601135253906, 1579.5],
            [782.4063720703125, 251.37136840820312, 1590.5],
        ]
    )
    radii, pairs = geometry(xyz, np.array([[0], [1]]))
    np.testing.assert_allclose(radii, np.linalg.norm(xyz[:, :2], axis=1))
    assert pairs[0, 3] <= 0.007441948859934877


def circle_points(radius, d0, radii):
    radii = np.asarray(radii)
    y = d0 + (radii**2 - d0**2) / (2 * (radius + d0))
    return np.column_stack((np.sqrt(radii**2 - y**2), y, np.zeros(3)))


def test_displaced_circle_with_inconsistent_beam_curvatures():
    xyz = circle_points(3000.0, 1.0, [30.0, 50.0, 100.0])
    features = circle_features(xyz[None])
    assert abs(features["d0"][0]) == pytest.approx(1, abs=1e-8)
    assert features["curvature"][0] == pytest.approx(1 / 3000)
    assert abs(
        features["beam_curvature_12"][0] / features["beam_curvature_23"][0]
    ) == pytest.approx(14.9880536)


def test_prompt_helix_and_rotation():
    xyz = circle_points(1000.0, 0.0, [30.0, 60.0, 100.0])
    xyz[:, 2] = 8 + 0.7 * 2000 * np.arcsin(np.array([30, 60, 100]) / 2000)
    values = circle_features(xyz[None])
    assert values["d0"][0] == pytest.approx(0, abs=1e-8)
    assert values["delta_curvature"][0] == pytest.approx(0, abs=1e-10)
    assert values["z_residual"][0] == pytest.approx(0, abs=1e-8)
    angle = 1.4
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    xyz[:, :2] = xyz[:, :2] @ rotation.T
    rotated = circle_features(xyz[None])
    for name in ("d0", "curvature", "delta_curvature", "z_residual"):
        np.testing.assert_allclose(rotated[name], values[name], atol=1e-8)


def test_straight_limit_and_repeated_hit():
    xyz = np.array(
        [
            [[1.0, 1.0, 1.0], [2.0, 1.0, 2.0], [3.0, 1.0, 3.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        ]
    )
    values = circle_features(xyz)
    assert values["valid"][0]
    assert values["curvature"][0] == 0
    assert values["d0"][0] == pytest.approx(-1)
    assert values["z_residual"][0] == pytest.approx(0)
    assert not values["valid"][1]


def test_existing_formulas_handle_phi_wrap_and_zero_denominators():
    xyz = np.array(
        [
            [[-1.0, 0.001, 0.0], [-2.0, -0.001, 1.0], [-3.0, -0.002, 2.0]],
            [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 2.0, 2.0]],
        ]
    )
    values = existing_features(xyz)
    assert values.shape == (2, 10)
    assert abs(values[0, 1]) < 0.01
    assert np.isfinite(values).all()
    assert values[1, 8] == 0


def test_edge_survives_if_any_triplet_supports_it():
    supports = np.array([[0, 1], [0, 2], [3, 4]])
    np.testing.assert_array_equal(
        supported_edges(supports, [False, True, False], 5),
        [True, False, True, False, False],
    )


def test_dataset_disjoint_from_map_training():
    validate_splits(
        {"train": [1, 2], "validation": [3], "calibration": [4], "test": [5]}, {1, 2}
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(
            {"train": [1], "validation": [2], "calibration": [3], "test": [4]}, {1, 2}
        )
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(
            {"train": [1], "validation": [3], "calibration": [3], "test": [4]}, {1, 2}
        )


def test_reconstruction_requires_map_and_all_original_cuts():
    xyz = np.array([[1.0, 0.0, 0.0], [2.0, 0.1, 1.0], [3.0, 0.3, 2.0], [3.0, 0.8, 3.0]])
    edges = np.array([[0, 1, 1], [1, 2, 3]])
    lower, upper = np.full((1, 10), -1e6), np.full((1, 10), 1e6)
    upper[0, 8] = 0
    lower[0, 8] = -0.3
    module_map = MapIndex(np.array([[10, 20, 30]]), lower, upper)
    batches = list(
        reconstruct(edges, np.array([10, 20, 30, 30]), xyz, module_map, chunk_size=1)
    )
    supports = np.concatenate([b["supports"] for b in batches])
    np.testing.assert_array_equal(supports, [[0, 1]])
    other = list(reconstruct(edges, np.array([10, 20, 30, 99]), xyz, module_map))
    assert sum(len(b["supports"]) for b in other) == 1


def test_true_triplets_require_same_particle_and_target_both_legs():
    labels = classify_triplets(
        np.array([[0, 1], [1, 2], [2, 3], [4, 5]]),
        np.array([7, 7, 8, -1, 9, 9]),
        np.array([True, True, True, False, False, False]),
    )
    np.testing.assert_array_equal(labels, [1, 0, 0, 2])


def test_manifest_is_deterministic_nested_and_excludes_explored_events():
    from scripts.module_map_cut_study.manifest import select_events

    pools = {
        "trainset": np.arange(30),
        "valset": np.arange(30, 50),
        "testset": np.arange(50, 70),
    }
    sizes = {"train": 10, "validation": 4, "calibration": 4, "test": 8}
    first = select_events(pools, sizes, excluded={50, 51}, pilot_size=3)
    assert first == select_events(pools, sizes, excluded={50, 51}, pilot_size=3)
    assert first["pilot"] == first["splits"]["train"][:3]
    assert not set(first["splits"]["test"]) & {50, 51}
    validate_splits(first["splits"], pools["trainset"])
    with pytest.raises(ValueError, match="available"):
        select_events(pools, dict(sizes, test=21), pilot_size=3)


def test_score_union_and_calibration_use_edges_not_triplet_efficiency():
    from scripts.module_map_cut_study.evaluate import edge_scores, retention_threshold

    scores = edge_scores(np.array([[0, 1], [0, 2], [3, 4]]), [0.1, 0.8, 0.6], 5)
    np.testing.assert_allclose(scores, [0.8, 0.1, 0.8, 0.6, 0.6])
    threshold = retention_threshold(scores, 0.8)
    assert threshold == 0.6
    assert np.mean(scores >= threshold) == 0.8
    assert retention_threshold(scores, 1.0) == 0.1


def test_batched_score_accumulation_matches_individual_support_unions():
    from scripts.module_map_cut_study.evaluate import accumulate_scores, edge_scores

    supports = np.array([[0, 1], [0, 2], [3, 4]])
    scores = np.array([[0.1, 5.0], [0.8, 2.0], [0.6, np.inf]])
    combined = np.full((5, 2), -np.inf)
    accumulate_scores(combined, supports[:1], scores[:1])
    accumulate_scores(combined, supports[1:], scores[1:])
    for column in range(2):
        np.testing.assert_array_equal(
            combined[:, column], edge_scores(supports, scores[:, column], 5)
        )


def test_window_fallback_requires_distinct_training_events():
    from scripts.module_map_cut_study.windows import WindowModel

    x = np.arange(40, dtype=float)[:, None]
    groups = np.column_stack((np.repeat([1, 2], 20), np.ones(40), np.ones(40)))
    events = np.tile(np.arange(10), 4)
    model = WindowModel.fit(x, groups, events, min_count=32, min_events=5)
    scores, levels = model.score(
        np.array([[20.0], [100.0], [np.nan]]),
        np.array([[1, 1, 1], [2, 1, 1], [9, 9, 9]]),
    )
    assert levels.tolist() == [1, 1, 3]
    assert scores[0, 0] > scores[1, 0]
    assert scores[2, 0] == np.inf  # Unseen/invalid geometry cannot be rejected.
    one_event = WindowModel.fit(x, groups, np.zeros(40), min_count=32, min_events=5)
    assert one_event.score(x[:1], groups[:1])[1][0] == 3


def test_report_bin_labels_preserve_units_and_open_upper_endpoint():
    from scripts.module_map_cut_study.report import bin_labels

    assert bin_labels("pt", {"boundaries": [1, 2, 100, "inf"]}) == [
        "[1, 2) GeV",
        "[2, 100) GeV",
        "[100, inf) GeV",
    ]
    assert bin_labels("d0", {"boundaries": [-2, 0, 2]}) == ["[-2, 0) mm", "[0, 2) mm"]
    assert bin_labels("barrel", {}) == ["barrel"]


def test_evaluation_event_writes_complete_results_and_resumes(tmp_path):
    from types import SimpleNamespace
    from scripts.module_map_cut_study.graph_evaluation import evaluate_event

    class FakeStudy:
        pixel = True

        def score_event(self, *args):
            features = SimpleNamespace(
                edge_target=np.array([True, True, False]),
                edge_pixel=np.array([True, False, True]),
            )
            return (
                features,
                {"score": np.array([0.2, 0.3, 0.4])},
                {},
                {"missing_edges": 0},
            )

    output = tmp_path / "event1.json"
    result = evaluate_event(FakeStudy(), None, "unused", output, "calibration", None)
    assert result["missing_edges"] == 0
    assert result["processing_seconds"] >= 0
    with np.load(output.with_suffix(".npz")) as data:
        np.testing.assert_array_equal(data["score"], [0.2])
    assert evaluate_event(None, None, "unused", output, "calibration", None) is None


def test_shared_window_directions_preserve_unknown_and_invalid_values():
    from scripts.module_map_cut_study.graph_evaluation import window_directions
    from scripts.module_map_cut_study.windows import WindowModel

    x = np.arange(40, dtype=float)[:, None]
    groups = np.ones((40, 3), dtype=np.int64)
    model = WindowModel.fit(x, groups, np.tile(np.arange(10), 4))
    values = np.array([[20.0], [100.0], [np.nan], [np.inf], [4.0]])
    query = np.array([[1, 1, 1]] * 4 + [[9, 9, 9]])
    scores, levels = window_directions(model, values, query)
    for direction in ("window", "lower", "upper"):
        expected, expected_levels = model.score(values, query, direction)
        np.testing.assert_array_equal(scores[direction], expected)
        np.testing.assert_array_equal(levels, expected_levels)


def test_preprocessor_uses_frozen_training_statistics_and_unknown_categories():
    from scripts.module_map_cut_study.models import Preprocessor

    existing = np.zeros((3, 10))
    physics = np.array(
        [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0]]
    )
    context = np.array([[16, 2, 17, 4, 18, 6]] * 3)
    prep = Preprocessor.fit(physics, context)
    before = prep.transform(existing, physics, context, "augmented")
    np.testing.assert_array_equal(
        before[0], np.r_[[1.0, 0.0] * 6, np.zeros(10), -np.ones(4), np.zeros(4)]
    )
    changed = physics.copy()
    changed[0, 0] = np.nan
    unseen = context.copy()
    unseen[0, 0] = 99
    after = prep.transform(existing, changed, unseen, "augmented")
    assert np.isfinite(after).all()
    np.testing.assert_array_equal(before[1:], after[1:])
    assert before.shape == after.shape
    assert not np.array_equal(before[0], after[0])


def test_pixel_endpoint_widths_are_zero_and_closest_matches_midpoint():
    from scripts.module_map_cut_study.features import doublet_features

    xyz = np.array([[10.0, 0.0, 1.0], [20.0, 1.0, 2.0]])
    edges = np.array([[0], [1]])
    result = doublet_features(xyz, edges, xyz, xyz)
    assert result.shape == (1, 12)
    np.testing.assert_array_equal(result[0, 4::2], 0)
    assert result[0, 0] == pytest.approx(np.hypot(20, 1) - 10)
    assert result[0, 11] == pytest.approx(result[0, 3])


def test_connectivity_detects_broken_chain_even_when_all_hits_remain():
    from scripts.module_map_cut_study.evaluate import (
        largest_components,
        TruthConnectivity,
    )

    edges = np.array([[0, 1, 2, 4], [1, 2, 3, 5]])
    pid = np.array([7, 7, 7, 8])
    baseline = largest_components(edges, pid, np.ones(4, dtype=bool))
    cut = largest_components(edges, pid, np.array([True, False, True, True]))
    np.testing.assert_array_equal(baseline, [4, 2])
    np.testing.assert_array_equal(cut, [2, 2])
    prepared = TruthConnectivity(edges, pid)
    np.testing.assert_array_equal(prepared(np.ones(4, dtype=bool)), baseline)
    np.testing.assert_array_equal(prepared(np.array([True, False, True, True])), cut)


@pytest.mark.parametrize("hidden_sizes", [None, (4,), (8,), (16,), (8, 8)])
def test_tiny_classifier_training_and_reload(hidden_sizes):
    from scripts.module_map_cut_study.models import fit_classifier, Classifier

    rng = np.random.default_rng(12)
    data = {
        "existing": rng.normal(size=(80, 10)),
        "physics": rng.normal(size=(80, 4)),
        "context": np.tile([16, 2, 17, 4, 18, 6], (80, 1)),
        "label": np.tile([0, 1], 40),
        "probability": np.tile([0.1, 1.0], 40),
    }
    kwargs = {} if hidden_sizes is None else {"hidden_sizes": hidden_sizes}
    checkpoint = fit_classifier(data, data, "augmented", 42, "cpu", epochs=2, **kwargs)
    classifier = Classifier(checkpoint)
    scores = classifier.score(data)
    assert np.isfinite(scores).all()
    assert scores.shape == (80,)
    assert len(checkpoint["history"]) == 2
    widths = hidden_sizes or (32, 32)
    dimensions = (checkpoint["n_inputs"], *widths, 1)
    assert sum(p.numel() for p in classifier.model.parameters()) == sum(
        (a + 1) * b for a, b in zip(dimensions[:-1], dimensions[1:])
    )
    if hidden_sizes is None:
        checkpoint.pop("hidden_sizes", None)
        np.testing.assert_array_equal(scores, Classifier(checkpoint).score(data))


def test_complete_graph_scoring_preserves_baseline_and_shared_support(monkeypatch):
    from types import SimpleNamespace
    import torch
    from scripts.module_map_cut_study.features import EventFeatures, DOUBLET_NAMES
    from scripts.module_map_cut_study.geometry import PHYSICS_NAMES
    from scripts.module_map_cut_study.graph_evaluation import Study, metrics
    from scripts.module_map_cut_study.windows import WindowModel

    xyz = np.array(
        [[10.0, 0.0, 0.0], [20.0, 1.0, 1.0], [30.0, 3.0, 2.0], [30.0, 8.0, 3.0]]
    )
    edges = np.array([[0, 1, 1], [1, 2, 3]])
    event = SimpleNamespace(
        edge_index=torch.tensor(edges),
        edge_y=torch.tensor([True, True, False]),
        hit_module_id=torch.tensor([10, 20, 30, 30]),
        hit_volume_id=torch.tensor([17, 17, 17, 17]),
        hit_layer_id=torch.tensor([2, 4, 6, 6]),
        track_edges=torch.tensor(edges[:, :2]),
        track_to_edge_map=torch.tensor([0, 1]),
    )
    for column, name in enumerate("xyz"):
        for prefix in ("hit_", "hit_top_", "hit_bottom_"):
            setattr(event, prefix + name, torch.tensor(xyz[:, column]))
    for name, value in {
        "pt": 2.0,
        "nhits": 3,
        "primary": True,
        "pdg_id": 13,
        "radius": 0.0,
        "d0": 0.0,
        "z0": 0.0,
        "eta": 0.0,
        "id": 7,
    }.items():
        setattr(event, "track_particle_" + name, torch.tensor([value, value]))
    module_map = MapIndex(
        np.array([[10, 20, 30]]), np.full((1, 10), -1e6), np.full((1, 10), 1e6)
    )
    features = EventFeatures(event, module_map)
    doublets = features.doublets()
    selected_doublets = features.doublets(np.array([0, 2]))
    for name in doublets:
        np.testing.assert_allclose(
            selected_doublets[name], doublets[name][[0, 2]], equal_nan=True
        )
    batches = list(reconstruct(edges, event.hit_module_id.numpy(), xyz, module_map))
    triplets = features.triplets(batches[0])
    study = Study.__new__(Study)
    study.pixel, study.classifiers = False, {}
    study.doublet_windows = WindowModel.fit(
        doublets["values"], doublets["groups"], np.arange(3), 1, 1
    )
    study.triplet_windows = WindowModel.fit(
        triplets["physics"], triplets["groups"], np.arange(2), 1, 1
    )
    study.names = [
        f"{kind}_{name}_{direction}"
        for kind, names in [("doublet", DOUBLET_NAMES), ("triplet", PHYSICS_NAMES)]
        for direction in ("window", "lower", "upper")
        for name in names
    ]
    study.names += ["doublet_joint", "triplet_joint", "new_joint"]
    monkeypatch.setattr(
        "scripts.module_map_cut_study.graph_evaluation.load_event", lambda _: event
    )
    _, scores, _, audit = study.score_event("unused", module_map)
    assert audit["missing_edges"] == 0
    assert audit["scoped_target_edges"] == 2
    assert audit["target_edges_without_target_triplet"] == 0
    assert all(np.isfinite(s).all() for s in scores.values())
    baseline = metrics(features, np.ones(3, dtype=bool), False)
    assert baseline["target_kept"] == baseline["target_total"] == 2
    assert baseline["connected3"] == 1
    assert baseline["bins"]["pixel"]["graph_baseline"] == 3
    assert baseline["bins"]["pixel"]["fake_baseline"] == 1
    cut = metrics(features, np.array([True, False, True]), False)
    assert cut["target_kept"] == 1
    assert cut["connected3"] == 0
    assert cut["bins"]["barrel"]["graph_kept"] == 2
    assert cut["bins"]["barrel"]["fake_kept"] == 1
    event.track_particle_id = torch.tensor([7, 8])
    _, _, _, audit = study.score_event("unused", module_map)
    assert audit["target_edges_without_target_triplet"] == 2
    assert audit["unprotected_target_edges_without_target_triplet"] == 2
    event.hit_volume_id = torch.tensor([17, 17, 24, 24])
    study.pixel = True
    _, _, _, audit = study.score_event("unused", module_map)
    assert audit["scoped_target_edges"] == 1
    assert audit["target_edges_without_target_triplet"] == 1
    assert audit["unprotected_target_edges_without_target_triplet"] == 0


def test_staging_validates_content_and_does_not_overwrite_changes(tmp_path):
    from scripts.module_map_cut_study.stage import copy_verified

    source, destination = (
        tmp_path / "source.pyg.gz",
        tmp_path / "staged" / "copy.pyg.gz",
    )
    source.write_bytes(b"graph payload")
    first = copy_verified(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert copy_verified(source, destination) == first
    destination.write_bytes(b"changed content")
    with pytest.raises(ValueError, match="failed validation"):
        copy_verified(source, destination)
