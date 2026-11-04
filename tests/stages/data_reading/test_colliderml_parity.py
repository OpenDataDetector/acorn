import numpy as np
import pandas as pd
import pytest

from acorn.stages.data_reading.models.colliderml_parity import StripParity


@pytest.fixture
def geometry(tmp_path):
    volumes = [16, 23, 24, 25, 28, 29, 30]
    rows = []
    for volume in volumes:
        row = dict(
            volume_id=volume,
            layer_id=2,
            module_id=3,
            bounds_type=6,
            cx=10.0,
            cy=20.0,
            cz=30.0,
        )
        # Local u points along global y, local v along negative global x.
        row.update(
            rot_xu=0.0, rot_yu=1.0, rot_zu=0.0, rot_xv=-1.0, rot_yv=0.0, rot_zv=0.0
        )
        rows.append(row)
    path = tmp_path / "detectors.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_parity_all_volumes_and_order(geometry):
    volumes = np.repeat([30, 24, 16, 28, 23, 29, 25], 4)
    module = (volumes.astype(np.int64) << 48) | (2 << 32) | 3
    positions, expected = [], []
    for volume in volumes[::4]:
        short = volume in [23, 24, 25]
        long = volume in [28, 29, 30]
        pitch = 0.08 if short else (0.1 if volume == 29 else 0.125)
        origin = (
            (-24 if volume == 24 else -56.4)
            if short
            else (-48 if volume == 29 else -70)
        )
        for n in range(1, 5):
            u = origin + pitch * (7 + n / 2)
            v = -54 + 0.5 * (9 + (5 - n) / 2) if short else 0
            positions.append([10 - v, 20 + u, 30])
            expected.append(
                [
                    n % 2 if long else 0,
                    n % 2 if short else 0,
                    (5 - n) % 2 if short else 0,
                ]
            )
    actual = StripParity(geometry)(module, positions)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32


@pytest.mark.parametrize("offset", [float("nan"), float("inf")])
def test_invalid_grid_rejected(geometry, offset):
    module = np.array([(29 << 48) | (2 << 32) | 3])
    with pytest.raises(ValueError, match="grid|finite"):
        StripParity(geometry)(module, [[10, 20 + offset, 30]])


@pytest.mark.parametrize(
    "volume,u,v,expected",
    [
        (29, 0.001, 0.0, [0.5, 0.0, 0.0]),
        (24, 0.001, 0.25, [0.0, 0.5, 1.0]),
        (24, 0.04, 0.001, [0.0, 1.0, 0.5]),
        (24, 0.001, 0.001, [0.0, 0.5, 0.5]),
        (16, 0.001, 0.001, [0.0, 0.0, 0.0]),
        (29, 0.0001, 0.0, [0.0, 0.0, 0.0]),
    ],
)
def test_ambiguous_components_preserve_other_features(geometry, volume, u, v, expected):
    module = (volume << 48) | (2 << 32) | 3
    actual = StripParity(geometry)([module], [[10 - v, 20 + u, 30]])
    np.testing.assert_array_equal(actual[0], expected)


def test_event57644_off_grid_short_u(tmp_path):
    geometry = pd.DataFrame(
        [
            dict(
                volume_id=24,
                layer_id=2,
                module_id=600,
                bounds_type=6,
                cx=152.824173,
                cy=-210.344421,
                cz=976.5,
                rot_xu=0.887770116,
                rot_yu=0.460287064,
                rot_zu=2.6175788e-17,
                rot_xv=-6.12323426e-17,
                rot_yv=6.12323426e-17,
                rot_zv=1.0,
            )
        ]
    )
    path = tmp_path / "detectors.csv"
    geometry.to_csv(path, index=False)
    actual = StripParity(path)(
        [6755408030990936], [[133.70054626464844, -220.25953674316406, 923.5]]
    )
    np.testing.assert_array_equal(actual, [[0.0, 0.5, 0.0]])


def test_missing_module_rejected(geometry):
    with pytest.raises(ValueError, match="missing"):
        StripParity(geometry)([(29 << 48) | 99], [[0, 0, 0]])


def test_reader_adds_requested_parity(geometry):
    from acorn.stages.data_reading.models.colliderml_reader import ColliderMLReader

    reader = object.__new__(ColliderMLReader)
    reader.config = {
        "feature_sets": {"hit_features": ["hit_long_strip_u_parity"]},
        "detector_path": str(geometry),
    }
    reader.strip_endpoint_table = None
    hits = pd.DataFrame(
        dict(
            volume_id=[29],
            layer_id=[2],
            surface_id=[3],
            detector=[7],
            x=[10.0],
            y=[20.05],
            z=[30.0],
        )
    )
    result = reader._select_hit_features(hits)
    assert result.long_strip_u_parity.tolist() == [1.0]


def test_gnn_lazy_parity_before_scaling_and_cache(geometry):
    import torch
    from torch_geometric.data import Data
    from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset

    dataset = object.__new__(GraphDataset)
    dataset.hparams = {
        "node_features": ["hit_long_strip_u_parity", "hit_short_strip_u_parity"],
        "node_scales": [1.0, 1.0],
        "strip_parity_detector_path": str(geometry),
    }
    event = Data(
        hit_module_id=torch.tensor([(29 << 48) | (2 << 32) | 3]),
        hit_x=torch.tensor([10.0]),
        hit_y=torch.tensor([20.05]),
        hit_z=torch.tensor([30.0]),
    )
    dataset.add_node_features(event)
    assert event.hit_long_strip_u_parity.tolist() == [1.0]
    assert event.hit_short_strip_u_parity.tolist() == [0.0]
    cached = dataset._strip_parity
    dataset.add_node_features(event)
    assert dataset._strip_parity is cached
    assert "hit_short_strip_v_parity" not in event


def test_gnn_missing_geometry_fails_clearly():
    from torch_geometric.data import Data
    from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset

    dataset = object.__new__(GraphDataset)
    dataset.hparams = {"node_features": ["hit_long_strip_u_parity"]}
    with pytest.raises(ValueError, match="strip_parity_detector_path"):
        dataset.add_node_features(Data())
