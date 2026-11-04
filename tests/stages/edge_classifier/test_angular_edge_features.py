import pytest
import torch
from torch_geometric.data import Data

from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset
from acorn.utils.loading_utils import handle_edge_features


def angle_graph():
    return Data(
        num_nodes=5,
        hit_x=torch.zeros(5),
        hit_r=torch.tensor([100.0, 200.0, 300.0, 400.0, 500.0], dtype=torch.float64),
        hit_phi=torch.tensor(
            [0.0, 0.1, torch.pi - 0.01, -torch.pi + 0.01, 0.0], dtype=torch.float64
        ),
        edge_index=torch.tensor([[0, 2, 3, 4], [1, 3, 2, 4]]),
        edge_y=torch.zeros(4, dtype=torch.bool),
    )


@pytest.mark.parametrize(
    "mode,phi_scale",
    [("trig", None), ("legacy", torch.pi), ("both", 2.0), ("unscaled", None)],
)
def test_preprocessing_angular_edges_independent_of_node_encoding(mode, phi_scale):
    dataset = object.__new__(GraphDataset)
    features = ["hit_r"]
    scales = [1000.0]
    if mode in ["trig", "both"]:
        features += ["hit_cosphi", "hit_sinphi"]
        scales += [1.0, 1.0]
    if mode in ["legacy", "both", "unscaled"]:
        features += ["hit_phi"]
        scales += [phi_scale or 1.0]
    dataset.hparams = dict(
        node_features=features,
        edge_features=["edge_dphi", "edge_phislope", "edge_rphislope"],
    )
    if mode != "unscaled":
        dataset.hparams["node_scales"] = scales
    event = angle_graph()
    raw_phi = event.hit_phi.clone()
    event = dataset.preprocess_event(event)
    expected = torch.tensor([0.1, 0.02, -0.02, 0.0], dtype=torch.float64) / torch.pi
    torch.testing.assert_close(event.edge_dphi, expected, atol=1e-12, rtol=1e-10)
    src, dst = event.edge_index
    slope = torch.nan_to_num(expected / (event.hit_r[dst] - event.hit_r[src]), nan=0.0)
    torch.testing.assert_close(event.edge_phislope, slope)
    torch.testing.assert_close(
        event.edge_rphislope, (event.hit_r[dst] + event.hit_r[src]) / 2 * slope
    )
    if mode in ["trig", "both"]:
        torch.testing.assert_close(event.hit_cosphi, raw_phi.cos())
        torch.testing.assert_close(event.hit_sinphi, raw_phi.sin())


def test_direct_edge_helper_preserves_legacy_normalized_phi_contract():
    event = angle_graph()
    event.hit_phi /= torch.pi
    handle_edge_features(event, ["edge_dphi"])
    expected = torch.tensor([0.1, 0.02, -0.02, 0.0], dtype=torch.float64) / torch.pi
    torch.testing.assert_close(event.edge_dphi, expected, atol=1e-12, rtol=1e-10)


def test_existing_angular_features_preserved():
    event = angle_graph()
    event.edge_dphi = torch.full((4,), 0.123)
    event.edge_phislope = torch.full((4,), 0.456)
    event.edge_rphislope = torch.full((4,), 0.789)
    before = event.clone()
    handle_edge_features(event, ["edge_dphi", "edge_phislope", "edge_rphislope"])
    for name in ["edge_dphi", "edge_phislope", "edge_rphislope"]:
        torch.testing.assert_close(event[name], before[name])
