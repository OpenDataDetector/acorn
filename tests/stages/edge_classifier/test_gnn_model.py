import sys

sys.path.append("../../acorn")

import pytest
import yaml


def test_model_load():
    from acorn.stages.edge_classifier import InteractionGNN, InteractionGNN2

    _test_model_load("stages/edge_classifier/test_gnn_config.yaml", InteractionGNN)

    _test_model_load("stages/edge_classifier/test_ignn2_config.yaml", InteractionGNN2)


def _test_model_load(config_path, model_class):
    """
    Test the model to ensure it is of the right format and loaded correctly. It uses the configuration given in test_gnn_config.yaml.
    """
    # load test_gnn_config.yaml
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    model = model_class(config)

    assert model is not None


def test_data_load():
    from acorn.stages.edge_classifier import InteractionGNN, InteractionGNN2

    _test_data_load("stages/edge_classifier/test_gnn_config.yaml", InteractionGNN)

    _test_data_load("stages/edge_classifier/test_ignn2_config.yaml", InteractionGNN2)


def _test_data_load(config_path, model_class):
    """
    Test the data to ensure it is of the right format and loaded correctly.
    Runs X tests:
    1. Test a correct data load
    2. Test a data load with no testset
    3. Test a data load without enough events
    4. Missing directory
    """
    from acorn.utils.loading_utils import add_variable_name_prefix_in_config

    # load test_gnn_config.yaml
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if not config.get("variable_with_prefix"):
        config = add_variable_name_prefix_in_config(config)

    # Test 1
    config["data_split"] = [1, 1, 1]
    model = model_class(config)
    setup_and_test(model)

    # Test 2
    config["data_split"] = [1, 1, 0]
    model = model_class(config)
    pytest.raises(AssertionError, setup_and_test, model)

    # Test 3
    config["data_split"] = [100, 1, 1]
    model = model_class(config)

    pytest.raises(AssertionError, model.setup, stage="fit")

    # Test 4
    config["data_split"] = [1, 1, 1]
    config["input_dir"] = "a_missing_directory"
    model = model_class(config)

    pytest.raises(AssertionError, model.setup, stage="fit")


def setup_and_test(model):
    model.setup(stage="fit")

    assert model.trainset is not None
    assert model.valset is not None
    assert model.testset is not None

    event = model.trainset.get(0)


def test_construct_weighting():
    """
    TODO
    """

    pass


def _ignn2_config(**overrides):
    """InteractionGNN2 test config, resolved relative to this file so the test
    does not depend on the working directory."""
    import pathlib

    path = pathlib.Path(__file__).parent / "test_ignn2_config.yaml"
    with open(path) as f:
        config = yaml.safe_load(f)
    config.update(overrides)
    return config


def _random_graph(config, n_nodes=64, n_edges=256, seed=0):
    import torch
    from torch_geometric.data import Data

    torch.manual_seed(seed)
    fields = {feature: torch.randn(n_nodes) for feature in config["node_features"]}
    fields.update(
        {feature: torch.randn(n_edges) for feature in config["edge_features"]}
    )
    fields["edge_index"] = torch.randint(0, n_nodes, (2, n_edges))
    return Data(**fields)


def test_ignn2_edge_decoder_runs_once_per_forward():
    """The edge decoder output is only read for the final graph iteration, so it
    must not be evaluated on the earlier ones."""
    import torch

    from acorn.stages.edge_classifier import InteractionGNN2

    config = _ignn2_config(n_graph_iters=4, checkpointing=False)
    torch.manual_seed(0)
    model = InteractionGNN2(config)
    batch = _random_graph(config)

    decoder_calls = []
    model.edge_decoder.register_forward_hook(lambda *args: decoder_calls.append(1))

    with torch.no_grad():
        model(batch)

    assert len(decoder_calls) == 1


def test_ignn2_forward_matches_explicit_message_passing():
    """Pin the semantics the decoder optimisation must preserve: the returned
    scores are the decoder applied to the final iteration's edge latents."""
    import torch

    from acorn.stages.edge_classifier import InteractionGNN2

    config = _ignn2_config(n_graph_iters=4, checkpointing=False)
    torch.manual_seed(0)
    model = InteractionGNN2(config)
    batch = _random_graph(config)

    with torch.no_grad():
        output = model(batch)

        x = torch.stack(
            [batch[feature] for feature in config["node_features"]], dim=-1
        ).float()
        edge_attr = torch.stack(
            [batch[feature] for feature in config["edge_features"]], dim=-1
        ).float()
        src, dst = batch.edge_index

        x = model.node_encoder(x)
        e = model.edge_encoder(edge_attr)
        for i in range(config["n_graph_iters"]):
            e = model.edge_network[i](torch.cat([e, x[src], x[dst]], dim=-1))
            messages_from_src = model.aggr_function(e, dst, dim=0, dim_size=x.shape[0])
            messages_from_dst = model.aggr_function(e, src, dim=0, dim_size=x.shape[0])
            x = model.node_network[i](
                torch.cat([messages_from_src, messages_from_dst, x], dim=-1)
            )
        expected = model.edge_output_transform(model.edge_decoder(e)).squeeze(-1)

    torch.testing.assert_close(output, expected)


def test_ignn2_forward_is_unchanged_by_checkpointing():
    import torch

    from acorn.stages.edge_classifier import InteractionGNN2

    config = _ignn2_config(n_graph_iters=4)
    batch = _random_graph(config)

    outputs = []
    for checkpointing in (False, True):
        config["checkpointing"] = checkpointing
        torch.manual_seed(0)
        model = InteractionGNN2(config)
        outputs.append(model(batch))

    torch.testing.assert_close(outputs[0], outputs[1])


def _old_log_metrics_for_test(output, all_truth, target_truth, edge_cut):
    import torch

    from torchmetrics import AUROC

    scores = torch.sigmoid(output)
    preds = scores > edge_cut

    edge_positive = preds.sum().float()
    target_true = target_truth.sum().float()
    target_true_positive = (target_truth.bool() & preds).sum().float()
    all_true_positive = (all_truth.bool() & preds).sum().float()

    total_auc = AUROC(task="binary", thresholds=None)(scores.float(), all_truth.long())

    mask = target_truth | (~all_truth)
    auc = AUROC(task="binary", thresholds=None)(
        scores[mask].float(), all_truth[mask].long()
    )
    true_and_fake_positive = (
        edge_positive - (preds & (~target_truth) & all_truth).sum().float()
    )

    return preds, {
        "eff": target_true_positive / target_true,
        "target_pur": target_true_positive / edge_positive,
        "total_pur": all_true_positive / edge_positive,
        "pur": target_true_positive / true_and_fake_positive,
        "auc": auc,
        "total_auc": total_auc,
    }


def test_epoch_end_metrics_are_pooled_from_hand_computed_counts():
    """
    Check hand-computable validation metrics over two batches.

    Pooled counts:
      edge_positive = 4 + 3 = 7
      target_true = 3 + 2 = 5
      target_true_positive = 2 + 2 = 4
      all_true_positive = 3 + 3 = 6
      true_and_fake_positive = 3 + 2 = 5

    New log_metrics outputs:
      target_eff = 4/5
      target_pur = 4/7
      total_pur = 6/7
      pur = 4/5

    Binned AUROC, matching AUROC(task="binary", thresholds=200):
      auc = 13/20
      total_auc = 19/28

    Old epoch-style means of per-batch log_metrics outputs:
      eff = 5/6
      target_pur = 7/12
      total_pur = 7/8
      pur = 5/6
      auc = 2/3
      total_auc = 11/16
    """
    import torch

    from acorn.stages.edge_classifier.edge_classifier_stage import EdgeClassifierStage

    model = EdgeClassifierStage({"edge_cut": 0.5})
    logged_metrics = {}

    model.log = lambda *args, **kwargs: None
    model.log_dict = lambda metrics, **kwargs: logged_metrics.update(metrics)
    model.optimizers = lambda: type(
        "OptimizerStub", (), {"param_groups": [{"lr": 0.001}]}
    )()

    output_1 = torch.tensor([2.0, 2.0, 2.0, -2.0, 2.0])
    all_truth_1 = torch.tensor([True, True, False, True, True])
    target_truth_1 = torch.tensor([True, False, False, True, True])

    output_2 = torch.tensor([2.0, -2.0, 2.0, 2.0])
    all_truth_2 = torch.tensor([True, False, True, True])
    target_truth_2 = torch.tensor([True, False, False, True])

    legacy_preds_1, legacy_metrics_1 = _old_log_metrics_for_test(
        output_1, all_truth_1, target_truth_1, edge_cut=0.5
    )
    legacy_preds_2, legacy_metrics_2 = _old_log_metrics_for_test(
        output_2, all_truth_2, target_truth_2, edge_cut=0.5
    )

    preds_1 = model.log_metrics(
        output_1, all_truth_1, target_truth_1, loss=torch.tensor(0.0)
    )
    preds_2 = model.log_metrics(
        output_2, all_truth_2, target_truth_2, loss=torch.tensor(0.0)
    )
    model.on_validation_epoch_end()

    expected_metrics = {
        "target_eff": 4 / 5,
        "target_pur": 4 / 7,
        "total_pur": 6 / 7,
        "pur": 4 / 5,
        "auc": 13 / 20,
        "total_auc": 19 / 28,
    }

    expected_legacy_epoch_metrics = {
        "eff": 5 / 6,
        "target_pur": 7 / 12,
        "total_pur": 7 / 8,
        "pur": 5 / 6,
        "auc": 2 / 3,
        "total_auc": 11 / 16,
    }
    legacy_epoch_metrics = {
        metric: (legacy_metrics_1[metric] + legacy_metrics_2[metric]) / 2
        for metric in expected_legacy_epoch_metrics
    }

    for metric, expected in expected_metrics.items():
        torch.testing.assert_close(
            logged_metrics[metric],
            torch.tensor(expected, device=logged_metrics[metric].device),
        )
    for metric, expected in expected_legacy_epoch_metrics.items():
        torch.testing.assert_close(
            legacy_epoch_metrics[metric],
            torch.tensor(expected, device=legacy_epoch_metrics[metric].device),
        )
        if metric in {
            "target_eff",
            "target_pur",
            "total_pur",
            "pur",
            "auc",
            "total_auc",
        }:
            assert not torch.isclose(
                logged_metrics[metric], legacy_epoch_metrics[metric]
            )

    assert torch.equal(preds_1, torch.tensor([True, True, True, False, True]))
    assert torch.equal(preds_2, torch.tensor([True, False, True, True]))
    assert torch.equal(preds_1, legacy_preds_1)
    assert torch.equal(preds_2, legacy_preds_2)
