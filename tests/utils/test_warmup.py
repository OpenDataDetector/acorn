from types import SimpleNamespace

import pytest
import torch

from acorn.utils.ml_utils import get_warmup_scale
from acorn.stages.edge_classifier.edge_classifier_stage import EdgeClassifierStage
from acorn.stages.graph_construction.models.metric_learning import MetricLearning
from acorn.stages.graph_construction.models.double_metric_learning import (
    DoubleMetricLearning,
)
from acorn.stages.track_building.models.ml_track_building import MLTrackBuildingStage


@pytest.mark.parametrize(
    "duration, expected",
    [(None, [1] * 6), (0, [1] * 6), (1, [1] * 6), (4, [0.25, 0.5, 0.75, 1, 1, 1])],
)
def test_warmup_scale(duration, expected):
    assert [get_warmup_scale(i, duration) for i in range(6)] == expected


@pytest.mark.parametrize(
    "stage",
    [EdgeClassifierStage, MetricLearning, DoubleMetricLearning, MLTrackBuildingStage],
)
@pytest.mark.parametrize("warmup", [None, 0, 4])
def test_epoch_warmup_preserves_scheduler_after_warmup(stage, warmup):
    model = SimpleNamespace(
        hparams=dict(warmup=warmup, lr=1.0, min_lr=0.2),
        trainer=SimpleNamespace(current_epoch=0),
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    actual = []
    for epoch in range(6):
        model.trainer.current_epoch = epoch
        optimizer.param_groups[0]["lr"] = 0.1
        stage.on_before_optimizer_step(model, optimizer)
        actual.append(optimizer.param_groups[0]["lr"])
    expected = [0.25, 0.5, 0.75, 1, 0.2, 0.2] if warmup else [0.2] * 6
    assert actual == pytest.approx(expected)
