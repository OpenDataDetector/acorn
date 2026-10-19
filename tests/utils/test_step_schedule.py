import copy

import pytest
import torch

from acorn.utils.ml_utils import get_optimizers


def make_schedule(**overrides):
    config = dict(
        lr=1.0,
        min_lr=0.2,
        scheduler="StepLR",
        scheduler_interval="step",
        warmup=None,
        warmup_steps=4,
        patience=6,
        factor=0.5,
    )
    config.update(overrides)
    optimizers, schedulers = get_optimizers([torch.nn.Parameter(torch.ones(1))], config)
    return optimizers[0], schedulers[0]


def advance(optimizer, scheduler, count):
    values = []
    for _ in range(count):
        values.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return values


def test_step_warmup_decay_and_floor():
    optimizer, config = make_schedule()
    assert config["interval"] == "step"
    values = advance(optimizer, config["scheduler"], 20)
    assert values == pytest.approx(
        [0.25, 0.5, 0.75, 1, 1, 1] + [0.5] * 6 + [0.25] * 6 + [0.2] * 2
    )


def test_step_schedule_without_warmup():
    optimizer, config = make_schedule(warmup_steps=0)
    assert advance(optimizer, config["scheduler"], 8) == pytest.approx(
        [1] * 6 + [0.5] * 2
    )


@pytest.mark.parametrize("split", [2, 4, 7, 19])
def test_schedule_resume_matches_uninterrupted_run(split):
    optimizer, config = make_schedule()
    scheduler = config["scheduler"]
    advance(optimizer, scheduler, split)
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    scheduler_state = copy.deepcopy(scheduler.state_dict())
    expected = advance(optimizer, scheduler, 8)

    restored_optimizer, restored_config = make_schedule()
    restored_config["scheduler"].load_state_dict(scheduler_state)
    restored_optimizer.load_state_dict(optimizer_state)
    actual = advance(restored_optimizer, restored_config["scheduler"], 8)
    assert actual == pytest.approx(expected)


def test_default_epoch_schedule_is_unchanged():
    optimizers, configs = get_optimizers(
        [torch.nn.Parameter(torch.ones(1))],
        dict(lr=1.0, patience=2, factor=0.5, warmup=5),
    )
    assert configs[0]["interval"] == "epoch"
    assert isinstance(configs[0]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert advance(optimizers[0], configs[0]["scheduler"], 5) == [1, 1, 0.5, 0.5, 0.25]


@pytest.mark.parametrize(
    "overrides",
    [
        {"scheduler_interval": "batch"},
        {"scheduler_interval": "epoch"},
        {"warmup_steps": -1},
        {"warmup_steps": 1.5},
        {"patience": 0},
        {"patience": 1.5},
        {"lr": 0},
        {"lr": -1},
        {"warmup": 2},
        {"scheduler": "ReduceLROnPlateau"},
        {"scheduler": "CosineAnnealingWarmRestarts"},
    ],
)
def test_invalid_step_schedule_configuration(overrides):
    with pytest.raises(AssertionError):
        make_schedule(**overrides)
