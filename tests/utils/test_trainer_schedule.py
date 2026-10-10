import pytest
import torch
from pytorch_lightning import LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset

from acorn.core import core_utils
from acorn.stages.edge_classifier.edge_classifier_stage import EdgeClassifierStage
from acorn.utils.ml_utils import get_optimizers


class TinyModel(LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters(
            dict(
                lr=0.01,
                scheduler="StepLR",
                scheduler_interval="step",
                warmup=None,
                warmup_steps=4,
                patience=6,
                factor=0.5,
            )
        )
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.used_lrs = []
        self.validation_steps = []

    def configure_optimizers(self):
        return get_optimizers(self.parameters(), self.hparams)

    def training_step(self, batch, batch_idx):
        return (self.weight - batch[0]).square().mean()

    def on_before_optimizer_step(self, optimizer):
        EdgeClassifierStage.on_before_optimizer_step(self, optimizer)
        self.used_lrs.append(optimizer.param_groups[0]["lr"])

    def validation_step(self, batch, batch_idx):
        self.validation_steps.append(self.global_step)


@pytest.mark.parametrize("interval", [1.0, 4])
def test_trainer_forwards_validation_interval(tmp_path, interval):
    config = dict(
        accelerator="cpu",
        devices=1,
        nodes=1,
        max_epochs=2,
        stage_dir=str(tmp_path),
        log_wandb=False,
    )
    if interval != 1.0:
        config["val_check_interval"] = interval
    trainer = core_utils.get_trainer(config, str(tmp_path))
    assert trainer.val_check_interval == interval


def make_trainer(tmp_path, **kwargs):
    return Trainer(
        accelerator="cpu",
        devices=1,
        default_root_dir=tmp_path,
        max_epochs=3,
        accumulate_grad_batches=2,
        val_check_interval=4,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kwargs,
    )


def test_optimizer_steps_with_accumulation_validation_and_resume(tmp_path):
    train = DataLoader(TensorDataset(torch.ones(8, 1)), batch_size=1)
    val = DataLoader(TensorDataset(torch.ones(1, 1)), batch_size=1)
    expected = TinyModel()
    full = make_trainer(tmp_path / "full")
    full.fit(expected, train, val)
    assert expected.used_lrs == pytest.approx(
        [0.0025, 0.005, 0.0075, 0.01, 0.01, 0.01] + [0.005] * 6
    )
    assert expected.validation_steps == [2, 4, 6, 8, 10, 12]

    initial = TinyModel()
    partial = make_trainer(tmp_path / "partial", max_steps=4)
    partial.fit(initial, train, val)
    checkpoint = tmp_path / "resume.ckpt"
    partial.save_checkpoint(checkpoint)

    restored = TinyModel()
    resumed = make_trainer(tmp_path / "resumed")
    resumed.fit(restored, train, val, ckpt_path=str(checkpoint))
    assert initial.used_lrs + restored.used_lrs == pytest.approx(expected.used_lrs)
    torch.testing.assert_close(restored.weight, expected.weight)
