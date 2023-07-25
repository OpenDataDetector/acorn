"""This module is to save the full pytorch model from a checkpoint
as a Torchscript model that can be used in inference."""

from pathlib import Path

import torch
from gnn4itk_cf import stages
from gnn4itk_cf.stages import *   # noqa

from pytorch_lightning import LightningModule
from gnn4itk_cf.core.core_utils import find_latest_checkpoint

def model_save(stage_name: str, model_name: str, checkpoint_path: str, output_path: str):
    lightning_model = getattr(getattr(stages, stage_name), model_name)
    if not issubclass(lightning_model, LightningModule):
        raise ValueError(f"Model {model_name} is not a LightningModule")

    # find the best checkpoint in the checkpoint path
    checkpoint_path = find_latest_checkpoint(checkpoint_path, templates=["best*.ckpt", "*.ckpt"])
    if not checkpoint_path:
        raise ValueError(f"No checkpoint found in {checkpoint_path}")

    # load the checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    model = lightning_model.load_from_checkpoint(checkpoint_path)

    # exporting to torchscript
    script = model.to_torchscript()

    # save for use in production environment
    outname = Path(output_path) / f"{stage_name}_{model_name}.pt"
    torch.jit.save(script, outname)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Save a model from a checkpoint")
    parser.add_argument("stage", type=str, help="Stage name")
    parser.add_argument("model", type=str, help="Model name")
    parser.add_argument("checkpoint", type=str, help="Checkpoint path")
    parser.add_argument("output", type=str, help="Output path")
    args = parser.parse_args()

    model_save(args.stage, args.model, args.checkpoint, args.output)
