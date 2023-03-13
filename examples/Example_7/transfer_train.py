"""
A module for training a model with transfer learning. It loads a model from a checkpoint,
potentially with a different decoder layer
"""
import os
import yaml
import logging

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
import click

logging.basicConfig(level=logging.WARNING)

from gnn4itk_cf.stages.node_classifier.models.gravnet import GravNetNodeClassifier


@click.command()
@click.argument("config_file")

def main(config_file):

    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    assert "transfer_type" not in config or config["transfer_type"] in [None, "freeze", "finetune"], "transfer_type must be None, freeze, or finetune"
    model = GravNetNodeClassifier(config)

    checkpoint_callback = ModelCheckpoint(
        monitor="auc", mode="max", save_top_k=1, save_last=True
    )

    if "transfer_type" in config and config["transfer_type"] is not None:
        checkpoint_path = config["transfer_model"]
        checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
        model.load_state_dict(checkpoint["state_dict"], strict=False)

        if config["transfer_type"] == "freeze":
            for name, param in model.named_parameters():
                if "decoder" not in name:
                    param.requires_grad = False

    logger = WandbLogger(project=config["project"], save_dir=os.path.join(config["stage_dir"], "artifacts"), group="FromScratch")
    gradient_clip_val = config["gradient_clip"] if "gradient_clip" in config else None
    track_grad_norm = config["track_grad_norm"] if "track_grad_norm" in config else -1
    trainer = Trainer(
        gpus=config["gpus"],
        max_epochs=config["max_epochs"],
        logger=logger,
        callbacks=[checkpoint_callback],
        gradient_clip_val=gradient_clip_val,
        track_grad_norm=track_grad_norm,
    )
    trainer.fit(model)

if __name__ == "__main__":
    main()