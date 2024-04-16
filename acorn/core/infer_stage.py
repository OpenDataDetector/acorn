# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script:
1. Loads a training config
2. Checks the stage to train
3. Loads the stage module
4. Trains the stage
5. Tests the output
"""


import sys

import yaml
import click
import logging
import torch

from pytorch_lightning import Trainer
from pytorch_lightning import LightningModule

from .core_utils import str_to_class, find_latest_checkpoint


@click.command()
@click.argument("config_file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose mode")
@click.option(
    "--checkpoint", "-c", default=None, help="Checkpoint to use for evaluation"
)
@click.option(
    "--iteration_rate",
    "-r",
    type=(int, int),
    show_default=True,
    default=(0, 1),
    help="When -r is selected, does the usual infer on the best ckpt, and does the infer for k=1(first number) checkpoints that are l=1(second number) apart, and saves them in a dir like /dataset_epoch_n_0/ inside stage_dir",
)
@click.option(
    "--checkpoint_directory",
    "-d",
    default=None,
    help="When using the -r option but /artifact/ dir with the .ckpt files is not in the stage_dir, specify here the parent dir of /artifact/",
)
def main(config_file, verbose, checkpoint, iteration_rate, checkpoint_directory):
    """
    Main function to train a stage. Separate the main and train_stage functions to allow for testing.
    """
    infer(config_file, verbose, checkpoint, iteration_rate, checkpoint_directory)


def infer(
    config_file,
    verbose=None,
    checkpoint=None,
    iteration_rate=(1, 1),
    checkpoint_directory=None,
):
    # set up logging
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # load config
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # load stage
    stage = config["stage"]
    model = config["model"]

    stage_module = str_to_class(stage, model)

    if issubclass(stage_module, LightningModule):
        lightning_infer(
            config,
            stage_module,
            checkpoint=checkpoint,
            iteration_rate=iteration_rate,
            checkpoint_directory=checkpoint_directory,
        )
    else:
        stage_module.infer(config)


def lightning_infer(
    config,
    stage_module,
    checkpoint=None,
    iteration_rate=(1, 1),
    checkpoint_directory=None,
):

    if iteration_rate[0] == 1:
        print("Infer on best checkpoint")
    else:
        print("Infer on multiple checkpoints")

    base_ckpt_dir = (
        checkpoint_directory if checkpoint_directory else config["stage_dir"]
    )
    base_stage_dir = config["stage_dir"]
    checkpoint_path = (
        checkpoint
        if checkpoint
        else find_latest_checkpoint(
            base_ckpt_dir, templates=["best*.ckpt", "*.ckpt"]
        )  # latest_checkpoint not always the best
    )
    if not checkpoint_path:
        print("No checkpoint found")
        sys.exit(1)
    print(f"Loading checkpoint: {checkpoint_path}")
    stage_module = stage_module.load_from_checkpoint(checkpoint_path)
    stage_module._hparams = {**stage_module._hparams, **config}

    # setup stage
    stage_module.setup(stage="predict")
    trainer = Trainer(
        accelerator="gpu" if config["gpus"] else "cpu",
        devices=config["gpus"] or 1,
        num_nodes=config["nodes"],
    )
    with torch.inference_mode():
        trainer.predict(stage_module)

    if iteration_rate[0] != 0:  # if working on selected checkpoints
        for k in range(iteration_rate[0]):
            print("\n\n Infer for k = ", k, "\n\n")
            template = "best*=" + str(k * iteration_rate[1]) + ".ckpt"
            checkpoint_path = find_latest_checkpoint(
                base_ckpt_dir, templates=[template]
            )
            config["stage_dir"] = (
                base_stage_dir + "/dataset_epoch_n_" + str(k * iteration_rate[1])
            )

            if not checkpoint_path:
                print("No checkpoint found")
                sys.exit(1)
            print(f"Loading checkpoint: {checkpoint_path}")
            stage_module = stage_module.load_from_checkpoint(checkpoint_path)
            stage_module._hparams = {**stage_module._hparams, **config}

            # setup stage
            stage_module.setup(stage="predict")
            trainer = Trainer(
                accelerator="gpu" if config["gpus"] else "cpu",
                devices=config["gpus"] or 1,
                num_nodes=config["nodes"],
            )
            with torch.inference_mode():
                trainer.predict(stage_module)


if __name__ == "__main__":
    main()
