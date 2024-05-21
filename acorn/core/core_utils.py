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

import logging
import os
from pathlib import Path

import torch

try:
    import wandb
except ImportError:
    wandb = None
from datetime import datetime

import yaml
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import (
    CometLogger,
    CSVLogger,
    TensorBoardLogger,
    WandbLogger,
)
from pytorch_lightning.strategies.ddp import DDPStrategy

from acorn import stages
from acorn.stages import *  # noqa  # noqa


def str_to_class(stage, model):
    """
    Convert a string to a class in the stages directory
    """

    return getattr(getattr(stages, stage), model)


def get_default_root_dir():
    if (
        "SLURM_JOB_ID" in os.environ
        and "jupyter" not in os.environ.get("SLURM_JOB_QOS", "")
        and "interactive" not in os.environ.get("SLURM_JOB_QOS", "")
    ):
        return os.path.join(".", os.environ["SLURM_JOB_ID"])
    else:
        return os.path.join(".", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))


def get_logger(config: dict, job_id: str, resume: str):
    """
    Get logger from config. If not specified in config, default to WandbLogger if wandb is instaled if not use CSV logger
    """
    logger = config.get("logger", "CSVLogger" if wandb is None else "WandbLogger")

    if logger == "WandbLogger":
        logging.info("Using Weight and Biases logger")
        logging.info(f"resume: {resume}")
        logger = WandbLogger(
            project=config["project"],
            save_dir=config["stage_dir"],
            id=job_id,
            name=job_id,
            group=config.get("group"),
            resume=resume,
        )
    elif logger == "TensorBoardLogger":
        logging.info("Using Tensorboard logger")
        logger = TensorBoardLogger(
            save_dir=os.path.join(config["stage_dir"], "tensorboard_logs"),
            name=(job_id if job_id is not None else ""),
        )
    elif logger == "CometLogger":
        logging.info("Using Comet logger")
        logger = CometLogger(
            save_dir=config["stage_dir"],
            workspace=os.environ.get("COMET_WORKSPACE"),
            project_name=config["project"],
            rest_api_key=os.environ.get("COMET_API_KEY"),
            experiment_name=config["group"],
        )
    else:
        logging.info("Using CSV logger")
        logger = CSVLogger(
            save_dir=os.path.join(config["stage_dir"], "csv_logs"),
            name=(job_id if job_id is not None else ""),
        )

    return logger


def load_config_and_checkpoint(config_path, default_root_dir):
    # Check if there is a checkpoint to load
    checkpoint = (
        find_latest_checkpoint(default_root_dir)
        if default_root_dir is not None
        else None
    )
    if checkpoint:
        print(f"Loading checkpoint from {checkpoint}")
        return (
            torch.load(checkpoint, map_location=torch.device("cpu"))[
                "hyper_parameters"
            ],
            checkpoint,
        )
    else:
        print("No checkpoint found, loading config from file")
        with open(config_path) as file:
            return yaml.load(file, Loader=yaml.FullLoader), None


def find_latest_checkpoint(checkpoint_base, templates=None):
    if templates is None:
        templates = ["*.ckpt"]
    elif isinstance(templates, str):
        templates = [templates]
    checkpoint_paths = []
    for template in templates:
        checkpoint_paths = checkpoint_paths or [
            str(path) for path in Path(checkpoint_base).rglob(template)
        ]
    return max(checkpoint_paths, key=os.path.getctime) if checkpoint_paths else None


def get_trainer(config, default_root_dir):
    metric_to_monitor = (
        config["metric_to_monitor"] if "metric_to_monitor" in config else "val_loss"
    )
    metric_mode = config["metric_mode"] if "metric_mode" in config else "min"

    logging.info(f"Setting default root dir: {default_root_dir}")
    resume = "allow"

    # why do we require all of this stuff?
    # suggestion: if a training job is run on a slurm system, use slurm job id as default. If not, use the current time stamp as the job id.
    job_id = default_root_dir.rstrip("/").split("/")[-1]

    if (
        isinstance(default_root_dir, str)
        and find_latest_checkpoint(default_root_dir) is not None
    ):
        logging.info(
            f"Found checkpoint from a previous run in {default_root_dir}, resuming from"
            f" {find_latest_checkpoint(default_root_dir)}"
        )

    logging.info(f"Job ID: {job_id}")

    # handle logging
    logger = get_logger(config, job_id, resume)

    # set a suffix for checkpoint name
    filename_suffix = job_id if job_id is not None else ""
    if config.get("logger") == "WandbLogger":
        if (
            hasattr(logger, "experiment")
            and hasattr(logger.experiment, "id")
            and logger.experiment.id is not None
        ):
            filename_suffix = str(logger.experiment.id)

    filename = (
        "best-" + filename_suffix + "-{" + metric_to_monitor + ":5f}" + "-{epoch}"
    )
    accelerator = config.get("accelerator")
    devices = config.get("devices")

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(config["stage_dir"], "artifacts"),
        filename=filename,
        monitor=metric_to_monitor,
        mode=metric_mode,
        save_top_k=config.get("save_top_k", 1),
        save_last=True,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = (
        f"last-{filename_suffix}" + "-{" + metric_to_monitor + ":5f}" + "-{epoch}"
    )

    return Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=config["nodes"],
        max_epochs=config["max_epochs"],
        callbacks=[checkpoint_callback],
        logger=logger,
        precision=config.get("precision", 32),
        strategy=DDPStrategy(find_unused_parameters=False, static_graph=True),
        default_root_dir=default_root_dir,
    )


def get_stage_module(
    config, stage_module_class, checkpoint_path=None, checkpoint_resume_dir=None
):
    # get a default_root_dr
    default_root_dir = get_default_root_dir()

    # if resume from a previous run that fails, allow to specify a checkpoint_resume_dir that must contain checkpoints from previous run
    # if checkpoint_resume_dir exists and contains a checkpoint, set as default_root_dir
    if checkpoint_resume_dir is not None:
        if not os.path.exists(checkpoint_resume_dir):
            raise Exception(
                f"Checkpoint resume directory {checkpoint_resume_dir} does not exist."
            )
        if not find_latest_checkpoint(checkpoint_resume_dir, "*.ckpt"):
            raise Exception(
                "No checkpoint found in checkpoint resume directory"
                f" {checkpoint_resume_dir}."
            )
        default_root_dir = checkpoint_resume_dir

    # if default_root_dir contains checkpoint, use latest checkpoint as starting point, ignore the input checkpoint_path
    if default_root_dir is not None and find_latest_checkpoint(
        default_root_dir, "*.ckpt"
    ):
        checkpoint_path = find_latest_checkpoint(default_root_dir, "*.ckpt")

    # Load a checkpoint if checkpoint_path is not None
    # if load_weights_only is true,
    if checkpoint_path is not None:
        stage_module = stage_module_class.load_from_checkpoint(
            checkpoint_path, **config
        )
    else:
        stage_module = stage_module_class(config)
    return stage_module, config, default_root_dir, checkpoint_path


def load_module(checkpoint_path, stage_module_class):
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    config = checkpoint["hyper_parameters"]
    stage_module = stage_module_class.load_from_checkpoint(
        checkpoint_path=checkpoint_path
    )
    return stage_module, config
