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
import os
import yaml
import click
import torch

from .core_utils import str_to_class, get_logger, get_stage_module

from ray.train.lightning import LightningTrainer, LightningConfigBuilder
from ray import tune
from ray.air.config import RunConfig, ScalingConfig, CheckpointConfig

from ray.tune import TuneConfig, Tuner
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.hyperopt import HyperOptSearch

try:
    import wandb    
    from ray.air.integrations.wandb import WandbLoggerCallback
except ImportError:
    wandb = None


@click.command()
@click.argument("base_config_file")
@click.argument("search_space_file")
@click.option("--num_trials", "-n", default=1, help="Number of trials to run", type=int)
def main(base_config_file, search_space_file, num_trials):
    tune_fn(base_config_file, search_space_file, num_trials)


# Refactoring to allow for auto-resume and manual resume of training
# 1. We cannot init a model before we know if we are resuming or not
# 2. First check if the module is a lightning module
def tune_fn(base_config_file, search_space_file, num_trials):
    with open(base_config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
            
    with open(search_space_file, "r") as f:
        search_space = yaml.load(f, Loader=yaml.FullLoader)
            
    search_space = {
        key: eval(value) if isinstance(value, str) and ("tune." in value) else value
        for key, value in search_space.items()
    }

    print(config)

    stage = config["stage"]
    model = config["model"]
    stage_module_class = str_to_class(stage, model)
    
    stage_module, config, default_root_dir = get_stage_module(config, stage_module_class)
    for key in search_space:
        del stage_module.hparams[key]
    stage_module.save_hyperparameters(stage_module.hparams)

    # setup stage
    os.makedirs(config["stage_dir"], exist_ok=True)

    metric_to_monitor = config.get("metric_to_monitor", "val_loss")
    metric_mode = config.get("metric_mode", "min")

    accelerator = "gpu" if torch.cuda.is_available() else None

    logger = get_logger(config) if wandb is None else None

    # Build trainer config
    static_lightning_config = (
        LightningConfigBuilder()
        .module(cls=stage_module_class)
        .trainer(max_epochs=config["max_epochs"], accelerator=accelerator, logger=logger)
        .checkpointing(monitor=metric_to_monitor, mode=metric_mode, save_top_k=1)
        .fit_params(datamodule=stage_module)
        .build()
    )

    # Build search config as a superset of the trainer config
    search_config = config.copy()
    search_config.update(search_space)
    searchable_lightning_config = (
        LightningConfigBuilder()
        .module(hparams=search_config)
        .build()
    )

    # Ray Tune base run config
    callbacks = None
    if wandb is not None:
        callbacks=[WandbLoggerCallback(
            project=config["project"],
            log_config=True
        )]

    run_config = RunConfig(
        name=config["project"] + "_tune",
        storage_path=config["stage_dir"],
        callbacks=callbacks,
        checkpoint_config=CheckpointConfig(
            num_to_keep=1,
            checkpoint_score_attribute=metric_to_monitor,
            checkpoint_score_order=metric_mode,
        ),
    )

    tune_config = TuneConfig(
        metric=metric_to_monitor,
        mode=metric_mode,
        num_samples=num_trials,
        # search_alg=HyperOptSearch(),
        scheduler=ASHAScheduler(
            max_t=config["max_epochs"], 
            grace_period=1, 
            reduction_factor=2
        ),
    )

    scaling_config = ScalingConfig(
        num_workers=config["nodes"], 
        use_gpu=bool(config.get("gpus", 0)), 
        resources_per_worker={"CPU": 1, "GPU": config.get("gpus", 0)}
    )

    # Define a base LightningTrainer without hyper-parameters for Tuner
    lightning_trainer = LightningTrainer(
        lightning_config=static_lightning_config,
        scaling_config=scaling_config,
        run_config=run_config,
    )

    tuner = Tuner(
        lightning_trainer,
        param_space={"lightning_config": searchable_lightning_config},
        tune_config=tune_config
    )

    for key, value in config.items():
        print(f"{key}: {value}")

    tuner.fit()

if __name__ == "__main__":
    main()
