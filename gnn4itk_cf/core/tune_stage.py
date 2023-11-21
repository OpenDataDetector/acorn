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

from .core_utils import str_to_class, get_logger, get_stage_module, get_trainer

import ray
from ray.train.lightning import LightningTrainer, LightningConfigBuilder
from ray import tune, train
from ray.air.config import RunConfig, ScalingConfig, CheckpointConfig

from ray.tune import TuneConfig, Tuner
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.hyperopt import HyperOptSearch

try:
    import wandb    
    from ray.air.integrations.wandb import WandbLoggerCallback
except ImportError:
    wandb = None


def maybe_int(x):
    try:
        return int(x)
    except ValueError:
        return x

@click.command()
@click.argument("base_config_file")
@click.argument("search_space_file")
@click.option("--num_trials", "-n", default=1, help="Number of trials to run", type=int)
@click.option("--num_cpus", default=None, help="Number of CPUs  to initialize. Used by SLURM.", type=int)
def main(base_config_file, search_space_file, num_trials, num_cpus):
    tune_fn(base_config_file, search_space_file, num_trials, num_cpus)


def tune_task(config, base_config_file):    
    with open(base_config_file, "r") as f:
        full_config = yaml.load(f, Loader=yaml.FullLoader)
    
    full_config.update(config)
    config = full_config

    stage = config["stage"]
    model = config["model"]
    stage_module_class = str_to_class(stage, model)
    
    # checkpoint = train.get_checkpoint()
    # checkpoint = checkpoint.as_directory() if checkpoint else None

    stage_module, config, default_root_dir = get_stage_module(config, stage_module_class)
    trainer = get_trainer(config, default_root_dir)
    trainer.fit(stage_module)


# Refactoring to allow for auto-resume and manual resume of training
# 1. We cannot init a model before we know if we are resuming or not
# 2. First check if the module is a lightning module
def tune_fn(base_config_file, search_space_file, num_trials, num_cpus):
    base_config_file = os.path.abspath(base_config_file)

    with open(base_config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
            
    with open(search_space_file, "r") as f:
        search_space = yaml.load(f, Loader=yaml.FullLoader)
        search_space = {
            key: eval(value) if isinstance(value, str) and ("tune." in value) else value
            for key, value in search_space.items()
        }

    print("=" * 80)
    print(f"Base Config: {base_config_file}")
    print("-" * 80)
    for key, value in config.items():
        print(f"{key}: {value}")
    print("=" * 80)

    # setup stage
    os.makedirs(config["stage_dir"], exist_ok=True)

    # num_cpus = os.environ.get("SLURM_JOB_CPUS_PER_NODE", num_cpus)
    # if num_cpus is not None:
    #     num_cpus = int(num_cpus) // 2
    #     print(f"NUM CPUS: {num_cpus}")

    ray.init()
    # ray.init(address=os.environ["ip_head"], _redis_password=os.environ["redis_password"])

    metric_to_monitor = config.get("metric_to_monitor", "val_loss")
    metric_mode = config.get("metric_mode", "min")

    callbacks = None
    if wandb is not None:
        callbacks=[WandbLoggerCallback(
            project=config["project"],
            log_config=True
        )]

    trainable = tune.with_resources(
        tune.with_parameters(
            tune_task,  
            base_config_file=base_config_file
        ),
        resources={
            "cpu": 1,
            "gpu": config.get("gpus", 0)
        }
    )
    
    storage_path = config["stage_dir"]
    name = config["project"] + "_tune"
    path = os.path.join(storage_path, name)

    if tune.Tuner.can_restore(path):
        tuner = tune.Tuner.restore(
            path, 
            trainable=trainable, 
            resume_errored=False,
            resume_unfinished=False,
            restart_errored=False,
            param_space=search_space
        )
    else:
        tuner = tune.Tuner(
            trainable,
            tune_config=TuneConfig(
                metric=metric_to_monitor,
                mode=metric_mode,
                num_samples=num_trials,
                search_alg=HyperOptSearch(),
                # scheduler=ASHAScheduler(
                #     max_t=config["max_epochs"], 
                #     grace_period=1, 
                #     reduction_factor=2
                # ),
            ),
            run_config=RunConfig(
                name=config["project"] + "_tune",
                storage_path=config["stage_dir"],
                callbacks=callbacks,
                checkpoint_config=CheckpointConfig(
                    num_to_keep=1,
                    checkpoint_score_attribute=metric_to_monitor,
                    checkpoint_score_order=metric_mode,
                ),
            ),

            param_space=search_space,
        )
        
    tuner.fit()

if __name__ == "__main__":
    main()
