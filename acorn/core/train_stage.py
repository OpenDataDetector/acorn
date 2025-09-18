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

try:
    import wandb
except ImportError:
    wandb = None

from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks import ModelPruning
import torch.nn as nn

from .core_utils import (
    str_to_class,
    get_trainer,
    get_stage_module,
)
from acorn.utils.loading_utils import add_variable_name_prefix_in_config


@click.command()
@click.argument("config_file")
# Add an optional click argument to specify the checkpoint to use
@click.option("--checkpoint", "-c", default=None, help="Checkpoint to use for training")
@click.option("--sweep", "-s", default=False, type=bool, help="Run WANDB sweep")
@click.option(
    "--checkpoint_resume_dir",
    default=None,
    help="Pass a default rootdir for saving model checkpoint",
)
@click.option(
    "--load_only_model_parameters",
    default=False,
    type=bool,
    help="Load only model parameters from checkpoint instead of the full training states",
)
def main(
    config_file, checkpoint, sweep, checkpoint_resume_dir, load_only_model_parameters
):
    """
    Main function to train a stage. Separate the main and train_stage functions to allow for testing.
    """
    train(
        config_file,
        checkpoint,
        sweep,
        checkpoint_resume_dir,
        load_only_model_parameters,
    )


# Refactoring to allow for auto-resume and manual resume of training
# 1. We cannot init a model before we know if we are resuming or not
# 2. First check if the module is a lightning module

from pytorch_lightning.callbacks import Callback
class MyPrintingCallback(Callback):

    def on_train_epoch_end(self, trainer, pl_module):
        global stage_module
        epoch = pl_module.current_epoch

        val_loss = trainer.callback_metrics["val_loss"].cpu().numpy()
        if 'eff' in trainer.callback_metrics and 'total_pur' in trainer.callback_metrics:
            efficiency = trainer.callback_metrics['eff']
            total_purity = trainer.callback_metrics['total_pur']
            print(f"\nEpoch {epoch} validation loss {val_loss.item():.6f} Efficiency: {efficiency:.4f}, Total Purity: {total_purity:.4f}") # Pruning {stage_module.getPruningPerc():.3}%")





def train(
    config_file,
    checkpoint=None,
    sweep=False,
    checkpoint_resume_dir=None,
    load_only_model_parameters=False,
):
    # load config
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if not config.get("variable_with_prefix"):
        config = add_variable_name_prefix_in_config(config)

    # allows to use wandb.ai sweep functionality
    # only does wandb when explicitly set log_wandb: true in config
    # additional condition: only initiate wandb when do wandb sweep. Initialize wandb at this stage, the run name will not be the same as SLURM_JOB_ID
    if wandb is not None and config.get("log_wandb", True) and sweep:
        wandb.init(
            project=config["project"],
            entity=config.get("entity", None),
            # track hyperparameters and run metadata
            config=config,
        )
        config.update(dict(wandb.config))

    print(yaml.dump(config))
    # load stage
    stage = config["stage"]
    model = config["model"]
    stage_module_class = str_to_class(stage, model)

    # setup stage
    os.makedirs(config["stage_dir"], exist_ok=True)

    # run training, depending on whether we are using a Lightning trainable model or not
    if issubclass(stage_module_class, LightningModule):
        lightning_train(
            config,
            stage_module_class,
            checkpoint=checkpoint,
            checkpoint_resume_dir=checkpoint_resume_dir,
            load_only_model_parameters=load_only_model_parameters,
            config_file=config_file
        )
    else:
        stage_module = stage_module_class(config)
        stage_module.setup(stage="fit")
        stage_module.train()

def lightning_train(
    config,
    stage_module_class,
    checkpoint=None,
    checkpoint_resume_dir=None,
    load_only_model_parameters=False,
    config_file=None
):
    global stage_module, trainer
    stage_module, ckpt_config, default_root_dir, checkpoint = get_stage_module(
        config,
        stage_module_class,
        checkpoint_path=checkpoint,
        checkpoint_resume_dir=checkpoint_resume_dir,
        hparams_file=config_file
    )
    if (not config.get("variable_with_prefix")) or config.get(
        "add_variable_name_prefix_in_ckpt"
    ):
        stage_module._hparams = add_variable_name_prefix_in_config(
            stage_module._hparams
        )
    trainer = get_trainer(config, default_root_dir)

    if config.get("pruning_allow", True):
        parameters_to_prune = [
            (module, "weight")
            for name, module in stage_module.named_modules()
            if isinstance(module, nn.Linear)
        ]

        pruning_callback = ModelPruning(
            pruning_fn="ln_structured",
            parameters_to_prune=parameters_to_prune,
            amount=config.get("pruning_amount", 0.05),
            apply_pruning=apply_pruning,
            pruning_dim=0,
            use_global_unstructured=False,
            pruning_norm=2
        )

        trainer.callbacks.append(pruning_callback)

        stage_module.pruned = 0
        stage_module.last_pruned = -1

        # to be used during training
        def getPruningPerc(self):
            total_parameters = 0
            pruned_parameters = 0

            if all(False for _ in self.buffers()):
                return 0.

            for name, buf in self.named_buffers():
                total_parameters += buf.numel()
                pruned_parameters += (buf == 0).sum().item()


            return (pruned_parameters / total_parameters) * 100

        stage_module_class.getPruningPerc = getPruningPerc



    stage_module.strict_loading = False
    trainer.callbacks.append(MyPrintingCallback())

    if load_only_model_parameters:
        trainer.fit(stage_module)
    else:
        trainer.fit(stage_module, ckpt_path=checkpoint)

    # for k in stage_module.state_dict().keys():
    #     print(k)

    # for name, buffer in stage_module.named_buffers():
    #     print(name)  # Look for running_mean / running_var here



def apply_pruning(epoch):
    global stage_module, trainer
    val_loss = trainer.callback_metrics["val_loss"].cpu().numpy()

    val_loss_t = 0.005
    if (stage_module.pruned >= 9 and (epoch - stage_module.last_pruned > 10)) or (val_loss < val_loss_t): #0.0021
        stage_module.last_pruned = epoch
        stage_module.pruned += 1

        print(f"Pruning at epoch {epoch} {stage_module.getPruningPerc():.3}% val loss {val_loss}")

        return True

    return False


if __name__ == "__main__":
    main()
