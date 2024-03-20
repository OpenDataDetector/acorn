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

try:
    import wandb
except ImportError:
    wandb = None

import torch.nn.utils.prune as prune
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks import ModelPruning

from brevitas.nn import QuantLinear
import torch.onnx
#from .core_utils import onnx_export



from .core_utils import str_to_class, get_trainer, get_stage_module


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
def main(config_file, checkpoint, sweep, checkpoint_resume_dir):
    """
    Main function to train a stage. Separate the main and train_stage functions to allow for testing.
    """
    train(config_file, checkpoint, sweep, checkpoint_resume_dir)


# Refactoring to allow for auto-resume and manual resume of training
# 1. We cannot init a model before we know if we are resuming or not
# 2. First check if the module is a lightning module


def train(config_file, checkpoint=None, sweep=False, checkpoint_resume_dir=None):
    # load config
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # allows to use wandb.ai sweep functionality
    # only does wandb when explicitly set log_wandb: true in config
    # additional condition: only initiate wandb when do wandb sweep. Initialize wandb at this stage, the run name will not be the same as SLURM_JOB_ID
    if wandb is not None and config.get("log_wandb", True) and sweep:
        wandb.init(
            project=config["project"],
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
        )
    else:
        stage_module = stage_module_class(config)
        
        stage_module.setup(stage="fit")
        stage_module.train()
##########################
        
def lightning_train(config, stage_module_class, checkpoint=None, checkpoint_resume_dir=None):
    global stage_module, trainer
    stage_module, ckpt_config, default_root_dir = get_stage_module(
        config,
        stage_module_class,
        checkpoint_path=checkpoint,
        checkpoint_resume_dir=checkpoint_resume_dir,
    )

    trainer = get_trainer(config, default_root_dir)

    if config.get("pruning_allow", False):
        parameters_to_prune = [
            (module, "weight")
            for name, module in stage_module.named_modules()
            if isinstance(module, QuantLinear)
        ]

        pruning_callback = ModelPruning(
            pruning_fn="l1_unstructured",
            parameters_to_prune=parameters_to_prune,
            amount=config["pruning_amount"],
            apply_pruning=apply_pruning,
        )

        trainer.callbacks.append(pruning_callback)

    trainer.fit(stage_module)

    # Count pruned and unpruned parameters
    total_parameters = 0
    pruned_parameters = 0

    for name, param in stage_module.named_parameters():
        total_parameters += param.numel()
        if 'weight' in name:  # Check if the parameter is a weight tensor
            pruned_parameters += (param == 0).sum().item()

    unpruned_parameters = total_parameters - pruned_parameters
    pruning_percentage = (pruned_parameters / total_parameters) * 100

    print(f"Total parameters: {total_parameters}")
    print(f"Pruned parameters: {pruned_parameters}")
    print(f"Unpruned parameters: {unpruned_parameters}")
    print(f"Pruning Percentage: {pruning_percentage:.2f}%")

def apply_pruning(epoch):
    val_loss = trainer.callback_metrics["val_loss"].cpu().numpy()

    # Check for the pruning condition if the number of prunings is greater than or equal to 9
    # OR if the validation loss is less than 0.0020 (for 1K_48_qat_6: 0.0009836)
    if (stage_module.pruned >= 9 and (epoch - stage_module.last_pruned > 50)) or (val_loss < 0.00211): #0.0021
        stage_module.last_pruned = epoch
        stage_module.pruned += 1
        stage_module.log("pruned", stage_module.pruned)
        print("Pruning at epoch", epoch)
        print("Validation Loss:", val_loss.item())

        # Print efficiency and total purity
        if 'eff' in trainer.callback_metrics and 'total_pur' in trainer.callback_metrics:
            efficiency = trainer.callback_metrics['eff']
            total_purity = trainer.callback_metrics['total_pur']
            print(f"Efficiency: {efficiency:.4f}, Total Purity: {total_purity:.4f}")

        return True

    return False



########################
if __name__ == "__main__":
    main()
