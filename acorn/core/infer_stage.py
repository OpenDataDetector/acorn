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


from torch.profiler import profile, record_function, ProfilerActivity

from pytorch_lightning import Trainer
from pytorch_lightning import LightningModule

from .core_utils import str_to_class, find_latest_checkpoint
from acorn.utils.loading_utils import add_variable_name_prefix_in_config

from pytorch_lightning.callbacks import Callback

@click.command()
@click.argument("config_file")
@click.option("--verbose", "-v", is_flag=True, help="Verbose mode")
@click.option(
    "--checkpoint", "-c", default=None, help="Checkpoint to use for evaluation"
)
def main(config_file, verbose, checkpoint):
    """
    Main function to train a stage. Separate the main and train_stage functions to allow for testing.
    """
    infer(config_file, verbose, checkpoint)


def infer(config_file, verbose=None, checkpoint=None):
    # set up logging
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # load config
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if not config.get("variable_with_prefix"):
        config = add_variable_name_prefix_in_config(config)

    # load stage
    stage = config["stage"]
    model = config["model"]

    stage_module = str_to_class(stage, model)

    if issubclass(stage_module, LightningModule):
        lightning_infer(config, stage_module, checkpoint)
    else:
        stage_module.infer(config)


def lightning_infer(config, stage_module, checkpoint=None):
    checkpoint_path = (
        checkpoint
        if checkpoint
        else find_latest_checkpoint(
            config["stage_dir"], templates=["best*.ckpt", "*.ckpt"]
        )
    )
    if not checkpoint_path:
        print("No checkpoint found")
        sys.exit(1)
    print(f"Loading checkpoint: {checkpoint_path}")

    hparams = torch.load(checkpoint_path, weights_only=False,  map_location=torch.device("cpu"))["hyper_parameters"]
    if config.get("custom_hidden", False):
        from acorn.core.pruning import get_hidden_layers
        hparams["mlp_sizes"] = get_hidden_layers(checkpoint_path)

    stage_module = stage_module.load_from_checkpoint(
        checkpoint_path, map_location=torch.device("cpu"), hparams={**hparams, **config},
    )
    #print("after load called")
    stage_module._hparams = {**stage_module._hparams, **config}
    #print("after hparams")
    if (not config.get("variable_with_prefix")) or config.get(
        "add_variable_name_prefix_in_ckpt"
    ):
        stage_module._hparams = add_variable_name_prefix_in_config(
            stage_module._hparams
        )

    # nEvents = config["data_split"][0] + config["data_split"][1] + config["data_split"][2]
    # profiler=EventProfiler(nEvents, False)
    # stage_module.profiler = profiler

    # # create a callback at the end of the batch (one event processing) to gather the status
    # class ProfilerPerEventCallback(Callback):
    #     def on_predict_batch_end(trainer, pl_module, outputs, batch, batch_idx, sth, dataloader_idx=0):
    #         pl_module.profiler.gatherEventStats(batch_idx["x"].size(dim=0))

    # setup stage
    stage_module.setup(stage="predict")

    accelerator = config.get("accelerator")
    devices = config.get("devices")

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=config["nodes"],
        #profiler=profiler,
        #callbacks=[ProfilerPerEventCallback()]
    )

    from .eventprofiler import Timer
    stage_module.timer = Timer("output.csv")
    with torch.inference_mode():
        #torch.cuda.memory._record_memory_history()
        trainer.predict(stage_module)

        #torch.cuda.memory._dump_snapshot("my_snapshot.pickle")

        # def memToGb(m):
        #     return round(m/1e9, 3)
        # print(memToGb(torch.cuda.max_memory_allocated()))

    stage_module.timer.export()

        # with torch.profiler.profile(
        #     activities=[
        #         torch.profiler.ProfilerActivity.CPU,
        #         torch.profiler.ProfilerActivity.CUDA],
        #     record_shapes=True,
        #     with_stack=True,
        #     profile_memory=True,
        #     with_flops=True
        # ) as prof:
        #     trainer.predict(stage_module)

        # #
        # print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))

    # import torch.nn as nn
    # for name, module in stage_module.named_modules():
    #     if not isinstance(module, nn.BatchNorm1d): continue
    #     print(name, module, module.weight.size(), module.bias.size(), module.running_mean.size(), module.running_var.size())


if __name__ == "__main__":
    main()
