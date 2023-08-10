"""This module is to save the full pytorch model from a checkpoint
as a Torchscript model that can be used in inference."""
from typing import Optional
from pathlib import Path

import yaml
import torch
from gnn4itk_cf import stages
from gnn4itk_cf.stages import *   # noqa

from pytorch_lightning import LightningModule
from gnn4itk_cf.core.core_utils import find_latest_checkpoint

def model_save(stage_name: str, model_name: str,
               checkpoint_path: str, output_path: str,
               tag_name: Optional[str] = None):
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
    # with torch.jit.optimized_execution(True):
    script = model.to_torchscript()

    # save for use in production environment
    out_path = Path(output_path)
    if not out_path.exists():
        out_path.mkdir(parents=True, exist_ok=True)

    post_fix = "onnx"
    if tag_name is None:
        outname = out_path / f"{stage_name}-{model_name}.{post_fix}"
    else:
        outname = out_path / f"{stage_name}-{model_name}-{tag_name}.{post_fix}"

    print(f"Saving model to {outname}")

    # perform some dummy inference
    num_spacepoints = 100
    spacepoint_features = 25
    num_edges = 2000
    x = torch.rand(num_spacepoints, spacepoint_features).to(torch.float32)
    edge_list = torch.randint(0, 100, (2, num_edges)).to(torch.int64)
    input_data = (x, edge_list)
    output = script(*input_data)
    print(f"Output shape: {output.shape}")

    # convert the model to onnxruntime
    torch.onnx.export(script, input_data, outname,
                      input_names=["x", "edge_index"],
                      output_names=["output"],
                      dynamic_axes={"x": {0: "num_spacepoints"},
                                    "edge_index": {1: "num_edges"},
                                    "output": {0: "num_edges"}
                                    },
                      do_constant_folding=False,
                      export_params=True,
                      opset_version=16,
                      )

    torch.jit.save(script, "test.pt")  # noqa


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Save a model from a checkpoint")
    parser.add_argument("config", type=str, help="configuration file")
    parser.add_argument("-o", "--output", type=str, help="Output path", default=".")
    parser.add_argument("--tag", type=str, default=None, help="version name")
    args = parser.parse_args()

    config_file = Path(args.config)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file {config_file} not found")

    with open(config_file) as f:
        config = yaml.safe_load(f)

    stage = config["stage"]
    model = config["model"]
    checkpoint = Path(config["stage_dir"]) / "artifacts"
    model_save(stage, model, checkpoint, args.output, args.tag)
