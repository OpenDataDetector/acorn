# Standard library imports
from typing import Any, Callable, Dict, Optional, cast

# Third-party imports
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils import parametrize
from torch.nn.utils.parametrize import ParametrizationList
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks import Callback, ModelPruning
from lightning_utilities.core.apply_func import apply_to_collection

# Local application/library-specific imports
from torch.ao.pruning._experimental.pruner import SaliencyPruner
from torch.ao.pruning._experimental.pruner.base_structured_sparsifier import _get_default_structured_pruning_patterns
from torch.ao.pruning._experimental.pruner.prune_functions import (
    _get_adjusted_next_layer_bias,
    _prune_linear_helper,
    _prune_module_bias,
    _propagate_module_bias,
    prune_linear,
    prune_linear_activation_linear,
)

# Function to prune linear-batch-activation-linear layers combination
# Based on https://github.com/pytorch/pytorch/blob/v2.1.1/torch/ao/pruning/_experimental/pruner/prune_functions.py#L137
def prune_linear_batch_activation_linear(
    linear1: nn.Linear,
    norm: nn.BatchNorm1d,
    activation: Optional[Callable[[Tensor], Tensor]],
    linear2: nn.Linear,
):
    mask = _prune_linear_helper(linear1)
    norm.num_features = linear1.weight.shape[0]
    norm.weight = nn.Parameter(cast(Tensor, norm.weight)[mask])
    norm.bias = nn.Parameter(cast(Tensor, norm.bias)[mask])
    # norm.running_mean = nn.Parameter(cast(Tensor, norm.running_mean)[mask])
    # norm.running_var = nn.Parameter(cast(Tensor, norm.running_var)[mask])

    if getattr(linear1, "prune_bias", False):
        _prune_module_bias(linear1, mask)
    else:
        pruned_biases = _propagate_module_bias(linear1, mask)
        if pruned_biases is not None:
            if activation:
                pruned_biases = activation(pruned_biases)
            linear2.bias = _get_adjusted_next_layer_bias(linear2, pruned_biases, mask)

    with torch.no_grad():
        if parametrize.is_parametrized(linear2):
            parametrization_dict = cast(nn.ModuleDict, linear2.parametrizations)
            weight_parameterizations = cast(
                ParametrizationList, parametrization_dict.weight
            )

            weight_parameterizations.original = nn.Parameter(
                weight_parameterizations.original[:, mask]
            )
            linear2.in_features = weight_parameterizations.original.shape[1]
        else:
            linear2.weight = nn.Parameter(linear2.weight[:, mask])
            linear2.in_features = linear2.weight.shape[1]





# Function to prune linear-layernorm-activation-linear layers combination
def prune_linear_norm_activation_linear(
    linear1: nn.Linear,
    layernorm: nn.LayerNorm,
    activation: Optional[Callable[[Tensor], Tensor]],
    linear2: nn.Linear,
):
    mask = _prune_linear_helper(linear1)

    layernorm.normalized_shape = (linear1.out_features,)
    if hasattr(layernorm, "weight") and layernorm.weight is not None:
        layernorm.weight = nn.Parameter(layernorm.weight[mask])
    if hasattr(layernorm, "bias") and layernorm.bias is not None:
        layernorm.bias = nn.Parameter(layernorm.bias[mask])


    if getattr(linear1, "prune_bias", False):
        _prune_module_bias(linear1, mask)
    else:
        pruned_biases = _propagate_module_bias(linear1, mask)
        if pruned_biases is not None:
            if activation:
                pruned_biases = activation(pruned_biases)
            linear2.bias = _get_adjusted_next_layer_bias(linear2, pruned_biases, mask)

    with torch.no_grad():
        if parametrize.is_parametrized(linear2):
            parametrization_dict = cast(nn.ModuleDict, linear2.parametrizations)
            weight_parameterizations = cast(
                ParametrizationList, parametrization_dict.weight
            )

            weight_parameterizations.original = nn.Parameter(
                weight_parameterizations.original[:, mask]
            )
            linear2.in_features = weight_parameterizations.original.shape[1]
        else:
            linear2.weight = nn.Parameter(linear2.weight[:, mask])
            linear2.in_features = linear2.weight.shape[1]



# Extend a list of the network layer patterns that can be pruned
def getPruningPatterns():
    # def prune_linear_batch_relu_linear(
    #     c1: nn.Linear,
    #     pool: nn.BatchNorm1d,
    #     activation: Optional[Callable[[Tensor], Tensor]],
    #     c2: nn.Linear,
    # ) -> None:
    #     prune_linear_batch_activation_linear(c1, pool, activation, c2)


    def prune_linear_activation(
        c1: nn.Linear,
        activation: Optional[Callable[[Tensor], Tensor]]
    ) -> None:
        # pruning it as linear reshapes the output
        prune_linear(c1)

    
    my_patterns = {
        (nn.Linear, nn.LayerNorm, nn.ReLU, nn.Linear): prune_linear_norm_activation_linear,
        (nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear): prune_linear_batch_activation_linear,
        (nn.Linear, nn.ReLU): prune_linear_activation,
    }
    
    patterns = _get_default_structured_pruning_patterns()
    patterns.update(my_patterns)

    return patterns


def get_hidden_layers(ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)["state_dict"]

    mlp_sizes={}
    mlp_sizes["node_encoder"] = [
        #checkpoint["node_encoder.0.weight"].size()[1],
        checkpoint["node_encoder.0.weight"].size()[0],
        checkpoint["node_encoder.3.weight"].size()[0],
        checkpoint["node_encoder.6.weight"].size()[0]
    ]

    mlp_sizes["edge_encoder"] = [
        #checkpoint["edge_encoder.0.weight"].size()[1],
        checkpoint["edge_encoder.0.weight"].size()[0],
        checkpoint["edge_encoder.3.weight"].size()[0],
        checkpoint["edge_encoder.6.weight"].size()[0]
    ]

    mlp_sizes["edge_decoder"] = [
        #checkpoint["edge_decoder.0.weight"].size()[1],
        checkpoint["edge_decoder.0.weight"].size()[0],
        checkpoint["edge_decoder.3.weight"].size()[0],
        checkpoint["edge_decoder.6.weight"].size()[0]
    ]

    mlp_sizes["edge_output_transform"] = [
        #heckpoint["edge_output_transform.0.weight"].size()[1],
        checkpoint["edge_output_transform.0.weight"].size()[0],
        checkpoint["edge_output_transform.3.weight"].size()[0],
    ]

    for i in range(8):
        mlp_sizes[f"node_network.{i}"] = [
            #checkpoint[f"node_network.{i}.0.weight"].size()[1],
            checkpoint[f"node_network.{i}.0.weight"].size()[0],
            checkpoint[f"node_network.{i}.3.weight"].size()[0],
            checkpoint[f"node_network.{i}.6.weight"].size()[0],
        ]

        mlp_sizes[f"edge_network.{i}"] = [
            #checkpoint[f"edge_network.{i}.0.weight"].size()[1],
            checkpoint[f"edge_network.{i}.0.weight"].size()[0],
            checkpoint[f"edge_network.{i}.3.weight"].size()[0],
            checkpoint[f"edge_network.{i}.6.weight"].size()[0],
        ]

    return mlp_sizes