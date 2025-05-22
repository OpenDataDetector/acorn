
import logging
import yaml

import torch
from torch import nn

from acorn.core.core_utils import str_to_class
from acorn.core.pruning import getPruningPatterns

from pytorch_lightning import Trainer
from pytorch_lightning.utilities.compile import _maybe_unwrap_optimized, _verify_strategy_supports_compile
from torch.ao.pruning._experimental.pruner import SaliencyPruner

# Use the Saliency Pruner to 
def prune_linear(module):
    def getSparisty(layer, doAlignment=False):

        nonzero = torch.count_nonzero(layer.weight)

        if doAlignment:
            # size of the pruned layer
            nonzero_rows = nonzero / layer.weight.size()[-1]

            print(layer.weight.size(), nonzero, nonzero_rows)

            if nonzero_rows % 4 != 0: # pytorch alignment
                #
                print(int(nonzero_rows % 4))
                nonzero +=  int(4 - (nonzero_rows % 4)) * layer.weight.size()[-1]
                print(nonzero, nonzero/layer.weight.size()[-1])
                #lslsls
        return(nonzero/torch.numel(layer.weight)).item()

    # Prepare list of parameters to prune
    pruning_config = []
    i = -1
    for layer in module:
        i+=1
        if not isinstance(layer, nn.Linear): continue

        # Calculate the pruning percentage equal to number of 0 parameters in the pruned matrix
        sparsity = 1 - getSparisty(layer, True)

        pruning_config.append(
            {"tensor_fqn": f"{i}.weight", "sparsity_level": sparsity},
        )
        # print(layer.weight,
        #     {"tensor_fqn": f"{i}.weight", "sparsity_level": sparsity})

    pruning_config = pruning_config[:-1] # the last layer is not densified to not change the network output size

    # Apply pruning
    pruner = SaliencyPruner({"prune_bias": False}, patterns=getPruningPatterns())
    pruner.prepare(module, pruning_config)
    pruner.enable_mask_update = True
    pruner.step()

    return pruner.prune()


def translate(config, verbose=None, checkpoint_path=None):
    # Set up logging
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # Create a model instance
    stage = config["stage"]
    model = config["model"]

    stage_module_class = str_to_class(stage, model)

    stage_module = stage_module_class.load_from_checkpoint(
        checkpoint_path, map_location=torch.device("cpu")
    )
    stage_module._hparams = {**stage_module._hparams, **config}

    print(count_parameters(stage_module))

    # Apply pruning steps - for InteractionGNN2
    prune_linear(stage_module.node_encoder)
    prune_linear(stage_module.edge_encoder)
    prune_linear(stage_module.edge_decoder)
    prune_linear(stage_module.edge_output_transform)

    for i in range(8):
        prune_linear(stage_module.node_network[i])
        prune_linear(stage_module.edge_network[i])    


    stage_module._hparams["hidden_pruned"] = stage_module.node_encoder[0].weight.size()[0]
    print(f"Number of rows in the densified matrix {stage_module._hparams['hidden_pruned']}")

    # Save the checkpoint
    oldName = checkpoint_path.split("/")[-1].split(".ckpt")
    name = oldName[0] + "_dense.ckpt"

    #print(stage_module.state_dict())
    print("Sizes after densifying")
    for module in stage_module.state_dict():
        if "weight" in module:
            print(module, stage_module.state_dict()[module].size())


    old_ckpt = torch.load(checkpoint_path, weights_only=False)
    old_ckpt["state_dict"] = stage_module.state_dict()
    torch.save(old_ckpt, name)

    # accelerator = config.get("accelerator")
    # devices = config.get("devices")
    # trainer = Trainer(
    #     accelerator=accelerator,
    #     devices=devices,
    #     num_nodes=config["nodes"],
    #     max_epochs=0
    # )

    # model = _maybe_unwrap_optimized(stage_module)
    # trainer.strategy._lightning_module = model
    # _verify_strategy_supports_compile(model, trainer.strategy)
    # trainer.save_checkpoint(name)

    print(count_parameters(stage_module))


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'Total Parameters': total_params,
        'Trainable Parameters': trainable_params
    }

if __name__ == "__main__":

    # TODO - handle yamls and the checkpoint just like in the other ACORN stages
    config_file="translating.yaml"
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    translate(config, checkpoint_path=config["checkpoint"])