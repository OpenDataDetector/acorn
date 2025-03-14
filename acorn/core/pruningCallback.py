import torch
import torch.nn.utils.prune as prune
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelPruning

class CheckpointedModelPruning(ModelPruning):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        """Save pruning masks into the checkpoint."""
        pass
        pruning_data = {}

        for name, module in pl_module.named_modules():
            if hasattr(module, "weight_mask"):  # Check if pruning was applied
                pruning_data[name] = {
                    "weight_mask": module.weight_mask.cpu().detach(),
                    "bias_mask": module.bias_mask.cpu().detach() if hasattr(module, "bias_mask") else None
                }

        checkpoint["pruning_state"] = pruning_data
        #print("Pruning state saved in checkpoint.")

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        """Restore pruning masks from the checkpoint."""
        pass
        if "pruning_state" in checkpoint:
            pruning_data = checkpoint["pruning_state"]
            for name, module in pl_module.named_modules():
                if name in pruning_data:
                    masks = pruning_data[name]
                    prune.custom_from_mask(module, name="weight", mask=masks["weight_mask"])
                    
                    if masks["bias_mask"] is not None:
                        prune.custom_from_mask(module, name="bias", mask=masks["bias_mask"])

            print("Pruning state restored from checkpoint.")
