import torch
from torch.nn import functional as F
import torchmetrics

from .gravnet import GravNetNodeRegressor

class GravNetNodeRegressorBinary(GravNetNodeRegressor):
    def __init__(self, hparams):
        super().__init__(hparams)

    def loss_function(self, output, batch):

        truth = torch.stack(
            [
                batch[f"{target}_nodewise"]
                for target in self.hparams["regression_targets"]
            ],
            dim=-1,
        ).float()

        # Remove pt=0 from the truth and output
        truth = truth[batch["pt_nodewise"] != 0]
        output = output[batch["pt_nodewise"] != 0]

        # Make the truth binary
        truth = (truth > self.hparams["binary_threshold"]).float()

        return F.binary_cross_entropy_with_logits(output.squeeze(), truth.squeeze())
    
    def log_metrics(self, output, all_truth, loss):

        """
        We are now logging metrics for a binary threshold target
        """

        # Convert the truth to binary
        all_truth = (all_truth > self.hparams["binary_threshold"]).int().squeeze()

        # Get accuracy, efficiency and purity metrics in binary
        acc = torchmetrics.functional.classification.binary_accuracy(output.squeeze(), all_truth)
        eff = torchmetrics.functional.classification.binary_recall(output.squeeze(), all_truth)
        pur = torchmetrics.functional.classification.binary_precision(output.squeeze(), all_truth)
        auc = torchmetrics.functional.classification.binary_auroc(output.squeeze(), all_truth)

        # Log metrics
        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log_dict({"val_loss": loss, "acc": acc, "eff": eff, "pur": pur, "auc": auc, "lr": current_lr}, on_step=False, on_epoch=True)
