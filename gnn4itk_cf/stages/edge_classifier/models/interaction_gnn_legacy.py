import sys

import torch.nn as nn
from torch.nn import Linear
from torch.nn.init import (
    uniform_,
    normal_,
    xavier_uniform_,
    xavier_normal_,
    kaiming_uniform_,
    kaiming_normal_,
)
import torch
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean, scatter_max
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import roc_auc_score

from ..edge_classifier_stage import EdgeClassifierStage

sys.path.append("/home/iwsatlas1/bhuth/exatrkx/Tracking-ML-Exa.TrkX/Pipelines/TrackML_Example")

from LightningModules.GNN.Models.interaction_gnn import InteractionGNN as OldInteractionGNN


class LegacyInteractionGNN(EdgeClassifierStage):

    """
    An interaction network class
    """

    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        self.legacy_impl = OldInteractionGNN(hparams)

        if "weight" in hparams:
            logging.warning("Parameter 'weight' ignored in favour of new weighting mechanism")

        # x = torch.Tensor([[1,2,3],[2,3,4],[3,4,5],[12,13,14]]).float().cuda()
        # edge_index = torch.Tensor([
        #     [0,1,2,1],
        #     [1,2,3,3]
        # ]).long().cuda()
        #
        # self.legacy_impl.cuda()
        # with torch.no_grad():
        #     print(self.legacy_impl(x,edge_index))
        # exit()


    def forward_batch(self, batch):
        x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        edge_index = batch.edge_index

        if "undirected" in self.hparams and self.hparams["undirected"]:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=-1)

        # print("\nSHAPES",x.shape, edge_index.shape,flush=True)
        # print("\nEDGES", edge_index[:, :3], flush=True)
        return self.legacy_impl(x, edge_index)


    def forward(self, x, edge_index):
        return self.legacy_impl(x, edge_index)


    def validation_epoch_end(self, outputs):

        if len(outputs) > 0:
            loss = torch.stack([x["loss"] for x in outputs]).mean()
            output = torch.cat([x["output"] for x in outputs])

            if "undirected" in self.hparams and self.hparams["undirected"]:
                all_truth = torch.cat([ x["all_truth"].repeat(2) for x in outputs])
                target_truth = torch.cat([x["target_truth"].repeat(2) for x in outputs])
            else:
                all_truth = torch.cat([x["all_truth"] for x in outputs])
                target_truth = torch.cat([x["target_truth"] for x in outputs])


            self.log_metrics(output, all_truth, target_truth, loss)


    def loss_function(self, output, batch):
        y = batch.y.float()
        weights = batch.weights.float()
        if "undirected" in self.hparams and self.hparams["undirected"]:
            y = y.repeat(2)
            weights = weights.repeat(2)

        if "weight" in self.hparams:
            return F.binary_cross_entropy_with_logits(
                output, y, weight=None, pos_weight=torch.tensor(self.hparams["weight"])
            )
        else:
            return F.binary_cross_entropy_with_logits(
                output, y, weight=weights, pos_weight=None
            )


    def save_edge_scores(self, event, output, dataset):

        # print(output.shape, event.y.shape, event.scores.shape, event.weights.shape)

        if "undirected" in self.hparams and self.hparams["undirected"]:
            l = len(output)//2
            output = 0.5 * (output[:l] + output[l:])

            # event.scores = 0.5 * (event.scores[:l] + event.scores[l:])
            # event.y = event.y[:l]
            # event.edge_index = event.edge_index[:l]
            # event.weights = event.weights[:l]

        assert len(output) == len(event.y) == len(event.weights)

        super().save_edge_scores(event, output, dataset)

    # def loss_function(self, output, batch):
    #     if "undirected" in self.hparams and self.hparams["undirected"]:
    #         batch.y = batch.y.repeat(2)
    #         batch.weights = batch.weights.repeat(2)
    #
    #     batch.y = batch.y.float()
    #     batch.weights = batch.weights.float()
    #
    #     assert len(output) == len(batch.y)
    #
    #     return super().loss_function(output, batch)

    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_idx,
        optimizer_closure=None,
        on_tpu=False,
        using_native_amp=False,
        using_lbfgs=False,
    ):
        # warm up lr
        if (self.hparams["warmup"] is not None) and (
            self.trainer.global_step < self.hparams["warmup"]
        ):
            lr_scale = min(
                1.0, float(self.trainer.global_step + 1) / self.hparams["warmup"]
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()


    def configure_optimizers(self):
        optimizer = [
            torch.optim.AdamW(
                self.parameters(),
                lr=(self.hparams["lr"]),
                betas=(0.9, 0.999),
                eps=1e-08,
                amsgrad=True,
            )
        ]
        scheduler = [
            {
                "scheduler": torch.optim.lr_scheduler.StepLR(
                    optimizer[0],
                    step_size=self.hparams["patience"],
                    gamma=self.hparams["factor"],
                ),
                "interval": "epoch",
                "frequency": 1,
            }
        ]
        return optimizer, scheduler
