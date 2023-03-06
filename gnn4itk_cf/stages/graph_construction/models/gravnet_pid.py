import torch.nn as nn
import torch
from torch_scatter import scatter_add
from torch_geometric.nn import knn_graph, radius_graph, aggr
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..utils import build_signal_edges
from .gravnet import GravNetMetricLearning

class GravNetPID(GravNetMetricLearning):
    def __init__(self, hparams):
        super().__init__(hparams)

    def get_weights(self, batch, true_edges, truth_map):

        return handle_weighting(batch, self.hparams["weighting"], true_edges=true_edges, truth_map=truth_map)

    def loss_function(self, batch, embedding, weights=None, pred_edges=None, truth=None):
        
        if pred_edges is None:
            assert "edge_index" in batch.keys, "Must provide pred_edges if not in batch"
            pred_edges = batch.edge_index

        if truth is None:
            assert "y" in batch.keys, "Must provide truth if not in batch"
            truth = batch.y

        if weights is None:
            weights = torch.ones_like(truth)

        d = self.get_distances(embedding, pred_edges)

        return self.weighted_hinge_loss(truth, d, weights)

    def pid_hinge_loss(self, truth)

    # def training_step(self, batch, batch_idx):

    #     """
    #     Args:
    #         batch (``list``, required): A list of ``torch.tensor`` objects
    #         batch (``int``, required): The index of the batch

    #     Returns:
    #         ``torch.tensor`` The loss function as a tensor
    #     """

    #     batch.edge_index, embedding = self.get_training_edges(batch)
    #     self.apply_embedding(batch, embedding, batch.edge_index)

    #     batch.edge_index, batch.y, truth_map, true_edges = self.get_truth(batch, batch.edge_index)
    #     weights = self.get_weights(batch, true_edges, truth_map)

    #     d = self.get_distances(embedding, batch.edge_index)
    #     loss = self.pid_hinge_loss(batch.y, d, weights)

    #     self.log("train_loss", loss, batch_size=1, on_step=False, on_epoch=True)

    #     return loss
    
    def get_truth(self, batch, pred_edges):

        # Calculate truth from intersection between Prediction graph and Truth graph
        if "undirected" in self.hparams and self.hparams["undirected"]:
            true_edges = torch.cat(
                [batch.track_edges, batch.track_edges.flip(0)], dim=-1
            )
        else:
            true_edges = batch.track_edges

        # First calculate the "intersection truth", which is sequential
        pred_edges, truth, truth_map = graph_intersection(pred_edges, true_edges, return_y_pred=True, return_truth_to_pred=True, unique_pred=False)

        # Then calculate the "PID truth", which does not require sequentiality
        pid_truth = 

        return pred_edges, truth, truth_map, true_edges

    def log_metrics(self, batch, loss, pred_edges, true_edges, truth, weights):

        signal_true_edges = build_signal_edges(batch, self.hparams["weighting"], true_edges)
        true_pred_edges = pred_edges[:, truth == 1]
        signal_true_pred_edges = pred_edges[:, (truth == 1) & (weights > 0)]

        total_eff = true_pred_edges.shape[1] / true_edges.shape[1]
        signal_eff = signal_true_pred_edges.shape[1] / signal_true_edges.shape[1]
        total_pur = true_pred_edges.shape[1] / pred_edges.shape[1]
        signal_pur = signal_true_pred_edges.shape[1] / pred_edges.shape[1]
        f1 = 2 * (signal_eff * total_pur) / (signal_eff + total_pur)

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log_dict(
            {"val_loss": loss, "lr": current_lr, "total_eff": total_eff, "total_pur": total_pur, "signal_eff": signal_eff, "signal_pur": signal_pur, "f1": f1},
            batch_size=1,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
