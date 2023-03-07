import torch.nn as nn
import torch
from torch_scatter import scatter_add
from torch_geometric.nn import knn_graph, radius_graph, aggr
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..utils import handle_weighting, build_signal_edges
from .utils import build_edges, graph_intersection
from gnn4itk_cf.utils import map_tensor_handler 
from .gravnet import GravNetMetricLearning

class GravNetPID(GravNetMetricLearning):
    def __init__(self, hparams):
        super().__init__(hparams)

    def get_weights(self, batch, true_edges, truth_map):
        """
        For now, just return uniform weighting.
        TODO: Implement a weighting scheme that can handle non-sequential hits...
        """

        # Check if in train or val mode
        if hasattr(self, "trainer") and self.trainer.state.stage =="train":
            return torch.ones_like(batch.y, dtype=torch.float32)
        else:
            return handle_weighting(batch, self.hparams["weighting"], true_edges=true_edges, truth_map=truth_map)
            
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

        if hasattr(self, "trainer") and self.trainer.state.stage =="train":
            # Then calculate the "PID truth", which does not require sequentiality
            nodewise_pid = map_tensor_handler(batch.particle_id, output_type="node-like", track_edges=batch.track_edges)
            pid_truth = nodewise_pid[pred_edges[0]] == nodewise_pid[pred_edges[1]]
            truth = truth | pid_truth

        return pred_edges, truth, truth_map, true_edges

    def shared_evaluation(self, batch, knn_radius, knn_num):

        embedding = self.apply_embedding(batch)

        # Build whole KNN graph
        batch.edge_index = build_edges(
            query=embedding, database=embedding, indices=None, r_max=knn_radius, k_max=knn_num, backend="FRNN"
        )

        # Calculate truth from intersection between Prediction graph and Truth graph
        batch.edge_index, batch.y, batch.truth_map, true_edges = self.get_truth(batch, batch.edge_index)
        
        # Then calculate the "PID truth", which does not require sequentiality
        nodewise_pid = map_tensor_handler(batch.particle_id, output_type="node-like", num_nodes=batch.num_nodes, track_edges=batch.track_edges)
        pid_truth = nodewise_pid[batch.edge_index[0]] == nodewise_pid[batch.edge_index[1]]
        pid_truth = batch.y | pid_truth

        weights = self.get_weights(batch, true_edges, batch.truth_map)
        pid_weights = torch.ones_like(pid_truth, dtype=torch.float32)

        d = self.get_distances(
            embedding, batch.edge_index
        )

        loss = self.weighted_hinge_loss(batch.y, d, weights)
        pid_loss = self.weighted_hinge_loss(pid_truth, d, pid_weights)

        if hasattr(self, "trainer") and self.trainer.state.stage in ["train", "validate"]:
            self.log_metrics(batch, loss, pid_loss, batch.edge_index, true_edges, batch.y, pid_truth, weights)

        return {
            "loss": loss,
            "distances": d,
            "preds": embedding,
            "truth_graph": true_edges,
        }

    def log_metrics(self, batch, loss, pid_loss, pred_edges, true_edges, truth, pid_truth, weights):
        """ 
        Now we have two efficiencies and three purities:
        - Signal eff: Efficiency of signal edges (true signal edges / total signal edges)
        - Signal pur: Purity of signal edges (true signal edges / total predicted edges)
        - Total eff: Efficiency of all edges (true edges / total true edges)
        - Total pur: Purity of all edges (true edges / total predicted edges)
        - PID pur: Purity of PID edges (true PID edges / total predicted edges)
        """

        signal_true_edges = build_signal_edges(batch, self.hparams["weighting"], true_edges)
        true_pred_edges = pred_edges[:, truth == 1]
        signal_true_pred_edges = pred_edges[:, (truth == 1) & (weights > 0)]
        pid_true_pred_edges = pred_edges[:, (pid_truth == 1)]

        total_eff = true_pred_edges.shape[1] / true_edges.shape[1]
        signal_eff = signal_true_pred_edges.shape[1] / signal_true_edges.shape[1]
        total_pur = true_pred_edges.shape[1] / pred_edges.shape[1]
        signal_pur = signal_true_pred_edges.shape[1] / pred_edges.shape[1]
        pid_pur = pid_true_pred_edges.shape[1] / pred_edges.shape[1]
        f1 = 2 * (signal_eff * total_pur) / (signal_eff + total_pur)

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log_dict(
            {"val_loss": loss, "val_pid_loss": pid_loss, "pid_pur": pid_pur,
             "lr": current_lr, "total_eff": total_eff, "total_pur": total_pur, 
             "signal_eff": signal_eff, "signal_pur": signal_pur, "f1": f1},
            batch_size=1,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
