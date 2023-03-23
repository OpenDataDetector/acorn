from torch_geometric.data import Dataset
from torch_geometric.data import Data
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import aggr
from torch_geometric.nn.pool import global_mean_pool
from torch_geometric.utils import to_scipy_sparse_matrix
import scipy.sparse as sps
import warnings
from typing import Type
import functools

import torch.nn.functional as F

from ..track_regressor_stage import TrackRegressorStage
from .utils import make_mlp


class ToyRegressorGNN(TrackRegressorStage):
    def __init__(self, hparams):
        super().__init__(hparams)

        # Construct architecture
        # -------------------------

        self.gnn_network = InteractionGNN(hparams)

        self.output_network = make_mlp(
            hparams["hidden"],
            [hparams["final_hidden"]] * hparams["nb_layer"] + [1],
            hidden_activation=hparams["activation"],
            output_activation=None,
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )
        self.median_aggregation = aggr.MedianAggregation()

        self.dataset_class = ToyGraphDataset
            
        self.save_hyperparameters(hparams)

    def get_node_labels(self, edge_index):

        # Convert to sparse scipy array
        sparse_edges = to_scipy_sparse_matrix(edge_index)

        # Run connected components
        _, candidate_labels = sps.csgraph.connected_components(sparse_edges, directed=False, return_labels=True)  

        return torch.from_numpy(candidate_labels).long().to(self.device)


    def forward(self, batch):

        x = self.gnn_network(batch)
        
        # Get node labels using connected components
        node_labels = self.get_node_labels(batch.edge_index)

        # Aggregate node features using node labels
        x = global_mean_pool(x, node_labels)

        # Apply output network
        return self.output_network(x), node_labels

    def training_step(self, batch, batch_idx):
        output, node_labels = self(batch)
        truth = self.get_truth(batch, node_labels)

        loss = self.loss_function(output, truth)

        self.log("train_loss", loss)

        return loss

    def loss_function(self, output, truth):
        """
        Applies a nodewise loss function to the output of the model, given the list of regression targets
        """

        if "loss_function" not in self.hparams or self.hparams["loss_function"] == "mse":
            return F.mse_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "smooth":
            return F.smooth_l1_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "poisson":
            return F.poisson_nll_loss(output, truth, log_input=False)

    def shared_evaluation(self, batch, batch_idx):
        
        output, node_labels = self(batch)
        truth = self.get_truth(batch, node_labels)

        loss = self.loss_function(output, truth)   

        return {"loss": loss, "all_truth": truth, "output": output}

    def get_truth(self, batch, node_labels):
        """
        Given the labels for each node, do a median aggregation on the batch.pt to get the truth for each track
        """

        return self.median_aggregation(batch.pt, node_labels)

def ignore_warning(warning: Type[Warning]):
    """
    Ignore a given warning occurring during method execution.
    Args:
        warning (Warning): warning type to ignore.
    Returns:
        the inner function
    """

    def inner(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category= warning)
                return func(*args, **kwargs)

        return wrapper

    return inner

class ToyGraphDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name = None, num_events = None, stage="fit", hparams=None, transform=None, pre_transform=None, pre_filter=None, **kwargs):
        super().__init__(input_dir, transform, pre_transform, pre_filter)

        self.hparams = hparams
        self.num_events = num_events

        self.events = []
        self.events.extend(self.generate_toy_event() for _ in range(self.num_events))
        
    def len(self):
        return self.num_events

    def get(self, idx):

        return self.events[idx]
        
    @ignore_warning(RuntimeWarning)
    def generate_toy_event(self):

        tracks = []
        edge_index = []
        total_hits = 0
        # Generate all the tracks
        while len(tracks) < self.hparams["num_tracks"]:
            track = self.generate_single_track( self.hparams["min_pt"], self.hparams["max_pt"], self.hparams["num_layers"], self.hparams["detector_width"])
            if len(track[0]) == self.hparams["num_layers"]:
                if "track_length" in self.hparams and self.hparams["track_length"]:
                    # Mask a random number of layers between random_start and random_start + track_length
                    # mask = np.zeros(self.hparams["num_layers"], dtype=bool)
                    # random_start = np.random.randint(0, self.hparams["num_layers"] - self.hparams["track_length"] + 1)
                    # mask[random_start:random_start + self.hparams["track_length"]] = True

                    # Mask a random number of layers between random_start and random_start + random_track_length
                    # Random_track_length is between track_length and num_layers
                    random_track_length = np.random.randint(self.hparams["track_length"], self.hparams["num_layers"] + 1)
                    random_start = np.random.randint(0, self.hparams["num_layers"] - random_track_length + 1)
                    mask = np.zeros(self.hparams["num_layers"], dtype=bool)
                    mask[random_start:random_start + random_track_length] = True
                    track[0] = track[0][mask]
                    track[1] = track[1][mask]
                
                tracks.append(track)
                edges = np.vstack([np.arange(len(track[0]) - 1), np.arange(1, len(track[0]))]).T
                # Edge index needs to be incremented by the number of nodes in the previous tracks
                edges += total_hits
                edge_index.append(edges)
                total_hits += len(track[0])

        # Stack together track features
        x = np.vstack([track[0] for track in tracks])
        pt = np.hstack([track[1] for track in tracks])
        edge_index = np.vstack(edge_index)

        return Data(x= torch.from_numpy(x).float(), pt = torch.from_numpy(pt).float().unsqueeze(-1), edge_index = torch.from_numpy(edge_index).long().T)

    def generate_single_track(self, min_pt, max_pt, num_layers, detector_width):

        pt = np.random.uniform(min_pt, max_pt)
        theta = np.random.uniform(0, np.pi)
        sign = np.random.choice([-1, 1])

        x = np.linspace(0.05, detector_width + 0.05, num = num_layers, endpoint=False)
        y = sign*(np.sqrt(pt**2 - (x - pt*np.cos(theta))**2) - pt*np.sin(theta))
        
        mask = (y == y)
        x, y = x[mask], y[mask]
        pt = pt*np.ones_like(x)

        return [np.vstack([x, y]).T, pt]


class InteractionGNN(torch.nn.Module):

    """
    An interaction network class
    """

    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        # Define the dataset to be used, if not using the default

        self.hparams = hparams
        self.setup_aggregation()  

        hparams["batchnorm"] = (
            False if "batchnorm" not in hparams else hparams["batchnorm"]
        )
        hparams["output_activation"] = (
            None if "output_activation" not in hparams else hparams["output_activation"]
        )

        # Setup input network
        self.node_encoder = make_mlp(
            2,
            [hparams["hidden"]] * hparams["nb_layer"],
            output_activation=hparams["activation"],
            hidden_activation=hparams["activation"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )

        # The edge network computes new edge features from connected nodes
        self.edge_encoder = make_mlp(
            2 * (hparams["hidden"]),
            [hparams["hidden"]] * hparams["nb_layer"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=hparams["activation"],
            hidden_activation=hparams["activation"],
        )

        # The edge network computes new edge features from connected nodes
        self.edge_network = make_mlp(
            3 * hparams["hidden"],
            [hparams["hidden"]] * hparams["nb_layer"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=hparams["activation"],
            hidden_activation=hparams["activation"],
        )

        # The node network computes new node features
        self.node_network = make_mlp(
            self.network_input_size,
            [hparams["hidden"]] * hparams["nb_layer"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=None,
            hidden_activation=hparams["activation"],
        )


    def message_step(self, x, start, end, e):

        # Compute new node features
        edge_messages = torch.cat([
            self.aggregation(e, end, dim_size=x.shape[0]),
            self.aggregation(e, start, dim_size=x.shape[0]),
        ], dim=-1)

        node_inputs = torch.cat([x, edge_messages], dim=-1)

        x_out = self.node_network(node_inputs)

        # Compute new edge features
        edge_inputs = torch.cat([x_out[start], x_out[end], e], dim=-1)
        e_out = self.edge_network(edge_inputs)

        return x_out, e_out

    def forward(self, batch):

        x = batch.x
        start, end = batch.edge_index
        if "undirected" in self.hparams and self.hparams["undirected"]:
            start, end = torch.cat([start, end]), torch.cat([end, start])

        # Encode the graph features into the hidden space
        x.requires_grad = True
        x = checkpoint(self.node_encoder, x)
        if self.hparams["n_graph_iters"] >= 1:
            e = checkpoint(self.edge_encoder, torch.cat([x[start], x[end]], dim=1))

        # Loop over iterations of edge and node networks
        for _ in range(self.hparams["n_graph_iters"]):
            x, e = checkpoint(self.message_step, x, start, end, e)

        return x

    def setup_aggregation(self):

        if "aggregation" not in self.hparams:
            self.hparams["aggregation"] = ["sum"]
            self.network_input_size = 3*(self.hparams["hidden"])
        elif isinstance(self.hparams["aggregation"], str):
            self.hparams["aggregation"] = [self.hparams["aggregation"]]
            self.network_input_size = 3*(self.hparams["hidden"])
        elif isinstance(self.hparams["aggregation"], list):
            self.network_input_size = (1 + 2*len(self.hparams["aggregation"]))*(self.hparams["hidden"])
        else:
            raise ValueError("Unknown aggregation type")

        try:
            self.aggregation = aggr.MultiAggregation(self.hparams["aggregation"], mode="cat")
        except ValueError as e:
            raise ValueError(
                "Unknown aggregation type. Did you know that the latest version of GNN4ITk accepts any list of aggregations? E.g. [sum, mean], [max, min, std], etc."
            ) from e