import torch
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from torch_geometric.nn import aggr
from torch_geometric.nn.pool import global_mean_pool
from torch_geometric.utils import to_scipy_sparse_matrix
import scipy.sparse as sps

from ..hybrid_regressor_stage import HybridRegressorStage
from .utils import make_mlp
from ..utils import build_edges


class HybridGNN(HybridRegressorStage):
    def __init__(self, hparams):
        super().__init__(hparams)

        # Construct architecture
        # -------------------------

        self.gnn_network = InteractionGNN(hparams)

        self.pt_output_network = make_mlp(
            hparams["hidden"],
            [hparams["final_hidden"]] * hparams["nb_layer"] + [1],
            hidden_activation=hparams["activation"],
            output_activation=None,
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )

        self.embedding_network = make_mlp(
            hparams["hidden"],
            [hparams["final_hidden"]] * hparams["nb_layer"] + [self.hparams["emb_dim"]],
            hidden_activation=hparams["activation"],
            output_activation=None,
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )

        self.save_hyperparameters(hparams)

    def get_node_labels(self, edge_index):

        # Convert to sparse scipy array
        sparse_edges = to_scipy_sparse_matrix(edge_index)

        # Run connected components
        _, candidate_labels = sps.csgraph.connected_components(sparse_edges, directed=False, return_labels=True)  

        return torch.from_numpy(candidate_labels).long().to(self.device)

    def embedding_step(self, x):
        emb = self.embedding_network(x)

        return F.normalize(emb, p=2, dim=-1)

    def forward(self, batch):

        # Run through GNN
        x = self.gnn_network(batch)

        embedding = self.embedding_step(x)

        # Get cluster_edges
        self.get_cluster_edges(embedding, batch)

        # Get node labels using connected components
        node_labels = self.get_node_labels(batch.cluster_edges)

        # Aggregate node features using node labels
        x = global_mean_pool(x, node_labels)

        # Apply output network
        return embedding, self.pt_output_network(x), node_labels
    
    def get_cluster_edges(self, embedding, batch):
        """
        To pool and regress the pT on a track-like cluster, need to build_edges.
        This could be from true edges or constructed from the embedding space
        """

        if self.hparams["cluster_edges"] == "perfect":
            batch.cluster_edges = batch.track_edges
        elif self.hparams["cluster_edges"] == "embedding":
            batch.cluster_edges = build_edges(
            query=embedding,
            database=embedding,
            r_max=self.hparams["r_train"],
            k_max=self.hparams["max_knn"],
            backend="FRNN",
            return_indices=False
        )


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
            len(hparams["node_features"]),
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
        self.edge_networks = torch.nn.ModuleList([
            make_mlp(
                3 * hparams["hidden"],
                [hparams["hidden"]] * hparams["nb_layer"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=hparams["activation"],
                hidden_activation=hparams["activation"],
            ) for _ in range(hparams["n_graph_iters"])
        ])

        # The node network computes new node features
        self.node_networks = torch.nn.ModuleList([
            make_mlp(
                self.network_input_size,
                [hparams["hidden"]] * hparams["nb_layer"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=None,
                hidden_activation=hparams["activation"],
            ) for _ in range(hparams["n_graph_iters"])
        ])

    def message_step(self, x, start, end, e, i):

        # Compute new node features
        edge_messages = torch.cat([
            self.aggregation(e, end, dim_size=x.shape[0]),
            self.aggregation(e, start, dim_size=x.shape[0]),
        ], dim=-1)

        node_inputs = torch.cat([x, edge_messages], dim=-1)
        x_out = self.node_networks[i](node_inputs)

        # Compute new edge features
        edge_inputs = torch.cat([x_out[start], x_out[end], e], dim=-1)
        e_out = self.edge_networks[i](edge_inputs)

        return x_out, e_out

    def forward(self, batch):

        x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        assert hasattr(batch, "message_edges"), "Batch must have message_edges attribute"
        start, end = batch.message_edges
        if "undirected" in self.hparams and self.hparams["undirected"]:
            start, end = torch.cat([start, end]), torch.cat([end, start])

        # Encode the graph features into the hidden space
        x.requires_grad = True
        x = checkpoint(self.node_encoder, x)
        if self.hparams["n_graph_iters"] >= 1:
            e = checkpoint(self.edge_encoder, torch.cat([x[start], x[end]], dim=1))

        # Loop over iterations of edge and node networks
        for i in range(self.hparams["n_graph_iters"]):
            x, e = checkpoint(self.message_step, x, start, end, e, i)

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
