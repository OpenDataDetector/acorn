# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import aggr

from gnn4itk_cf.utils import make_mlp
from ..edge_classifier_stage import EdgeClassifierStage

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# This is a hack to make the module work with checkpointing
# Taken from https://discuss.pytorch.org/t/checkpoint-with-no-grad-requiring-inputs-problem/19117/10

class ModuleWrapperIgnores2ndArg(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x, dummy_arg=None):
        assert dummy_arg is not None
        x = self.module(x)
        return x

class DirectionalGNN(EdgeClassifierStage):

    """
    An interaction network class
    """

    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        # Define the dataset to be used, if not using the default

        self.setup_aggregation()

        hparams["node_net_recurrent"] = (
            False if "node_net_recurrent" not in hparams else hparams["node_net_recurrent"]
        )
        hparams["edge_net_recurrent"] = (
            False if "edge_net_recurrent" not in hparams else hparams["edge_net_recurrent"]
        )
        hparams["batchnorm"] = (
            False if "batchnorm" not in hparams else hparams["batchnorm"]
        )
        hparams["output_activation"] = (
            None if "output_activation" not in hparams else hparams["output_activation"]
        )

        # Setup input network
        self.node_encoder = make_mlp(
            len(hparams["node_features"]),
            [hparams["hidden"]] * hparams["nb_node_layer"],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )
        self.dummy_tensor = torch.ones(1, dtype=torch.float32, requires_grad=True)
        self.node_encoder_wrapper = ModuleWrapperIgnores2ndArg(self.node_encoder)

        # The edge network computes new edge features from connected nodes
        self.edge_encoder = make_mlp(
            2 * (hparams["hidden"]),
            [hparams["hidden"]] * hparams["nb_edge_layer"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
        )

        # The edge network computes new edge features from connected nodes
        if hparams["edge_net_recurrent"]:
            self.edge_networks = nn.ModuleList(
                [
                    make_mlp(
                        4 * hparams["hidden"],
                        [hparams["hidden"]] * hparams["nb_edge_layer"],
                        layer_norm=hparams["layernorm"],
                        batch_norm=hparams["batchnorm"],
                        output_activation=hparams["output_activation"],
                        hidden_activation=hparams["hidden_activation"],
                    ) for _ in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.edge_network = make_mlp(
                4 * hparams["hidden"],
                [hparams["hidden"]] * hparams["nb_edge_layer"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=hparams["output_activation"],
                hidden_activation=hparams["hidden_activation"],
            )


        # The node network computes new node features
        if hparams["node_net_recurrent"]:
            self.node_networks = nn.ModuleList([
                make_mlp(
                    self.network_input_size,
                    [hparams["hidden"]] * hparams["nb_node_layer"],
                    layer_norm=hparams["layernorm"],
                    batch_norm=hparams["batchnorm"],
                    output_activation=hparams["output_activation"],
                    hidden_activation=hparams["hidden_activation"],
                )
                for _ in range(hparams["n_graph_iters"])]
            )
        else:
            self.node_network = make_mlp(
                self.network_input_size,
                [hparams["hidden"]] * hparams["nb_node_layer"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=hparams["output_activation"],
                hidden_activation=hparams["hidden_activation"],
            )

        # Final edge output classification network
        self.output_edge_classifier = make_mlp(
            hparams["hidden"],
            [hparams["hidden"]] + [1],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=None,
            hidden_activation=hparams["hidden_activation"],
        )

        self.save_hyperparameters(hparams)

    def message_step(self, x, start, end, e, i):

        # Compute new node features
        num_nodes = x.shape[0]
        sender_messages = self.aggregation(e, end, dim_size=num_nodes)
        receiver_messages = self.aggregation(e, start, dim_size=num_nodes)
        edge_messages = torch.max(sender_messages, receiver_messages)


        node_inputs = torch.cat([x, edge_messages], dim=-1)

        if self.hparams["node_net_recurrent"]:
            x_out = self.node_networks[i](node_inputs)
        else:
            x_out = self.node_network(node_inputs)

        # Compute new edge features
        edge_inputs = torch.cat([x_out[start], x_out[end], e], dim=-1)
        if self.hparams["edge_net_recurrent"]:
            e_out = self.edge_networks[i](edge_inputs)
        else:
            e_out = self.edge_network(edge_inputs)

        return x_out, e_out

    def output_step(self, e):
        return self.output_edge_classifier(e).squeeze(-1)

    def forward(self, batch, **kwargs):

        x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        start, end = batch.edge_index

        # the following is needed for checkpointing
        # but it creates an overhead.
        # ```x.requires_grad = True```
        # then I create a dummy layer that contains an operator that requires grad
        # but is not used in the computation.
        # x = checkpoint(self.node_encoder_wrapper, x, self.dummy_tensor)

        x = self.node_encoder(x)
        e = self.edge_encoder(torch.cat([x[start], x[end]], dim=1))
        # e = checkpoint(self.edge_encoder, torch.cat([x[start], x[end]], dim=1))
        x0 = x
        e0 = e

        # Loop over iterations of edge and node networks
        for i in range(self.hparams["n_graph_iters"]):
            x = torch.concat([x0, x], dim=-1)
            e = torch.concat([e0, e], dim=-1)
            # x, e = self.message_step(x, start, end, e, i)
            x, e = checkpoint(self.message_step, x, start, end, e, i)

        return self.output_step(e)

    def setup_aggregation(self):
        self.network_input_size = 4 * (self.hparams["hidden"])
        self.aggregation = aggr.MaxAggregation()


class EdgeNetwork(nn.Module):
    """
    A module which computes weights for edges of the graph.
    For each edge, it selects the associated nodes' features
    and applies some fully-connected network layers with a final
    sigmoid activation.
    """
    def __init__(self, input_dim, hidden_dim, nb_layers,
                 hidden_activation='ReLU',
                 output_activation='ReLU',
                 layer_norm=True,
                 batch_norm=False, **kwargs):
        super(EdgeNetwork, self).__init__()
        self.network = make_mlp(input_dim,
                                [hidden_dim]*nb_layers,
                                hidden_activation=hidden_activation,
                                output_activation=output_activation,
                                layer_norm=layer_norm,
                                batch_norm=batch_norm,
                                )

    def forward(self, node_features, edge_features, edge_index):
        # Select the features of the associated nodes
        sender_features = node_features[edge_index[0]]
        receiver_features = node_features[edge_index[1]]
        edge_inputs = torch.cat([
            edge_features, sender_features, receiver_features], dim=1)
        return self.network(edge_inputs).squeeze(-1)

class NodeNetwork(nn.Module):
    """
    A module which computes new node features on the graph.
    For each node, it aggregates the neighbor node features
    (separately on the input and output side), and combines
    them with the node's previous features in a fully-connected
    network to compute the new features.
    """
    def __init__(self, input_dim, hidden_dim, nb_layers,
                 hidden_activation='ReLU',
                 output_activation='ReLU',
                 layer_norm=True,
                 batch_norm=False,
                 ):
        super(NodeNetwork, self).__init__()
        self.network = make_mlp(input_dim, [hidden_dim] * nb_layers,
                                hidden_activation=hidden_activation,
                                output_activation=output_activation,
                                layer_norm=layer_norm,
                                batch_norm=batch_norm,
                                )
        self.aggr_fn = aggr.MaxAggregation()

    def forward(self, node_features, edge_features, edge_index):
        # Aggregate edge features for each node
        aggr_senders = self.aggr_fn(edge_features, edge_index[0],
                                    dim_size=node_features.shape[0])
        aggr_receivers = self.aggr_fn(edge_features, edge_index[1],
                                      dim_size=node_features.shape[0])
        node_inputs = torch.cat([aggr_senders, aggr_receivers, node_features], dim=1)
        return self.network(node_inputs)


class RecurrentIGNN(EdgeClassifierStage):

    """
    An interaction network class
    """

    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        hparams["output_activation"] = "ReLU"
        layer_norm = True
        batch_norm = False
        num_graph_iters: int = hparams["n_graph_iters"]
        hidden_dim = hparams["hidden"]
        nb_edge_layer = hparams["nb_edge_layer"]
        nb_node_layer = hparams["nb_node_layer"]

        # Setup input network
        self.node_encoder = make_mlp(
            len(hparams["node_features"]),
            [hidden_dim] * hparams["nb_node_layer"],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
            layer_norm=layer_norm,
            batch_norm=batch_norm,
        )

        # The edge network computes new edge features from connected nodes
        self.edge_encoder = make_mlp(
            2 * (hidden_dim),
            [hidden_dim] * nb_edge_layer,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
        )

        # The edge network computes new edge features from connected nodes
        self.edge_networks = nn.ModuleList([
            EdgeNetwork(hidden_dim * 6, hidden_dim, nb_edge_layer)
            for _ in range(num_graph_iters)
        ])


        # The node network computes new node features
        self.node_networks = nn.ModuleList([
            NodeNetwork(hidden_dim * 6, hidden_dim, nb_node_layer)
            for _ in range(num_graph_iters)
        ])

        # Final edge output classification network
        self.output_edge_classifier = make_mlp(
            hidden_dim,
            [hidden_dim, hidden_dim // 2] + [1],
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            output_activation=None,
            hidden_activation=hparams["hidden_activation"],
        )

        self.save_hyperparameters(hparams)

    def output_step(self, e):
        return self.output_edge_classifier(e).squeeze(-1)

    def forward(self, batch):

        x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        edge_index = batch.edge_index

        x = self.node_encoder(x)
        e = self.edge_encoder(torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=1))

        x0 = x
        e0 = e

        edge_scores = []
        # Loop over iterations of edge and node networks
        for node_net, edge_net in zip(self.node_networks, self.edge_networks):
            x_core = torch.concat([x0, x], dim=-1)
            e_core = torch.concat([e0, e], dim=-1)

            x = checkpoint(node_net, x_core, e_core, edge_index)
            e = checkpoint(edge_net, x_core, e_core, edge_index)
            edge_scores.append(self.output_step(e))

        # return self.output_step(e)
        return edge_scores
