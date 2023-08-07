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
