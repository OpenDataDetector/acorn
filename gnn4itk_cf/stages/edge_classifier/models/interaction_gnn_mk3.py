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


class InteractionGNN4(EdgeClassifierStage):
    def __init__(self, hparams):
        super().__init__(hparams)
        """
        A more configurable GNN. It should have:
        - A configurable number of node network layers, and number of hidden channels
        - A separately configurable number of edge network layers, and hidden channels
        - Same for node encoder, edge encoder, and edge decoder (aka output)
        """

        self.setup_aggregation()

        hparams["node_net_recurrent"] = self.hparams.get("node_net_recurrent", True)
        hparams["edge_net_recurrent"] = self.hparams.get("edge_net_recurrent", True)
        hparams["batchnorm"] = self.hparams.get("batchnorm", False)
        hparams["output_activation"] = self.hparams.get("output_activation", None)

        # Setup input network
        if self.hparams.get("neighborhood_features", True):
            if self.hparams.get("undirected", False):
                self.input_node_encoder_shape = 4 * len(hparams["node_features"])
            else:
                self.input_node_encoder_shape = 7 * len(hparams["node_features"])
        else:
            self.input_node_encoder_shape = len(hparams["node_features"])

        self.node_encoder = make_mlp(
            self.input_node_encoder_shape,
            [hparams["node_encoder_width"]] * (hparams["node_encoder_depth"] - 1)
            + [hparams["node_net_width"]],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )

        self.input_node_network_shape = (
            2 * self.network_input_size
            if self.hparams.get("concat", False)
            else self.network_input_size
        )

        if not hparams["node_net_recurrent"]:
            self.node_networks = nn.ModuleList(
                [
                    make_mlp(
                        self.input_node_network_shape,
                        [hparams["node_net_width"]] * hparams["node_net_depth"],
                        output_activation=hparams["output_activation"],
                        hidden_activation=hparams["hidden_activation"],
                        layer_norm=hparams["layernorm"],
                        batch_norm=hparams["batchnorm"],
                    )
                    for _ in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.node_network = make_mlp(
                self.input_node_network_shape,
                [hparams["node_net_width"]] * hparams["node_net_depth"],
                output_activation=hparams["output_activation"],
                hidden_activation=hparams["hidden_activation"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
            )

        self.input_edge_encoder_shape = 3 * hparams["node_net_width"] + len(
            hparams["edge_features"]
        )
        self.edge_encoder = make_mlp(
            self.input_edge_encoder_shape,
            [hparams["edge_encoder_width"]] * (hparams["edge_encoder_depth"] - 1)
            + [hparams["edge_net_width"]],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
        )

        self.input_edge_network_shape = (
            5 * hparams["node_net_width"]
            if self.hparams.get("concat", False)
            else (3 * hparams["node_net_width"] + hparams["edge_net_width"])
        )  # TODO: Need to handle concat version
        if not hparams["edge_net_recurrent"]:
            self.edge_networks = nn.ModuleList(
                [
                    make_mlp(
                        self.input_edge_network_shape,
                        [hparams["edge_net_width"]] * hparams["edge_net_depth"],
                        layer_norm=hparams["layernorm"],
                        batch_norm=hparams["batchnorm"],
                        output_activation=hparams["output_activation"],
                        hidden_activation=hparams["hidden_activation"],
                    )
                    for _ in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.edge_network = make_mlp(
                self.input_edge_network_shape,
                [hparams["edge_net_width"]] * hparams["edge_net_depth"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=hparams["output_activation"],
                hidden_activation=hparams["hidden_activation"],
            )

        output_shape = (
            2 * hparams["node_net_width"]
            if self.hparams.get("message_passing_cut", 0)
            else hparams["edge_net_width"]
        )
        self.output_edge_classifier = make_mlp(
            output_shape,
            [hparams["edge_decoder_width"]] * hparams["edge_decoder_depth"] + [1],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=None,
            hidden_activation=hparams["hidden_activation"],
        )

        self.save_hyperparameters(hparams)

    def forward(self, batch, **kwargs):
        # Get edge features
        edge_attr = self.edge_feature_generator(batch)

        # Define the directionality of the graph
        if self.hparams.get("undirected", False):
            if self.hparams.get("message_passing_cut", 0):
                start, end = batch.edge_index[
                    :, batch.scores > self.hparams["message_passing_cut"]
                ]
                edge_attr = edge_attr[
                    batch.scores > self.hparams["message_passing_cut"]
                ]
            else:
                start, end = batch.edge_index

            edge_attr = torch.cat([edge_attr, edge_attr], dim=0)
            start, end = torch.cat([start, end], dim=0), torch.cat([end, start], dim=0)
        else:
            if self.hparams.get("message_passing_cut", 0):
                start, end = batch.edge_index[
                    :, batch.scores > self.hparams["message_passing_cut"]
                ]
                edge_attr = edge_attr[
                    batch.scores > self.hparams["message_passing_cut"]
                ]
            else:
                start, end = batch.edge_index

        # Get node features
        x = self.node_feature_generator(batch, start, end)

        # Encode graph features into the hidden space
        # x.requires_grad = True
        x = checkpoint(self.node_encoder, x, use_reentrant=False)
        edge_inputs = torch.cat(
            [x[start], x[end], x[start] - x[end], edge_attr], dim=-1
        )
        e = checkpoint(self.edge_encoder, edge_inputs, use_reentrant=False)
        input_x, input_e = x, e

        # Loop over iterations of edge and node networks
        for i in range(self.hparams["n_graph_iters"]):
            if self.hparams.get("concat", False):
                x = torch.cat([x, input_x], dim=-1)
                e = torch.cat([e, input_e], dim=-1)

            x, e = checkpoint(
                self.message_step, x, start, end, e, i, use_reentrant=False
            )

        return self.output_step(e, x, start, end, batch)

    def message_step(self, x, start, end, e, i):
        # Compute new node features
        edge_messages = torch.cat(
            [
                self.aggregation(e, end, dim_size=x.shape[0]),
                self.aggregation(e, start, dim_size=x.shape[0]),
            ],
            dim=-1,
        )

        node_inputs = torch.cat([x, edge_messages], dim=-1)

        if not self.hparams["node_net_recurrent"]:
            x_out = self.node_networks[i](node_inputs)
        else:
            x_out = self.node_network(node_inputs)

        # Compute new edge features
        edge_inputs = torch.cat(
            [x_out[start], x_out[end], x_out[start] - x_out[end], e], dim=-1
        )
        if not self.hparams["edge_net_recurrent"]:
            e_out = self.edge_networks[i](edge_inputs)
        else:
            e_out = self.edge_network(edge_inputs)

        return x_out, e_out

    def final_aggregation(self, e, x, start, end):
        edge_messages = torch.cat(
            [
                self.aggregation(e, end, dim_size=x.shape[0]),
                self.aggregation(e, start, dim_size=x.shape[0]),
            ],
            dim=-1,
        )

        # 2. Concatenate the node features with the aggregated edge features
        node_inputs = torch.cat([x, edge_messages], dim=-1)

        # 3. Pass through the node network
        if not self.hparams["node_net_recurrent"]:
            x = self.node_networks[-1](node_inputs)
        else:
            x = self.node_network(node_inputs)

        return x

    def output_step(self, e, x, start, end, batch):
        if self.hparams.get("message_passing_cut", 0):
            x = checkpoint(
                self.final_aggregation, e, x, start, end, use_reentrant=False
            )
            output = self.output_edge_classifier(
                torch.cat([x[batch.edge_index[0]], x[batch.edge_index[1]]], dim=-1)
            ).squeeze(-1)

        else:
            output = self.output_edge_classifier(e).squeeze(-1)

            if self.hparams.get("undirected", False):
                output = torch.mean(output.view(2, -1), dim=0)

        return output

    def node_feature_generator(self, batch, start, end):
        # Start with those node features in the config file
        x = torch.stack(
            [batch[feature] for feature in self.hparams["node_features"]], dim=-1
        ).float()

        # Add neighborhood features
        if self.hparams.get("neighborhood_features", True):
            x = torch.cat(
                [
                    self.neighborhood_feature_generator(x, batch, start, end),
                    x,
                ],
                dim=-1,
            )

        return x

    def edge_feature_generator(self, batch):
        if len(self.hparams.get("edge_features", [])) > 0:
            edge_attr = torch.stack(
                [batch[feature] for feature in self.hparams["edge_features"]], dim=-1
            ).float()
        else:
            # edge_attr is empty tensor
            edge_attr = torch.empty(
                (batch.edge_index.shape[1], 0), device=batch.edge_index.device
            )

        return edge_attr

    def neighborhood_feature_generator(self, x, batch, start, end):
        """Gets the mean, max and std of the node features for each node's neighborhood
        """

        # Use the aggr module to get the neighborhood features
        neighborhood_features = aggr.MultiAggregation(
            ["mean", "max", "std"], mode="cat"
        )(x[start], end, dim_size=x.shape[0])

        if self.hparams.get("undirected", False):
            return neighborhood_features

        neighborhood_features = torch.cat(
            [
                neighborhood_features,
                aggr.MultiAggregation(["mean", "max", "std"], mode="cat")(
                    x[end], start, dim_size=x.shape[0]
                ),
            ],
            dim=-1,
        )

        return neighborhood_features

    def setup_aggregation(self):
        if isinstance(self.hparams.get("aggregation", "sum"), str):
            self.hparams["aggregation"] = [self.hparams.get("aggregation", "sum")]

        self.network_input_size = (2 * len(self.hparams["aggregation"])) * self.hparams[
            "edge_net_width"
        ] + self.hparams["node_net_width"]

        try:
            self.aggregation = aggr.MultiAggregation(
                self.hparams["aggregation"], mode="cat"
            )
        except ValueError:
            raise ValueError(
                "Unknown aggregation type. Did you know that the latest version of"
                " GNN4ITk accepts any list of aggregations? E.g. [sum, mean], [max,"
                " min, std], etc."
            )

    def training_step(self, batch, batch_idx):
        output = self(batch)

        if self.hparams.get("batch_size", False):
            batch, output = self.sample_batch(batch, output)

        loss = self.loss_function(output, batch)

        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
        )

        return loss

    def sample_batch(self, batch, output):
        """
        Masks a set of true edges, hard negatives and easy negatives.
        The total number is equal to the batch size.
        """
        if batch is None or output is None:
            raise ValueError("batch and output cannot be None.")

        number_to_sample = self.hparams["batch_size"] // 3
        sample_signal_true = torch.where(batch.y.bool() & (batch.weights > 0))[0]
        sample_signal_true = sample_signal_true[
            torch.randperm(sample_signal_true.shape[0])[:number_to_sample]
        ]
        sample_hard_negatives, sample_easy_negatives = self.get_negatives(
            batch, torch.sigmoid(output), number_to_sample
        )

        sample_combined = torch.cat(
            [sample_signal_true, sample_hard_negatives, sample_easy_negatives]
        )
        sample_combined = sample_combined[torch.randperm(sample_combined.shape[0])]

        # Update batch in-place
        batch.edge_index = batch.edge_index[:, sample_combined]
        batch.y = batch.y[sample_combined]
        batch.weights = batch.weights[sample_combined]

        return batch, output[sample_combined]

    def get_negatives(self, batch, scores, number_to_sample):
        """
        Samples a number of 'hard' and 'easy' negatives, where hard negatives are those with a score above the edge_cut, and easy negatives are those with a score below the edge_cut.
        The number of hard and easy negatives is equal to the number of true signal edges times the ratio.
        """
        negative_mask = ((batch.y == 0) & (batch.weights != 0)) | (batch.weights < 0)
        sample_negatives = torch.where(negative_mask)[0]

        def sample_by_condition(condition_mask, number):
            available_samples = sample_negatives[condition_mask]
            missing_samples = max(0, number - available_samples.shape[0])
            return torch.cat(
                [
                    available_samples[
                        torch.randperm(available_samples.shape[0])[:number]
                    ],
                    sample_negatives[
                        torch.randperm(sample_negatives.shape[0])[:missing_samples]
                    ],
                ],
                dim=0,
            )

        sample_hard_negatives = sample_by_condition(
            scores[negative_mask] > self.hparams["edge_cut"], number_to_sample
        )
        sample_easy_negatives = sample_by_condition(
            scores[negative_mask] <= self.hparams["edge_cut"], number_to_sample
        )

        return sample_hard_negatives, sample_easy_negatives
