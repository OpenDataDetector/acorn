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

import os

# 3rd party imports
import torch
from torch_geometric.nn import knn

from acorn.stages.graph_construction import MetricLearning


class PreMetricLearning(MetricLearning):
    def __init__(self, hparams):
        super().__init__(hparams)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        This function handles the prediction of each graph. It is called in the `infer.py` script.
        It can be overwritted in your custom stage, but it should implement three simple steps:
        1. Run an embedding model on the input graph
        2. Build graph and save as batch.edge_index
        3. Run the truth calculation and save as batch.y and batch.truth_map
        """

        knn_infer = 10 if "knn_infer" not in self.hparams else self.hparams["knn_infer"]

        embedding = self.apply_embedding(batch)
        neighbor_indices = self.get_knn(embedding, knn_infer)

        input_data = self.get_input_data(batch)

        for i in range(self.hparams["knn_infer"]):
            batch[f"neighbor_{i}"] = input_data[neighbor_indices[:, i]]

        dataset = self.predict_dataloader()[dataloader_idx].dataset
        dataset.unscale_features(batch)
        datatype = dataset.data_name

        self.save_graph(batch, datatype)

    def save_graph(self, event, datatype):
        event.config.append(self.hparams)
        os.makedirs(os.path.join(self.hparams["stage_dir"], datatype), exist_ok=True)

        # event.event_id might be of format [event_id] in which case convert to str
        event_id = (
            event.event_id[0] if isinstance(event.event_id, list) else event.event_id
        )
        torch.save(
            event.cpu(),
            os.path.join(self.hparams["stage_dir"], datatype, f"event{event_id}.pyg"),
        )

    def get_knn(self, embedding, k):

        # Calculate the k-NN graph
        assign_index = knn(embedding, embedding, k=k)
        distances = torch.norm(
            embedding[assign_index[0]] - embedding[assign_index[1]], dim=1
        )

        num_nodes = embedding.shape[0]

        # Reshape assign_index to an Mxk tensor
        reshaped_assign_index = assign_index[1].T.reshape(num_nodes, k)
        reshaped_distances = distances.reshape(num_nodes, k)

        sorted_indices = reshaped_assign_index[
            torch.arange(num_nodes).unsqueeze(1), reshaped_distances.argsort(dim=1)
        ]

        return sorted_indices

    def remove_duplicate_edges(self, event):
        """
        Remove duplicate edges, since we only need an undirected graph. Randomly flip the remaining edges to remove
        any training biases downstream
        TODO: Make this more readable
        """

        event.edge_index[
            :, event.edge_index[0] > event.edge_index[1]
        ] = event.edge_index[:, event.edge_index[0] > event.edge_index[1]].flip(0)
        event.edge_index, edge_inverse = event.edge_index.unique(
            return_inverse=True, dim=-1
        )
        event.y = torch.zeros_like(event.edge_index[0], dtype=event.y.dtype).scatter(
            0, edge_inverse, event.y
        )
        event.truth_map[event.truth_map >= 0] = edge_inverse[
            event.truth_map[event.truth_map >= 0]
        ]
        event.truth_map = event.truth_map[: event.track_edges.shape[1]]

        random_flip = torch.randint(2, (event.edge_index.shape[1],), dtype=torch.bool)
        event.edge_index[:, random_flip] = event.edge_index[:, random_flip].flip(0)
