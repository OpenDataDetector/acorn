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

import logging
import os
from functools import partial

import torch
from torch_geometric.data import Data
from torch_geometric.utils import remove_isolated_nodes
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
import pandas as pd

from .cc_backend_utils import compute_component_labels
from ..timing import DeviceTimer
from acorn.stages.track_building.track_building_stage import (
    GraphDataset,
    TrackBuildingStage,
)


class ConnectedComponents(TrackBuildingStage):
    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the PyModuleMap - a python implementation of the Triplet Module Map.
        """
        self.hparams = hparams
        self.gpu_available = torch.cuda.is_available()
        self.on_truth_particle_edges = self.hparams.get(
            "on_truth_particle_edges", False
        )
        self.on_true_graph_edges = self.hparams.get("on_true_graph_edges", False)

        assert not all(
            [self.on_truth_particle_edges, self.on_true_graph_edges]
        ), "Cannot process both truth and true graph, choose one"
        if self.on_truth_particle_edges:
            self.log.info("Using truth particle edges as input graph for track reco")
        if self.on_true_graph_edges:
            self.log.info("Using true graph edges in the input graph for track reco")

    def _build_event(
        self,
        graph: Data,
        on_truth_particle_edges: bool = False,
        on_true_graph_edges: bool = False,
        score_cut: float = 0.5,
    ):
        """
        Build track candidates for 1 event.
        graph: input graph, must have track_edges, edge_index, scores
        on_truth_particle_edges: whether or not build tracks using truth graph (track_edges)
        on_true_graph_edges : whether or not to build tracks using true edges in the graph (y)
        score_cut: only used if both on_truth_particle_edges and on_true_graph_edges are set to False, a score cut to get edges prediction
        """
        work = self.move_graph_to_compute_device(
            graph, "edge_index", "edge_scores", "y", "track_edges"
        )
        input_edges = "track_edges" if on_truth_particle_edges else "edge_index"
        timer = DeviceTimer(work[input_edges].device).start()
        labels = self._component_labels(
            work, on_truth_particle_edges, on_true_graph_edges, score_cut
        )
        graph.time_taken = timer.stop()
        graph.hit_track_labels = labels.to(graph[input_edges].device)
        return graph

    def build_candidates(self, graph):
        """Return per-hit track labels on the scored graph's device."""
        return self._component_labels(
            graph,
            self.on_truth_particle_edges,
            self.on_true_graph_edges,
            self.hparams.get("score_cut", 0.5),
        )

    def _component_labels(
        self, graph, on_truth_particle_edges, on_true_graph_edges, score_cut
    ):
        # get edge list based on input selection
        if on_truth_particle_edges:
            edges = graph.track_edges
        elif on_true_graph_edges:
            edges = graph.edge_index[:, graph.y]
        else:
            edge_mask = graph.edge_scores > score_cut
            edges = graph.edge_index[:, edge_mask]

        # Get number of nodes
        if hasattr(graph, "hit_x"):
            num_nodes = graph.hit_x.size(0)
        else:
            num_nodes = int(graph.num_nodes or 0)

        edges, _, mask = remove_isolated_nodes(edges, num_nodes=num_nodes)
        labels = edges.new_full((num_nodes,), -1)
        if edges.numel():
            components, _ = compute_component_labels(
                edges,
                int(mask.sum()),
                edges.is_cuda,
                self.hparams.get("cc_backend", "auto"),
            )
            labels[mask] = components
        return labels

    def _build_and_save(
        self,
        graph: Data,
        output_dir: str,
        on_truth_particle_edges: bool = False,
        on_true_graph_edges: bool = False,
        score_cut: float = 0.5,
    ):
        """
        Build and save to disk
        """
        graph = self._build_event(
            graph, on_truth_particle_edges, on_true_graph_edges, score_cut
        )
        graph.config.append(self.hparams)
        if self.hparams.get("save_tracks", True):
            # Make a dataframe from pyg graph
            d = pd.DataFrame(
                {"hit_id": graph.hit_id.cpu(), "track_id": graph.hit_track_labels.cpu()}
            )
            # include distance from origin to sort hits
            d["r2"] = (graph.hit_r**2 + graph.hit_z**2).cpu().numpy()
            # Keep only hit_id associtated to a tracks (label >= 0, not -1), sort by track_id and r2
            d = d[d.track_id >= 0].sort_values(["track_id", "r2"])
            # Make a dataframe of list of hits (one row = one list of hits, ie one track)
            tracks = d.groupby("track_id")["hit_id"].apply(list)
            self.save_tracks(graph, tracks, output_dir)

        if self.hparams.get("save_graph", True):
            graph = self.save_graph(graph, output_dir)

    def build_tracks(self, dataset: GraphDataset, data_name: str):
        """
        Given a set of scored graphs, and a score cut, build tracks from graphs by:
        1. Applying the score cut to the graph
        2. Converting the graph to a sparse scipy array
        3. Running connected components on the sparse array
        4. Assigning the connected components labels back to the graph nodes as `labels` attribute
        """

        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"Saving tracks to {output_dir}")

        max_workers = self.hparams.get("max_workers", 1)
        build_func = partial(
            self._build_and_save,
            output_dir=output_dir,
            on_truth_particle_edges=self.on_truth_particle_edges,
            on_true_graph_edges=self.on_true_graph_edges,
            score_cut=self.hparams.get("score_cut", 0.5),
        )

        if max_workers != 1:
            process_map(
                build_func,
                dataset,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Reconstructing tracks for {data_name} data",
            )
        else:
            for event in tqdm(
                dataset, desc=f"Reconstructing tracks for {data_name} data"
            ):
                build_func(event)
