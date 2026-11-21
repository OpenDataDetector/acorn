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

from copy import copy
import logging
import os

import pandas as pd
import torch
from tqdm import tqdm

from ..timing import DeviceTimer
from ..track_building_stage import TrackBuildingStage
from .cc_and_walk_utils import remove_cycles
from .cc_backend_utils import compute_component_labels


def _best_edges(nodes, scores, num_nodes):
    """Select the first maximum in original edge order at each junction."""
    maxima = scores.new_full((num_nodes,), -torch.inf)
    maxima.scatter_reduce_(0, nodes, scores, reduce="amax")
    order = torch.arange(nodes.numel(), device=nodes.device)
    first = order.new_full((num_nodes,), nodes.numel())
    candidates = torch.where(scores == maxima[nodes], order, nodes.numel())
    first.scatter_reduce_(0, nodes, candidates, reduce="amin")
    return first[nodes] == order


class CCandJunctionRemoval(TrackBuildingStage):
    def __init__(self, hparams):
        super().__init__(hparams)
        self.hparams = hparams
        self.gpu_available = torch.cuda.is_available()

    def build_candidates(self, graph):
        """Return resident per-hit track labels, leaving the input edges intact."""
        work = copy(graph)
        work.edge_index = graph.edge_index.clone()
        return self._label_oriented(remove_cycles(work))

    def _label_oriented(self, event):
        num_nodes = len(event.hit_id)
        edges = event.edge_index
        if not num_nodes:
            return edges.new_empty(0)
        backend = self.hparams.get("cc_backend", "auto")
        chain = edges[:, event.edge_scores > self.hparams["score_cut"]]
        labels, count = compute_component_labels(
            chain, num_nodes, edges.is_cuda, backend
        )
        src, dst = chain
        forks = (src.bincount(minlength=num_nodes) > 1) | (
            dst.bincount(minlength=num_nodes) > 1
        )
        rejected = labels.bincount(minlength=count) < self.hparams["min_chain_length"]
        rejected[labels[forks]] = True
        residual = rejected[labels]
        labels = labels.masked_fill(residual, -1)

        keep = (
            (event.edge_scores > self.hparams["junction_cut"])
            & residual[edges[0]]
            & residual[edges[1]]
        )
        junctions = edges[:, keep]
        scores = event.edge_scores[keep]
        mutual = _best_edges(junctions[0], scores, num_nodes) & _best_edges(
            junctions[1], scores, num_nodes
        )
        paths, _ = compute_component_labels(
            junctions[:, mutual], num_nodes, edges.is_cuda, backend
        )
        return torch.where(
            residual & (paths.bincount()[paths] > 1), paths + labels.max() + 1, labels
        )

    def build_tracks(self, dataset, data_name):
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"Saving tracks to {output_dir}")
        for event in tqdm(dataset):
            work = self.move_graph_to_compute_device(
                event, "edge_index", "edge_scores", "hit_r", "hit_z"
            )
            timer = DeviceTimer(work.edge_index.device).start()
            labels = self._label_oriented(remove_cycles(work))
            event.time_taken = timer.stop()
            # The saved event has historically included outward-oriented edges.
            event.edge_index = work.edge_index.to(event.edge_index.device)
            event.labels = labels.to(event.hit_id.device)
            event.config.append(self.hparams)
            if self.hparams.get("save_tracks", True):
                frame = pd.DataFrame(
                    {"hit_id": event.hit_id.cpu(), "track_id": event.labels.cpu()}
                )
                tracks = (
                    frame[frame.track_id >= 0].groupby("track_id")["hit_id"].apply(list)
                )
                self.save_tracks(event, tracks, output_dir)
            if self.hparams.get("save_graph", True):
                self.save_graph(event, output_dir)
