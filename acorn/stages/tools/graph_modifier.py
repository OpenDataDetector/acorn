# Copyright (C) 2024 CERN for the benefit of the ATLAS collaboration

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

import yaml
import os
from functools import partial

from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

import numpy as np

import matplotlib.pyplot as plt

import torch

from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset
from acorn.stages.graph_construction.models.utils import graph_intersection


# Must be global function
def loop_body(cls, output_dir, graph):
    if graph is None:
        return
    if os.path.exists(os.path.join(output_dir, f"event{graph.event_id}.pyg")):
        print(f"Graph {graph.event_id} already exists, skipping...")
        return

    graph = cls.modify_graph(graph)
    torch.save(graph, os.path.join(output_dir, f"event{graph.event_id}.pyg"))


class GraphModifier:
    """
    A class for performing certain modifications on provided graph data
    """

    def __init__(self, hparams):
        self.files = None
        if isinstance(hparams, dict):
            self.hparams = hparams
        elif isinstance(hparams, str):
            self.hparams = yaml.load(open(hparams, "r"), Loader=yaml.FullLoader)
        else:
            raise NotImplementedError

        self.trainset, self.valset, self.testset = None, None, None

        self.track_features = [
            "track_particle_eta", "track_redundant_split_edges", "track_particle_radius",
            "track_particle_nhits", "track_particle_primary", "track_particle_pt",
            "track_to_edge_map", "track_particle_pdgId", "track_particle_id", 
        ]

        self.detector_subset = False
        if "detector_subset" in self.hparams:
            self.detector_subset = True
            hparams = self.hparams["detector_subset"]
        
            self.selected_regions = hparams["selected_regions"] if "selected_regions" in hparams else None
            if self.selected_regions is not None:
                assert all([ r > 0 and r < 7 for r in self.selected_regions ])

            self.r_box = hparams["r_box"] if "r_box" in hparams else None
            self.z_box = hparams["z_box"] if "z_box" in hparams else None

            self.r_radius = hparams["r_radius"] if "r_radius" in hparams else None
            self.z_radius = hparams["z_radius"] if "z_radius" in hparams else None
        
        # cut_failed_tracks: float between 0 and 1. 
        # Remove a particle if more than cut_failed_tracks of the edges are classified as failed/fake after the edge cut.
        self.cut_failed_tracks = self.hparams["cut_failed_tracks"] if "cut_failed_tracks" in self.hparams else None

        # add_all_truth_edges: True or False.
        # Add track_edges to the edge_index such that the edge efficiency is 1
        self.add_all_truth_edges = self.hparams["add_all_truth_edges"] if "add_all_truth_edges" in self.hparams else False
        assert self.add_all_truth_edges == False or self.add_all_truth_edges == True

        self.debug_plot = self.hparams["debug_plot"] if "debug_plot" in self.hparams else False

        self.max_workers = self.hparams["max_workers"] if "max_workers" in self.hparams else 1

    def setup(self):
        """
        The setup logic of the stage.
        1. Setup the data for training, validation and testing.
        2. Run tests to ensure data is of the right format and loaded correctly.
        3. Construct the truth and weighting labels for the model training
        """

        for data_name, data_num in zip(
            ["trainset", "valset", "testset"], self.hparams["data_split"]
        ):
            dataset = GraphDataset(
                self.hparams["input_dir"],
                data_name,
                data_num,
                hparams=self.hparams,
            )
            setattr(self, data_name, dataset)

        print(
            f"Loaded {len(self.trainset)} training events,"
            f" {len(self.valset)} validation events and {len(self.testset)} testing"
            " events"
        )

    @classmethod
    def infer(cls, config):
        modifier = cls(config)
        modifier.setup()

        for data_name in ["trainset", "valset", "testset"]:
            if hasattr(modifier, data_name):
                print(getattr(modifier, data_name))
                modifier.modify_graphs(
                    dataset=getattr(modifier, data_name), data_name=data_name
                )

    @classmethod
    def evaluate(cls, config, *args):
        """
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """

        # Load data from testset directory
        modifier = cls(config)

        # here we deliberatly load from input dir
        modifier.setup()

        fig, ax = plt.subplots()

        def get_used_hits(graph):
            return np.union1d(
                np.unique(graph.edge_index.numpy().flatten()),
                np.unique(graph.track_edges.numpy().flatten())
            )

        for graph in modifier.testset:
            used_hits = get_used_hits(graph)
            ax.scatter(graph.hit_z[used_hits], graph.hit_r[used_hits], s=1, label="before modification", color="grey", zorder=1)
            graph = modifier.modify_graph(graph)

            used_hits = get_used_hits(graph)
            ax.scatter(graph.hit_z[used_hits], graph.hit_r[used_hits], s=1, label="after modification", color="green", zorder=2)

            # Only do one event
            break

        ax.set_title("Modification visualization")
        ax.legend(loc='upper right')
        ax.set_xlabel('z')
        ax.set_ylabel('r')
        fig.savefig(os.path.join(modifier.hparams["stage_dir"], "graph_modifier.png"))

    def modify_graphs(self, dataset, data_name):
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        print(f"Modify graphs for {data_name}")

        if len(dataset) == 0:
            print(f"WARNING {data_name} is empty")

        if self.max_workers < 2:
            print("sequential")
            for graph in tqdm(dataset):
                loop_body(self, output_dir, graph)
        else:
            print("parallel")
            process_map(partial(loop_body, self, output_dir), dataset, max_workers=self.max_workers)

    def get_hit_mask(self, graph):
        # Take regions
        reg = torch.ones_like(graph.hit_r, dtype=torch.bool)
        if self.selected_regions is not None:
            reg = torch.isin(graph.region, self.selected_regions)

        # Take box out of spacepoints
        box = torch.ones_like(graph.hit_r, dtype=torch.bool)
        if self.r_box is not None:
            box = box & (graph.hit_r <= self.r_box)
        if self.z_box is not None:
            box = box & (torch.abs(graph.hit_z) <= self.z_box)

        # Take ellipsis out of spacepoints
        ell = torch.zeros_like(graph.hit_r)

        if self.r_radius is not None:
            ell += graph.hit_r**2 / self.r_radius**2

        if self.z_radius is not None:
            ell += graph.hit_z**2 / self.z_radius**2

        # Combine selectors
        mask = reg & box & (ell < 1)
        return mask

    def remove_edges_and_edge_features(self, graph, hit_idxs_to_keep, edge_key, edge_feature_keys):
        edges_to_keep = (
            torch.isin(graph[edge_key][0], hit_idxs_to_keep) &
            torch.isin(graph[edge_key][1], hit_idxs_to_keep)
        )

        graph[edge_key] = graph[edge_key][:, edges_to_keep]

        for key in edge_feature_keys:
            graph[key] = graph[key][edges_to_keep]

        return edges_to_keep

    def remove_tracks(self, graph, track_features):
        ids = torch.unique(graph.track_particle_id)
        cut_ids = torch.tensor([id for id in ids if torch.sum(graph.track_to_edge_map[graph.track_particle_id == id] == -1) > self.cut_failed_tracks*torch.sum(graph.track_particle_id == id)])

        graph.track_edges = graph.track_edges[:, ~torch.isin(graph.track_particle_id,cut_ids)]

        for key in track_features:
            graph[key] = graph[key][~torch.isin(graph.track_particle_id,cut_ids)]

        return cut_ids

    def modify_graph(self, graph):
        if self.detector_subset:
            hit_mask = self.get_hit_mask(graph)

            if self.debug_plot:
                import matplotlib.pyplot as plt
                plt.scatter(graph.hit_z[hit_mask], graph.hit_r[hit_mask])
                plt.show()

            # Do not remove spacepoints, so no remapping is necessary
            hit_idxs_to_keep = torch.arange(len(graph.hit_x))[hit_mask]

            self.remove_edges_and_edge_features(graph, hit_idxs_to_keep, "track_edges", self.track_features)
            self.remove_edges_and_edge_features(graph, hit_idxs_to_keep, "edge_index", ["edge_weights"])

        if self.add_all_truth_edges:
            edge_index = torch.cat((graph.track_edges, graph.edge_index), dim=1)
            assert edge_index.shape[0] == 2
            assert edge_index.shape[1] >= graph.track_edges.shape[1] and edge_index.shape[1] >= graph.edge_index.shape[1]

            graph.edge_index = torch.unique(edge_index, dim=1)
            assert graph.edge_index.shape[1] >= graph.track_edges.shape[1] 

        # Re-Do truth building, to ensure that everything is well behaved
        graph.edge_y, graph.track_to_edge_map = graph_intersection(
            graph.edge_index,
            graph.track_edges,
            return_y_pred=True,
            return_truth_to_pred=True,
        )

        # Remove tracks that failed in earlier stages
        if self.cut_failed_tracks:
            self.remove_tracks(graph, self.track_features)

            graph.edge_y, graph.track_to_edge_map = graph_intersection(
                graph.edge_index,
                graph.track_edges,
                return_y_pred=True,
                return_truth_to_pred=True,
            )

        # Update nhits, since we removed some hits from the graph
        ids, counts = torch.unique(graph.track_particle_id, return_counts=True)

        id_to_count = dict(zip(ids.tolist(), counts.tolist()))
        graph.track_particle_nhits = torch.tensor([id_to_count[id.item()] + 1 for id in graph.track_particle_id])   

        return graph
