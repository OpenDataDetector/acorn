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


        self.track_features = ["eta_particle", "redundant_split_edges", "radius", "nhits", "primary", "particle_id", "pt", "pdgId"]


        self.selected_regions = hparams["selected_regions"] if "selected_regions" in hparams else None
        if self.selected_regions is not None:
            assert all([ r > 0 and r < 7 for r in self.selected_regions ])


        self.r_box = hparams["r_box"] if "r_box" in hparams else None
        self.z_box = hparams["z_box"] if "z_box" in hparams else None

        self.r_radius = hparams["r_radius"] if "r_radius" in hparams else None
        self.z_radius = hparams["z_radius"] if "z_radius" in hparams else None

        self.debug_plot = hparams["debug_plot"] if "debug_plot" in hparams else False

        self.max_workers = hparams["max_workers"] if "max_workers" in hparams else 1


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
            ax.scatter(graph.z[used_hits], graph.r[used_hits], s=1, label="before modification", color="grey", zorder=1)
            graph = modifier.modify_graph(graph)

            used_hits = get_used_hits(graph)
            ax.scatter(graph.z[used_hits], graph.r[used_hits], s=1, label="after modification", color="green", zorder=2)

            # Only do one event
            break

        ax.set_title(f"Modification visualization")
        ax.legend(loc='upper right')
        ax.set_xlabel('r')
        ax.set_ylabel('z')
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
        reg = torch.ones_like(graph.r, dtype=torch.bool)
        if self.selected_regions is not None:
            reg = torch.isin(graph.region, self.selected_regions)

        # Take box out of spacepoints
        box = torch.ones_like(graph.r, dtype=torch.bool)
        if self.r_box is not None:
            box = box & (graph.r <= self.r_box)
        if self.z_box is not None:
            box = box & (graph.z <= self.z_box)

        # Take ellipsis out of spacepoints
        ell = torch.zeros_like(graph.r)

        if self.r_radius is not None:
            ell += graph.r**2 / self.r_radius**2

        if self.z_radius is not None:
            ell += graph.z**2 / self.z_radius**2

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


    def modify_graph(self, graph):
        hit_mask = self.get_hit_mask(graph)

        if self.debug_plot:
            import matplotlib.pyplot as plt
            plt.scatter(graph.z[hit_mask], graph.r[hit_mask])
            plt.show()

        # Do not remove spacepoints, so no remapping is necessary
        hit_idxs_to_keep = torch.arange(len(graph.x))[hit_mask]

        self.remove_edges_and_edge_features(graph, hit_idxs_to_keep, "track_edges", self.track_features)
        self.remove_edges_and_edge_features(graph, hit_idxs_to_keep, "edge_index", ["scores", "weights"])

        # Re-Do truth building, to ensure that everything is well behaved
        graph.y, graph.truth_map = graph_intersection(
            graph.edge_index,
            graph.track_edges,
            return_y_pred=True,
            return_truth_to_pred=True,
        )


        #print(graph)
        #exit()

        return graph
