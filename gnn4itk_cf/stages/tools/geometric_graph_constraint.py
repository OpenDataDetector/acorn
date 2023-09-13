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

import numpy as np
import pandas as pd
import yaml
from typing import Union
import glob
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from functools import partial
from torch_geometric.data import Dataset as TorchGeometricDataset
import re
from itertools import chain, product, combinations
from torch_geometric.data import Data
import torch
import warnings
from gnn4itk_cf.utils import load_datafiles_in_dir
from gnn4itk_cf.stages.graph_construction.models.utils import graph_intersection


def _compute_z_intersect(event):
    """
    z intersect, use z = f(r) = m*r + z_intersect
    """
    ra = event.r[event.edge_index[0]]
    za = event.z[event.edge_index[0]]

    rb = event.r[event.edge_index[1]]
    zb = event.z[event.edge_index[1]]

    m = (za - zb) / (ra - rb)
    return za - m * ra


def _compute_closest_xy_distance(event):
    """
    xy plane constraint.
    Project origin
    """
    p1 = torch.vstack((event.x[event.edge_index[0]], event.y[event.edge_index[0]])).T
    p2 = torch.vstack((event.x[event.edge_index[1]], event.y[event.edge_index[1]])).T
    origin = torch.zeros_like(p1)

    direction = p2 - p1
    
    def vecdot(a, b):
        return (a * b).sum(dim=1)

    t0 = vecdot(direction, origin - p1) / vecdot(direction, direction)
    shift = t0.reshape(-1,1) * direction
    closest_point = p1 + shift

    return torch.sqrt(closest_point[:, 0] ** 2 + closest_point[:, 1] ** 2)


class Dataset(TorchGeometricDataset):
    def __init__(self, input_dir, data_name=None, num_events=None):
        super().__init__(input_dir, None, None, None)

        self.input_dir = input_dir
        self.data_name = data_name
        self.num_events = num_events

        self.input_paths = load_datafiles_in_dir(
            self.input_dir, self.data_name, self.num_events
        )
        self.input_paths.sort()  # We sort here for reproducibility

    def len(self):
        return len(self.input_paths)

    def get(self, idx):
        event_path = self.input_paths[idx]
        return torch.load(event_path, map_location=torch.device("cpu"))


class GeometricGraphConstraint:
    """
    Class for removing edges based on geometric cuts
    """

    def __init__(self, config):
        self.hparams = config        
        assert "max_abs_z_intersect" in self.hparams
        assert "max_distance_origin_xy" in self.hparams

    @classmethod
    def infer(cls, config):
        """
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        It assumes a set of basic steps. These are:
        1. Convert to CSV - This should be implemented by the user
        2. Convert to PyG
        """

        c = cls(config)
        c._load_data()

        for dataset, dataset_name in zip(
            [c.trainset, c.valset, c.testset],
            ["trainset", "valset", "testset"],
        ):
            if dataset is not None:
                c._process_all(dataset, dataset_name)

        return c

    def _load_data(self):
        """
        Load in the data for training, validation and testing.
        """

        for data_name, data_num in zip(
            ["trainset", "valset", "testset"], self.hparams["data_split"]
        ):
            if data_num > 0:
                dataset = Dataset(self.hparams["input_dir"], data_name, data_num)
                setattr(self, data_name, dataset)

    def _process_all(self, dataset, dataset_name):
        output_dir = os.path.join(self.hparams["stage_dir"], dataset_name)
        os.makedirs(output_dir, exist_ok=True)

        max_workers = (
            self.hparams["max_workers"] if "max_workers" in self.hparams else 1
        )
        if max_workers != 1:
            process_map(
                partial(self._process_event, output_dir=output_dir),
                dataset,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Building {dataset_name} CSV files",
            )
        else:
            for event in tqdm(dataset, desc=f"Building {dataset_name} CSV files"):
                self._process_event(event, output_dir=output_dir)

    def _process_event(self, event, output_dir):
        print(event)
        event.config.append(self.hparams)

        z_intersect = _compute_z_intersect(event)
        valid_z_intersect = abs(z_intersect) < self.hparams["max_abs_z_intersect"]
        print(f"filter out {sum(~valid_z_intersect)} because of z-intersect")

        xy_impact = _compute_closest_xy_distance(event)
        valid_xy_impact = xy_impact < self.hparams["max_distance_origin_xy"]
        print(f"filter out {sum(~valid_xy_impact)} because of xy-distance")
        
        edge_index_mask = valid_z_intersect & valid_xy_impact
        
        # Check if target is affected
        if "target_tracks" in self.hparams:
            min_pt, max_pt = self.hparams["target_tracks"]["pt"]
            min_nhits, max_nhits = self.hparams["target_tracks"]["nhits"]

            target_mask = (event.pt >= min_pt) & (event.pt < max_pt) & (event.nhits >= min_nhits) & (event.nhits < max_nhits)

            l = sum(target_mask)
            target_mask = target_mask[ event.truth_map != -1 ]
            print("base graph target eff: {:.2f}".format(sum(target_mask)/l))

            edge_index_mask_truth_map = edge_index_mask[ event.truth_map[event.truth_map != -1] ]
        
            n_target = sum(target_mask)
            n_invalid_target = sum(~edge_index_mask_truth_map & target_mask)

            n_invalid_z_intersect_target = sum(~valid_z_intersect & target_mask)
            n_invalid_xy_impact_target = sum(~valid_xy_impact & target_mask)
            
            if n_invalid_target > 0:
                print(f"WARNING: Geometric cuts affect {n_invalid_target} target edges ({n_invalid_target/n_target:.2%})")
                print(f"WARNING: {valid_z_intersect} because of z intersect")
                print(f"WARNING: {valid_xy_impact} because of xy impact")
                
        n_removed = sum(~edge_index_mask)
        print(f"INFO: Geometric cuts remove {n_removed} edges ({n_removed/len(edge_index_mask):.2%})")
        assert False

        # Apply mask
        edge_index = event.edge_index[:, edge_index_mask]
        event.edge_index, event.y, event.truth_map = graph_intersection(
            edge_index,
            event.track_edges,
            return_y_pred=True,
            return_truth_to_pred=True,
            unique_pred=False,
        )
        assert event.edge_index.shape[1] == len(event.y)
        assert event.track_edges.shape[1] == len(event.truth_map)

        torch.save(
            event.cpu(),
            os.path.join(
                output_dir, f"event{np.asarray(event.event_id).flatten()[0]}.pyg"
            ),
        )
