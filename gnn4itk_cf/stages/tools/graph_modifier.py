# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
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
from torch_geometric.data import Dataset
import re
from itertools import chain, product, combinations
from torch_geometric.data import Data
import torch
import warnings
from gnn4itk_cf.utils import load_datafiles_in_dir



def cantor_pairing(a):
    return a[1] + ((a[0] + a[1])*(a[0] + a[1] + 1))//2

def cantor_pairing_inv(z):
    def f(w):
        return (w*(w+1))//2

    def q(z):
        return np.floor(0.5*(np.sqrt(8*z + 1) - 1))

    res = np.zeros((2, len(z)), dtype=int)
    res[1] = z - f(q(z))
    res[0] = q(z) - res[1]

    return res

# def cantor_eff_pur


class ModifierDataset(Dataset):
    def __init__(self, input_dir, data_name = None, num_events = None):
        super().__init__(input_dir, None, None, None)
        
        self.input_dir = input_dir
        self.data_name = data_name
        self.num_events = num_events
        
        self.input_paths = load_datafiles_in_dir(self.input_dir, self.data_name, self.num_events)
        self.input_paths.sort() # We sort here for reproducibility
        
    def len(self):
        return len(self.input_paths)

    def get(self, idx):
        event_path = self.input_paths[idx]
        return torch.load(event_path, map_location=torch.device("cpu"))



class GraphModifier:
    """

    """
    def __init__(self, config):
        self.hparams = config
        self.target_pur = config["target_pur"]
        self.input_cut = config["input_cut"]
        assert self.target_pur > 0.0
        assert self.target_pur <= 1.0

    @classmethod
    def infer(cls, config):
        """ 
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        It assumes a set of basic steps. These are:
        1. Convert to CSV - This should be implemented by the user
        2. Convert to PyG
        """
        
        modifier = cls(config)
        modifier._load_data()
        
        for dataset, dataset_name in zip([modifier.trainset, modifier.valset, modifier.testset], ["trainset", "valset", "testset"]):
            if dataset is not None:
                modifier._modify_all(dataset, dataset_name)

        return modifier
    
    
    def _load_data(self):
        """
        Load in the data for training, validation and testing.
        """

        for data_name, data_num in zip(["trainset", "valset", "testset"], self.hparams["data_split"]):
            if data_num > 0:
                dataset = ModifierDataset(self.hparams["input_dir"], data_name, data_num)
                setattr(self, data_name, dataset)
    
    
    def _modify_all(self, dataset, dataset_name):
        output_dir = os.path.join(self.hparams["stage_dir"], dataset_name)
        os.makedirs(output_dir, exist_ok=True)

        max_workers = self.hparams["max_workers"] if "max_workers" in self.hparams else None
        if max_workers != 1:
            process_map(
                partial(self._modify, output_dir=output_dir), 
                dataset, max_workers=max_workers, 
                chunksize=1, 
                desc=f"Building {dataset_name} CSV files"
            )
        else:
            for event in tqdm(dataset, desc=f"Building {dataset_name} CSV files"):
                self._modify(event, output_dir=output_dir)


    def predict_dataloader(self):
        self.datasets = []
        dataloaders = []
        for i, (data_name, data_num) in enumerate(zip(["trainset", "valset", "testset"], self.hparams["data_split"])):
            if data_num > 0:
                dataset = Dataset(os.path.join(self.hparams["input_dir"], data_name))
                self.datasets.append(dataset)
                num_workers = 16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][i]
                dataloaders.append(DataLoader(dataset, batch_size=1, num_workers=num_workers))
        return dataloaders


    def _modify(self, event, output_dir):
        event.config.append(self.hparams)
        
        cantor_true = cantor_pairing(event.track_edges)
        cantor_pred = cantor_pairing(event.edge_index)

        if "scores" in event:
            cantor_pred = cantor_pred[ event.scores > self.input_cut ]

        # Make efficiency 1
        cantor_eff = np.union1d(cantor_true, cantor_pred)

        # Sort so that true edges are at beginning and false at end
        isin_idxs = np.argsort(np.logical_not(np.isin(cantor_eff, cantor_true)))
        cantor_eff = cantor_eff[isin_idxs]

        # Remove edges from the end so that purity equals target purity
        n_false = int(len(cantor_true)*(1 - self.target_pur) / self.target_pur)
        new_size = len(cantor_true) + n_false
        if new_size < len(cantor_eff):
            cantor_eff = cantor_eff[:new_size]

        # create truth array
        y_true = torch.cat([torch.ones(len(cantor_true)), torch.zeros(n_false)])
        assert len(cantor_eff) == len(y_true)

        # shuffle true and false again
        shuffle_idxs = np.arange(len(cantor_eff))
        np.random.shuffle(shuffle_idxs)

        cantor_eff = cantor_eff[shuffle_idxs]
        y_true = y_true[shuffle_idxs]

        # set new edge index and true
        event.edge_index = torch.tensor(cantor_pairing_inv(cantor_eff))
        event.y = y_true
        
        torch.save(event.cpu(), os.path.join(output_dir, f"event{np.asarray(event.event_id).flatten()[0]}.pyg"))
