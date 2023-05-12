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



class GraphModifier:
    """

    """
    def __init__(self, config):
        self.hparams = config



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


    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        """

        dataset = self.datasets[dataloader_idx]
        batch = self.modify(batch)

        dataset.unscale_features(batch)
        batch.config.append(self.hparams)

        datatype = dataset.data_name
        os.makedirs(os.path.join(self.hparams["stage_dir"], datatype), exist_ok=True)
        torch.save(batch.cpu(), os.path.join(self.hparams["stage_dir"], datatype, f"event{batch.event_id}.pyg"))


    def modify():
        for name, split in zip(self.datatypes, self.splits):
            this_input_dir = os.path.join(self.input_dir, name)
            assert os.path.exists(this_input_dir)

            this_output_dir = os.path.join(self.output_dir, name)
            os.makedirs(this_output_dir, exist_ok=True)

            all_events  = sorted(
                np.unique([os.path.join(this_input_dir, event[:14]) for event in os.listdir(this_input_dir)])
            )[:split]

            for event_file in tqdm(all_events, desc="modify {} graphs".format(name)):
                event = torch.load(event_file).detach().cpu()

                # print_eff_pur(event)

                cantor_true = cantor_pairing(event.track_edges)
                cantor_pred = cantor_pairing(event.edge_index)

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

                # print_eff_pur(event)

                torch.save(event, os.path.join(this_output_dir, os.path.basename(event_file)))
