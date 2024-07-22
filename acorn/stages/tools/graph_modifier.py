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
import torch
from tqdm import tqdm


class GraphModifier:
    """
    A class for performing certain modifications on provided graph data
    """

    def __init__(self, config):
        self.files = None
        if isinstance(config, dict):
            self.config = config
        elif isinstance(config, str):
            self.config = yaml.load(open(config, "r"), Loader=yaml.FullLoader)
        else:
            raise NotImplementedError

    @classmethod
    def infer(cls, config):

        for data_name in ["trainset", "valset", "testset"]:
            if hasattr(cls, data_name):
                cls.modify_graphs(
                    dataset=getattr(cls, data_name), data_name=data_name
                )

    def modify_graphs(self, dataset, data_name):
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        self.log.info(f"Modify graphs for {data_name}")

        for graph in tqdm(dataset):
            if graph is None:
                continue
            if os.path.exists(os.path.join(output_dir, f"event{graph.event_id}.pyg")):
                print(f"Graph {graph.event_id} already exists, skipping...")
                continue

            graph = self.modify_graph(graph)
            torch.save(graph, os.path.join(output_dir, f"event{graph.event_id}.pyg"))


    def modify_graph(self, graph):
        print(graph)

        return graph
