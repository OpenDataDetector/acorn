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

# 3rd party imports
import os
import logging
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.data import Data
import gc
import psutil

try:
    import cudf
except ImportError:
    logging.warning("cuDF not found, using pandas instead")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Local imports
from ..graph_construction_stage import GraphConstructionStage
from . import utils


class PyModuleMap(GraphConstructionStage):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the PyModuleMap - a python implementation of the Triplet Module Map.
        """
        self.hparams = hparams
        self.use_csv = True
        # Refactor: Use hparams to get the accelerator type, default to "cpu"
        accelerator = self.hparams.get("accelerator", "cpu")
        self.gpu_available = accelerator == "cuda" and torch.cuda.is_available()
        self.device = torch.device(accelerator if self.gpu_available else "cpu")

        # Logging config
        self.log = logging.getLogger("PyModuleMap")
        log_level = (
            self.hparams["log_level"].upper()
            if "log_level" in self.hparams
            else "WARNING"
        )

        if log_level == "WARNING":
            self.log.setLevel(logging.WARNING)
        elif log_level == "INFO":
            self.log.setLevel(logging.INFO)
        elif log_level == "DEBUG":
            self.log.setLevel(logging.DEBUG)
        else:
            raise ValueError(f"Unknown logging level {log_level}")

        self.log.info("Initializing PyModuleMap")
        self.log.info(f"Device set to {self.device}")
        self.log.info(f"Logging level set to {log_level}")

        self.load_module_map()

    def to(self, device):
        return self

    def load_module_map(self):
        """
        Load in the module map dataframe. Should be in CSV format.
        """
        self.log.info("Loading module map")
        module_map_filename = self.hparams["module_map_path"]

        self.log.info(f"Loading module map from {module_map_filename}")

        if module_map_filename.endswith(".root"):
            self.MM = utils.load_module_map_uproot(self.hparams["module_map_path"])
        elif module_map_filename.endswith(".csv") or module_map_filename.endswith(
            ".txt"
        ):
            names = [
                "mid_1",
                "mid_2",
                "mid_3",
                "occurence",
                "z0max_12",
                "z0min_12",
                "dphimax_12",
                "dphimin_12",
                "phiSlopemax_12",
                "phiSlopemin_12",
                "detamax_12",
                "detamin_12",
                "z0max_23",
                "z0min_23",
                "dphimax_23",
                "dphimin_23",
                "phiSlopemax_23",
                "phiSlopemin_23",
                "detamax_23",
                "detamin_23",
                "diff_dzdr_max",
                "diff_dzdr_min",
                "diff_dydx_max",
                "diff_dydx_min",
            ]
            self.MM = pd.read_csv(
                self.hparams["module_map_path"],
                names=names,
                header=None,
                delim_whitespace=True,
            )
        else:
            raise ValueError(
                "Unsupported module map file extension, should be .root, .txt or .csv"
            )

        self.log.info(f"Module map loaded from {module_map_filename}")

        self.MM_1, self.MM_2, self.MM_triplet = self.get_module_features(self.MM)

        if self.gpu_available:
            self.MM_1 = cudf.from_pandas(self.MM_1)
            self.MM_2 = cudf.from_pandas(self.MM_2)
            self.MM_triplet = cudf.from_pandas(self.MM_triplet)

    def build_graphs(self, dataset, data_name):
        """
        Build the graphs for the data.
        """
        self.log.info(f"Starting to build graphs for {data_name}")
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        self.log.info(f"Building graphs for {data_name}")

        for graph, _, truth in tqdm(dataset):
            if graph is None:
                continue
            if os.path.exists(os.path.join(output_dir, f"event{graph.event_id}.pyg")):
                print(f"Graph {graph.event_id} already exists, skipping...")
                continue

            graph = self.build_graph(graph, truth)
            torch.save(graph, os.path.join(output_dir, f"event{graph.event_id}.pyg"))

        self.log.info(f"Completed building graphs for {data_name}")

    # DELETE ME!
    def test_pyg_data_to_cpu(self):
        self.log.info(
            "Starting test: PyG Data object transfer to CPU with varying sizes."
        )
        for num_nodes in [100, 1000, 10000, 100000, 1000000]:
            self.log.info(f"Creating feature matrix for {num_nodes} nodes.")
            x = torch.randn(num_nodes, 3)  # Feature matrix with 3 features per node
            self.log.info(f"Feature matrix for {num_nodes} nodes created.")

            self.log.info(f"Generating random edges for {num_nodes} nodes.")
            edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2))  # Random edges
            self.log.info(f"Random edges for {num_nodes} nodes generated.")

            self.log.info(
                f"Transferring PyG Data object with {num_nodes} nodes to CPU."
            )
            data = Data(x=x, edge_index=edge_index).to("cpu")
            self.log.info(f"PyG Data object with {num_nodes} nodes transferred to CPU.")

            assert data.x.is_cuda is False, "Data was not moved to CPU correctly"
            self.log.info(
                f"Verified: PyG Data with {num_nodes} nodes successfully moved to CPU."
            )

    # DELETE ME!
    def test_pandas_dataframe_to_cpu(self):
        self.log.info("Testing pandas DataFrame creation with varying sizes.")
        for num_rows in [100, 1000, 10000, 100000, 1000000]:
            df = pd.DataFrame(
                np.random.randint(0, 100, size=(num_rows, 4)), columns=list("ABCD")
            )
            assert isinstance(df, pd.DataFrame), "Object is not a pandas DataFrame"
            self.log.info(
                f"pandas DataFrame with {num_rows} rows successfully created and is on CPU."
            )

    # DELETE ME!
    def run_memory_handling_tests(self):
        self.test_pyg_data_to_cpu()
        self.test_pandas_dataframe_to_cpu()

    def build_graph(self, graph, truth):
        """
        Build the graph for the data.
        """
        self.log.info(f"Building graph for event {graph.event_id}")
        self.log.info(f"Stats for event {graph.event_id}:")
        self.log.info(f"Number of hits in graph: {graph.x.shape[0]}")
        self.log.info(f"Number of hits in truth: {truth.shape[0]}")

        # Add memory tests here
        # self.run_memory_handling_tests()

        if not graph.x.device == self.device:
            self.log.info(f"Moving graph to device: {self.device}")
            graph = graph.to(self.device)
        self.log.info(f"Graph moved to device: {self.device}")
        hits = cudf.from_pandas(truth.copy()) if self.gpu_available else truth.copy()
        self.log.info(
            f"Hit data prepared {'using cudf' if self.gpu_available else 'as pandas DataFrame'}."
        )

        hits = self.get_hit_features(hits)
        self.log.info("Hit features extracted.")
        if self.device == "cuda":
            self.log.info("Merging hits with module map on CUDA.")
            merged_hits_1 = hits.merge(
                self.MM_1, how="inner", left_on="mid", right_on="mid_2"
            ).to_pandas()  # .drop(columns="mid")
            merged_hits_2 = hits.merge(
                self.MM_2, how="inner", left_on="mid", right_on="mid_2"
            ).to_pandas()  # .drop(columns="mid")
        else:
            self.log.info("Merging hits with module map on CPU.")
            merged_hits_1 = hits.merge(
                self.MM_1, how="inner", left_on="mid", right_on="mid_2"
            ).drop(columns="mid")
            merged_hits_2 = hits.merge(
                self.MM_2, how="inner", left_on="mid", right_on="mid_2"
            ).drop(columns="mid")

        self.log.info("Generating first doublet edges.")
        doublet_edges_1 = self.get_doublet_edges(
            hits, merged_hits_1, "mid", "mid_1", first_doublet=True
        )
        gc.collect()
        self.log.info("First set of doublet edges generated.")
        cols_to_keep = [
            "hid_1",
            "hid_2",
            "mid_1",
            "mid_2",
            "mid_3",
            "x_1",
            "x_2",
            "y_1",
            "y_2",
            "r_1",
            "r_2",
            "z_1",
            "z_2",
        ]
        cols_to_drop = [
            col for col in doublet_edges_1.columns if col not in cols_to_keep
        ]
        doublet_edges_1.drop(columns=cols_to_drop, inplace=True)

        self.log.info("Generating second doublet edges.")
        doublet_edges_2 = self.get_doublet_edges(
            hits, merged_hits_2, "mid", "mid_3", first_doublet=False
        )
        gc.collect()
        self.log.info("Second set of doublet edges generated.")
        cols_to_keep_2 = [
            "hid_1",
            "hid_2",
            "mid_1",
            "mid_2",
            "mid_3",
            "x_2",
            "y_2",
            "r_2",
            "z_2",
        ]
        cols_to_drop_2 = [
            col for col in doublet_edges_2.columns if col not in cols_to_keep_2
        ]
        doublet_edges_2.drop(columns=cols_to_drop_2, inplace=True)
        doublet_edges_2.rename(
            columns={
                "hid_1": "hid_2",
                "hid_2": "hid_3",
                "x_2": "x_3",
                "y_2": "y_3",
                "r_2": "r_3",
                "z_2": "z_3",
            },
            inplace=True,
        )
        self.log.info("Renamed columns for second set of doublet edges.")
        doublet_edges_2 = doublet_edges_2.merge(
            self.MM_triplet,
            how="inner",
            left_on=["mid_1", "mid_2", "mid_3"],
            right_on=["mid_1", "mid_2", "mid_3"],
        )
        self.log.info("Merged with MM_triplet for triplet edges.")

        triplet_edges = doublet_edges_1.merge(
            doublet_edges_2,
            how="inner",
            left_on=["mid_1", "hid_2", "mid_3"],
            right_on=["mid_1", "hid_2", "mid_3"],
            suffixes=("_1", "_2"),
        )
        self.log.info("Triplet edges generated.")
        triplet_edges = self.apply_triplet_cuts(triplet_edges)
        self.log.info("Applied triplet cuts.")

        if self.gpu_available:
            self.log.info("Concatenating and deduplicating edges on GPU.")
            doublet_edges = cudf.concat(
                [
                    triplet_edges[["hid_1", "hid_2"]],
                    triplet_edges[["hid_2", "hid_3"]].rename(
                        columns={"hid_2": "hid_1", "hid_3": "hid_2"}
                    ),
                ]
            ).drop_duplicates()
            self.log.info(
                "Converting cudf DataFrame to PyTorch tensor directly on GPU."
            )
            # Convert cudf DataFrame to PyTorch tensor directly on GPU
            edge_index_tensor = torch.from_dlpack(doublet_edges.to_dlpack()).long().T

            # Free up the GPU memory by deleting the cudf DataFrame
            del doublet_edges
            self.log.info("GPU memory freed.")
        else:
            self.log.info("Concatenating and deduplicating edges on CPU.")
            doublet_edges = pd.concat(
                [
                    triplet_edges[["hid_1", "hid_2"]],
                    triplet_edges[["hid_2", "hid_3"]].rename(
                        columns={"hid_2": "hid_1", "hid_3": "hid_2"}
                    ),
                ]
            ).drop_duplicates()
            self.log.info("Converting pandas DataFrame to PyTorch tensor.")
            # Convert pandas DataFrame to PyTorch tensor
            edge_index_tensor = torch.tensor(doublet_edges.values.T, dtype=torch.long)

        doublet_edges = doublet_edges.drop_duplicates()
        graph.edge_index = torch.tensor(doublet_edges.values.T, dtype=torch.long)
        if not torch.equal(
            graph.hit_id, torch.arange(graph.hit_id.size(0), device=graph.hit_id.device)
        ):
            # We need to re-index the edge index since there are missing nodes
            self.reindex_edge_index(graph)
        graph.edge_index = edge_index_tensor
        self.log.info("Edge index tensor assigned to graph.")
        y, truth_map = utils.graph_intersection(
            graph.edge_index,
            graph.track_edges.to(self.device),
            return_y_pred=True,
            return_truth_to_pred=True,
        )
        graph.y = y
        graph.truth_map = truth_map
        self.log.info(f"Graph built for event {graph.event_id}")

        return graph

    def reindex_edge_index(self, graph):
        """
        Reindex the edge index to account for missing nodes.
        Missing nodes are likely due to a hard cut, and are not a problem.
        """
        hit_id_to_vector_index = torch.full(
            (graph.hit_id.max() + 1,), -1, dtype=torch.long
        )
        hit_id_to_vector_index[graph.hit_id] = torch.arange(graph.hit_id.size(0))
        graph.edge_index = hit_id_to_vector_index[graph.edge_index]

    def get_hit_features(self, hits):
        self.log.debug("Extracting hit features")
        hits = hits.rename(columns={"hit_id": "hid", "module_id": "mid"})
        hits["r"] = np.sqrt(hits.x**2 + hits.y**2)
        hits["z"] = hits.z
        hits["eta"] = self.calc_eta(hits.r, hits.z)
        hits["phi"] = np.arctan2(hits.y, hits.x)

        # Drop all other columns
        hits = hits[["hid", "mid", "r", "x", "y", "z", "eta", "phi"]]
        return hits

    @staticmethod
    def calc_eta(r, z):
        theta = np.arctan2(r, z)
        return -1.0 * np.log(np.tan(theta / 2.0))

    def get_doublet_edges(
        self, hits, merged_hits, left_merge, right_merge, first_doublet=True
    ):
        suffixes = ("_1", "_2") if first_doublet else ("_2", "_1")
        doublet_edges = []
        batch_size = self.hparams.get("batch_size", None)

        if batch_size is not None:
            total_rows = merged_hits.shape[0]
            for batch_idx in range(0, total_rows, batch_size):
                start_idx = batch_idx
                end_idx = min(batch_idx + batch_size, total_rows)

                if self.device == "cuda":
                    # Convert to cudf for GPU processing
                    subset_merged = cudf.from_pandas(
                        merged_hits.iloc[start_idx:end_idx]
                    )
                else:
                    subset_merged = merged_hits.iloc[start_idx:end_idx]

                self.log.info(
                    f"Memory usage before processing batch: {psutil.virtual_memory().used / 1e9} Gb"
                )
                subset_edges = hits.merge(
                    subset_merged,
                    how="inner",
                    left_on=left_merge,
                    right_on=right_merge,
                    suffixes=suffixes,
                )
                self.log.info(
                    f"Memory usage after merging hits: {psutil.virtual_memory().used / 1e9} Gb"
                )
                subset_edges = self.apply_doublet_cuts(subset_edges, first_doublet)
                doublet_edges.append(subset_edges)
                self.log.info(
                    f"Memory usage after applying cuts: {psutil.virtual_memory().used / 1e9} Gb"
                )

                del subset_edges, subset_merged
                gc.collect()
                # Print memory usage
                self.log.info(
                    f"Memory usage after processing batch: {psutil.virtual_memory().used / 1e9} Gb"
                )

            # Concatenate all processed edges
            if self.device == "cuda":
                doublet_edges = cudf.concat(doublet_edges)
                # Convert back to pandas if necessary
                doublet_edges = doublet_edges.to_pandas()
            else:
                doublet_edges = pd.concat(doublet_edges)

        else:
            # Process without batching
            doublet_edges = hits.merge(
                merged_hits,
                how="inner",
                left_on=left_merge,
                right_on=right_merge,
                suffixes=suffixes,
            )
            doublet_edges = self.apply_doublet_cuts(doublet_edges, first_doublet)

        return doublet_edges

    @staticmethod
    def get_module_features(MM):
        cols_1 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "z0max_12",
            "z0min_12",
            "dphimax_12",
            "dphimin_12",
            "phiSlopemax_12",
            "phiSlopemin_12",
            "detamax_12",
            "detamin_12",
        ]
        MM_ids_1 = MM[cols_1]

        cols_2 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "z0max_23",
            "z0min_23",
            "dphimax_23",
            "dphimin_23",
            "phiSlopemax_23",
            "phiSlopemin_23",
            "detamax_23",
            "detamin_23",
        ]
        MM_ids_2 = MM[cols_2]

        cols_3 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "diff_dzdr_max",
            "diff_dzdr_min",
            "diff_dydx_max",
            "diff_dydx_min",
        ]
        MM_triplet = MM[cols_3]

        return MM_ids_1, MM_ids_2, MM_triplet

    def get_deltas(self, hits):
        delta_eta = hits.eta_1 - hits.eta_2
        delta_z = hits.z_2 - hits.z_1
        delta_r = hits.r_2 - hits.r_1

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)

        z0 = hits.z_1 - (hits.r_1 * delta_z / delta_r)

        phi_slope = delta_phi / delta_r

        return delta_eta, delta_phi, z0, phi_slope

    @staticmethod
    def reset_angle(angles):
        angles[angles > np.pi] = angles[angles > np.pi] - 2 * np.pi
        angles[angles < -np.pi] = angles[angles < -np.pi] + 2 * np.pi

        return angles

    def apply_doublet_cuts(self, hits, first_doublet=True):
        self.log.debug("Applying doublet cuts")
        suffix = "12" if first_doublet else "23"

        delta_eta = hits.eta_1 - hits.eta_2
        eta_mask = (delta_eta < hits[f"detamax_{suffix}"]) & (
            delta_eta > hits[f"detamin_{suffix}"]
        )

        hits = hits[eta_mask]

        delta_z = hits.z_2 - hits.z_1
        delta_r = hits.r_2 - hits.r_1
        z0 = hits.z_1 - (hits.r_1 * delta_z / delta_r)

        r_z_mask = (z0 < hits[f"z0max_{suffix}"]) & (z0 > hits[f"z0min_{suffix}"])
        hits = hits[r_z_mask]

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)

        phi_mask = (delta_phi < hits[f"dphimax_{suffix}"]) & (
            delta_phi > hits[f"dphimin_{suffix}"]
        )
        hits = hits[phi_mask]

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)
        delta_r = hits.r_2 - hits.r_1
        phi_slope = delta_phi / delta_r
        phi_slope_mask = (phi_slope < hits[f"phiSlopemax_{suffix}"]) & (
            phi_slope > hits[f"phiSlopemin_{suffix}"]
        )

        hits = hits[phi_slope_mask]

        return hits

    def apply_triplet_cuts(self, triplet_edges):
        self.log.debug("Applying triplet cuts")
        dy_12 = triplet_edges.y_2 - triplet_edges.y_1
        dy_23 = triplet_edges.y_2 - triplet_edges.y_3
        dx_12 = triplet_edges.x_1 - triplet_edges.x_2
        dx_23 = triplet_edges.x_2 - triplet_edges.x_3
        diff_dydx = dy_12 / dx_12 - dy_23 / dx_23
        diff_dydx[(dx_12 == 0) & (dx_23 == 0)] = 0

        dydz_mask = (diff_dydx < triplet_edges.diff_dydx_max) & (
            diff_dydx > triplet_edges.diff_dydx_min
        )
        triplet_edges = triplet_edges[dydz_mask]

        dz_12 = triplet_edges.z_2 - triplet_edges.z_1
        dz_23 = triplet_edges.z_3 - triplet_edges.z_2
        dr_12 = triplet_edges.r_2 - triplet_edges.r_1
        dr_23 = triplet_edges.r_3 - triplet_edges.r_2

        diff_dzdr = dz_12 / dr_12 - dz_23 / dr_23
        diff_dzdr[(dr_12 == 0) & (dr_23 == 0)] = 0

        dzdr_mask = (diff_dzdr < triplet_edges.diff_dzdr_max) & (
            diff_dzdr > triplet_edges.diff_dzdr_min
        )
        triplet_edges = triplet_edges[dzdr_mask]

        return triplet_edges

    # TODO: Refactor the apply_triplet_cuts function to use this function
    @staticmethod
    def get_triplet_mask(triplet_edges, feats_A, feats_B, feats_min_max):
        dA_12 = triplet_edges[feats_A[1]] - triplet_edges[feats_A[0]]
        dA_23 = triplet_edges[feats_A[1]] - triplet_edges[feats_A[2]]
        dB_12 = triplet_edges[feats_B[1]] - triplet_edges[feats_B[0]]
        dB_23 = triplet_edges[feats_B[1]] - triplet_edges[feats_B[2]]
        diff_dAdB = dA_12 / dB_12 - dA_23 / dB_23
        diff_dAdB[(dB_12 == 0) & (dB_23 == 0)] = 0

        return (diff_dAdB < triplet_edges[feats_min_max[1]]) & (
            diff_dAdB > triplet_edges[feats_min_max[0]]
        )
