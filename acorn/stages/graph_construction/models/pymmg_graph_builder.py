# Copyright (C) 2023-2025 CERN for the benefit of the ATLAS collaboration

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
from functools import partial
import numpy as np
import torch
import uproot
from tqdm import tqdm

# Local imports
from ..graph_construction_stage import GraphConstructionStage
from . import utils
from acorn.utils.pymmg_utils import configure_mmg_device
from .utils import load_module_map_uproot
from acorn.utils.loading_utils import (
    remove_variable_name_prefix_in_pyg,
    save_pyg,
    pyg_exists,
    load_pyg,
    infer_num_nodes,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


_graph_builder = None

NEW_TRIPLET_CUTS = ("circle_d0", "curvature", "delta_curvature", "z_residual")


def validate_native_cut_support(map_path, backend):
    """Reject backends that would silently ignore inference-map scalar bounds."""
    with uproot.open(map_path) as source:
        branches = set(source["TreeModuleTriplet"].keys())
    required = []
    for name in NEW_TRIPLET_CUTS:
        present = [name + suffix in branches for suffix in ("_min", "_max")]
        if any(present) and not all(present):
            raise ValueError(f"Incomplete module-map bounds for {name}")
        if all(present):
            required.append(name)
    missing = set(required) - set(getattr(backend, "supported_triplet_cuts", ()))
    if missing:
        raise RuntimeError(
            "Installed PyMMG cannot apply module-map cuts "
            f"{sorted(missing)}. Rebuild PyMMG against MMG with native triplet "
            "physics support; these cuts must not be silently ignored."
        )
    return required


def _init_graph_builder(mm_pattern, device_index=0, nb_blocks=512):
    import pymmg
    from pymmg import GraphBuilder

    validate_native_cut_support(mm_pattern + ".triplets.root", pymmg)
    global _graph_builder
    _graph_builder = GraphBuilder(mm_pattern, device=device_index, nb_blocks=nb_blocks)
    # Reset color state from MMG
    print("\x1b[0m", end="", flush=True)


class PyMMGGraphBuilder(GraphConstructionStage):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialize the PYMMGGraphBuilder model, a Python wrapper built on PyMMG (https://gitlab.cern.ch/gnn4itkteam/pymodulemapgraph)
        to interface with ModuleMapGraph (https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph).
        """
        self.hparams = hparams

        # Logging config
        self.log = logging.getLogger("ModuleMapGraph")
        log_level = (
            hparams["log_level"].upper() if "log_level" in hparams else "WARNING"
        )

        if log_level == "WARNING":
            self.log.setLevel(logging.WARNING)
        elif log_level == "INFO":
            self.log.setLevel(logging.INFO)
        elif log_level == "DEBUG":
            self.log.setLevel(logging.DEBUG)
        else:
            raise ValueError(f"Unknown logging level {log_level}")

        try:
            import pymmg
        except ImportError:
            self.log.error("Failed to import pymmg. Please ensure pymmg is installed.")
            raise

        self._device_index = configure_mmg_device(hparams)
        self.device = f"cuda:{self._device_index}"
        self.log.info(f"Using CUDA device index {self._device_index}")
        module_map_path = hparams.get("module_map_pattern_path")
        if module_map_path is None:
            raise ValueError(
                "Module map pattern path is not provided in yaml configuration."
            )
        if not all(
            os.path.exists(module_map_path + suffix)
            for suffix in (".doublets.root", ".triplets.root")
        ):
            raise ValueError(
                f"Module map pattern path {module_map_path} is missing triplets and/or doublets module map"
            )
        self._native_triplet_cuts = validate_native_cut_support(
            self.hparams["module_map_pattern_path"] + ".triplets.root", pymmg
        )

        # PyMMG (the compiled ModuleMapGraph library) has an unresolved crash
        # when a hit's module_id is not covered by the module map: on real
        # events, ~20% of hits typically fall on modules outside the map's
        # coverage, and reading garbage from an uninitialized index there can
        # cause an out-of-bounds write deep inside the CUDA kernels. Since a
        # module map can only ever produce edges between modules it knows
        # about, hits on uncovered modules could never end up in an edge
        # anyway, so we filter them out ourselves before calling into PyMMG.
        # See https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph (bug report
        # pending) for the underlying root cause.
        mm_df = load_module_map_uproot(
            self.hparams["module_map_pattern_path"] + ".triplets.root"
        )
        self._covered_module_ids = torch.from_numpy(
            np.unique(
                np.concatenate(
                    [
                        mm_df["mid_1"].to_numpy(),
                        mm_df["mid_2"].to_numpy(),
                        mm_df["mid_3"].to_numpy(),
                    ]
                ).astype(np.int64)
            )
        )

    def to(self, device):
        return self

    def build_graphs(self, dataset, data_name):
        """
        Build the graphs for the data.
        """

        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        self.log.info(f"Building graphs for {data_name}")

        # Store dataset location for worker access (picklable scalars)
        self._input_dir = dataset.input_dir
        self._data_name = dataset.data_name

        max_workers = self.hparams.get("max_workers", 1)
        evt_ids = dataset.evt_ids

        existing_filenames = set(os.listdir(output_dir))
        n_before = len(evt_ids)
        evt_ids = [
            evt_id
            for evt_id in evt_ids
            if not self._graph_filename_exists(evt_id, existing_filenames)
        ]
        self.log.info(
            f"Directory scan found {n_before - len(evt_ids)} already-processed events"
            f" out of {n_before}; {len(evt_ids)} remaining"
        )

        if max_workers > 1:
            from multiprocessing import get_context

            pool_cfg = dict(
                processes=max_workers,
                initializer=_init_graph_builder,
                initargs=(
                    self.hparams["module_map_pattern_path"],
                    self._device_index,
                    int(self.hparams.get("nb_blocks", 512)),
                ),
            )

            with get_context("spawn").Pool(**pool_cfg) as pool:
                list(
                    tqdm(
                        pool.imap_unordered(
                            partial(self._process_single_event, output_dir=output_dir),
                            evt_ids,
                            chunksize=1,
                        ),
                        total=len(evt_ids),
                    )
                )
        else:
            _init_graph_builder(
                self.hparams["module_map_pattern_path"],
                self._device_index,
                int(self.hparams.get("nb_blocks", 512)),
            )
            for evt_id in tqdm(evt_ids):
                self._process_single_event(evt_id, output_dir=output_dir)

    def _graph_filename_exists(self, evt_id, existing_filenames):
        """
        Same check as pyg_exists() ('name' or 'name.gz' present), but backed by
        a pre-scanned directory listing instead of a per-file os.path.exists()
        call, which is very slow when repeated per event on network filesystems
        such as EOS.
        """
        name = f"event{evt_id}.pyg"
        return name in existing_filenames or f"{name}.gz" in existing_filenames

    def _process_single_event(self, evt_id, output_dir=None):
        """Process one event: load → build graph → save. Called by Pool workers."""
        graph_file_name = f"event{evt_id}.pyg"
        out_path = os.path.join(output_dir, graph_file_name)
        if pyg_exists(out_path, subdir=self.hparams.get("subdir_size")):
            return

        # Reconstruct input path (mirrors EventDataset.get())
        event_file_root = f"event{evt_id}"
        if self.hparams.get("event_prefix"):
            event_file_root = f"{self.hparams['event_prefix']}_{event_file_root}"
        event_path = os.path.join(self._input_dir, self._data_name, event_file_root)
        in_path = (
            f"{event_path}-graph.pyg"
            if pyg_exists(f"{event_path}-graph.pyg")
            else f"{event_path}.pyg"
        )

        graph = load_pyg(in_path, weights_only=False)
        infer_num_nodes(graph)

        try:
            graph = self.build_graph(graph)
        except RuntimeError as e:
            if "illegal memory access" in str(e).lower():
                # An illegal memory access permanently corrupts this process's
                # CUDA context (documented NVIDIA/PyTorch behavior): every
                # subsequent CUDA call in this process -- including the
                # empty_cache() cleanup below -- will also fail. There is no
                # way to recover and keep processing further events here, so
                # abort loudly with the event id instead of quietly returning
                # (which would otherwise let a poisoned worker silently churn
                # through, and fail on, every event assigned to it afterwards).
                # The directory-scan skip-existing logic means a rerun resumes
                # from this event without redoing already-completed ones.
                self.log.error(
                    f"Unrecoverable CUDA error building graph for event "
                    f"{evt_id}, aborting: {e}"
                )
                raise
            self.log.error(f"Error building graph for event {evt_id}, skipping: {e}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return

        if not self.hparams.get("variable_with_prefix"):
            graph = remove_variable_name_prefix_in_pyg(graph)
        save_pyg(graph, out_path, subdir=self.hparams.get("subdir_size"))

    def build_graph(self, graph):
        assert _graph_builder is not None

        self.log.debug(graph)

        # Filter out hits on modules the module map does not cover (see the
        # comment in __init__), and remap PyMMG's returned edge indices -
        # which are relative to the filtered hit list - back to indices into
        # the full, original hit list, so the output graph's node ordering
        # is unaffected by this filtering.
        covered_mask = torch.isin(graph.hit_module_id, self._covered_module_ids)
        orig_indices = torch.nonzero(covered_mask, as_tuple=True)[0]

        filtered_edge_index = _graph_builder.build_edge_index(
            hit_id=graph.hit_id[covered_mask],
            hit_module_id=graph.hit_module_id[covered_mask],
            hit_x=graph.hit_x[covered_mask],
            hit_y=graph.hit_y[covered_mask],
            hit_z=graph.hit_z[covered_mask],
            nb_hits=int(covered_mask.sum()),
        )
        graph.edge_index = orig_indices[filtered_edge_index]

        y, truth_map = utils.graph_intersection(
            graph.edge_index.to(self.device),
            graph.track_edges.to(self.device),
            return_y_pred=True,
            return_truth_to_pred=True,
        )
        graph.edge_y = y.cpu()
        graph.track_to_edge_map = truth_map.cpu()

        return graph
