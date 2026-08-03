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
import uproot
import logging
import numpy as np
from functools import partial

from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from ..data_reading_stage import EventReader
from . import athena_utils
from . import athena_root_utils
from .athena_datatypes import SPACEPOINTS_DATATYPES, PARTICLES_DATATYPES
from acorn.utils.loading_utils import pyg_exists


class AthenaRootReader(EventReader):
    def __init__(self, config):
        super().__init__(config)
        """
        Here we initialize and load any attributes that are needed for the _build_single_csv function.
        """

        self.log.info("Using AthenaRootReader to read events")

        self.tree_name = "GNN4ITk"
        self.setnames = ["train", "valid", "test"]
        self.fix_index_mismatch = self.config.get(
            "fix_index_mismatch", False
        )  # fix bug only for old dump version

        self.config.setdefault("skip_csv_conversion", True)

        # Get list of all root files in input_dir (sorted)
        input_sets = {
            dataset_name: self.config["input_sets"][f"{dataset_name}"]
            for dataset_name in self.setnames
            if dataset_name in self.config["input_sets"]
        }

        self.root_files = {dataset_name: [] for dataset_name in self.setnames}

        # Make the map of all Athena Event Numbers, TTree entry and file names where we can find them
        # from the input event list txt files
        self.evtsmap = {}

        for dataset_name, evt_list_fname in input_sets.items():
            self.log.info(
                f"Using events listed in {evt_list_fname} for {dataset_name} sample"
            )
            with open(evt_list_fname) as evt_list_file:
                for line in evt_list_file:
                    # we ignore the run number
                    items = line.split()
                    evt = int(items[1])
                    entry = int(items[2])
                    root_fname = str(items[3])
                    self.evtsmap[evt] = {
                        "fname": root_fname,
                        "entry": entry,
                        "dataset_name": dataset_name,
                    }

        # Sanity checks on the sample splitting
        nEvts = len(self.evtsmap)
        print(f"Total number of events : {nEvts}")

        trainset = [e for e, v in self.evtsmap.items() if v["dataset_name"] == "train"]
        validset = [e for e, v in self.evtsmap.items() if v["dataset_name"] == "valid"]
        testset = [e for e, v in self.evtsmap.items() if v["dataset_name"] == "test"]

        if trainset:
            self.log.info(
                "Training events   : {0:>7} -> {1:>7} ({2} evts)".format(
                    trainset[0], trainset[-1], len(trainset)
                )
            )
        if validset:
            self.log.info(
                "Validation events : {0:>7} -> {1:>7} ({2} evts)".format(
                    validset[0], validset[-1], len(validset)
                )
            )
        if testset:
            self.log.info(
                "Test events       : {0:>7} -> {1:>7} ({2} evts)".format(
                    testset[0], testset[-1], len(testset)
                )
            )

        if len(trainset) + len(validset) + len(testset) < nEvts:
            raise ValueError("Error in data splitting, we are not using all events!")

        if len(trainset) + len(validset) + len(testset) > nEvts:
            raise ValueError(
                "Error in data splitting, we are trying to use more events than we can!"
            )

        test1 = list(set(trainset) & set(validset))
        test2 = list(set(trainset) & set(testset))
        test3 = list(set(testset) & set(validset))

        if len(test1) != 0 or len(test2) != 0 or len(test3) != 0:
            raise ValueError(
                "Error in data splitting, train/valid/test sets are not independent!"
            )

        # The sets are good, we can use them (list of event numbers)
        self.trainset = trainset
        self.valset = validset
        self.testset = testset
        self.module_lookup = None

        if self.config.get("overlap_sp_cut"):
            self.log.info(
                f"Selecting overlap space points with flag < {self.config.get('overlap_sp_cut')}"
            )

    def _resolve_filename(self, event):
        if self.config["input_dir"] == "XROOTD":
            return self.evtsmap[event]["fname"]
        fname = os.path.basename(self.evtsmap[event]["fname"])
        return os.path.join(self.config["input_dir"], fname)

    def _file_key(self, event):
        return self._resolve_filename(event) + ":" + self.tree_name

    def _check_spisoverlap(self, tree):
        if "SPisOverlap" not in tree.keys():
            self.fix_index_mismatch = True
            self.log.info(
                "You are running on file older than v5, the +1 shift in cluster indices will be corrected"
            )
            if "SPisOverlap" in athena_root_utils.spacepoint_branch_names:
                athena_root_utils.spacepoint_branch_names.remove("SPisOverlap")
            if "SPisOverlap" in athena_root_utils.truth_col_order:
                athena_root_utils.truth_col_order.remove("SPisOverlap")

    def _build_all_pyg(self, dataset_name):
        # CSVs were requested and written: build graphs from them, as the base class does.
        if not self.config.get("skip_csv_conversion"):
            return super()._build_all_pyg(dataset_name)

        if dataset_name == "trainset":
            dataset = self.trainset
        elif dataset_name == "valset":
            dataset = self.valset
        elif dataset_name == "testset":
            dataset = self.testset
        else:
            self.log.warning(f"Unknown dataset name {dataset_name}")
            return

        if not dataset:
            self.log.warning(f"No dataset available for {dataset_name}")
            return

        stage_dir = os.path.join(self.config["stage_dir"], dataset_name)
        os.makedirs(stage_dir, exist_ok=True)

        dataset = list(dataset)

        max_workers = self.config.get("max_workers", 1)
        if max_workers != 1:
            process_map(
                partial(self._build_single_pyg_event, output_dir=stage_dir),
                dataset,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Building {dataset_name} graphs",
            )
        else:
            for event in tqdm(dataset, desc=f"Building {dataset_name} graphs"):
                self._build_single_pyg_event(event, output_dir=stage_dir)

    def _build_single_pyg_event(self, event_id, output_dir=None):
        os.sched_setaffinity(0, range(1000))

        event_id_str = f"{int(event_id):09}"

        graph_path = os.path.join(
            output_dir, f"{self.event_prefix}event{event_id_str}-graph.pyg"
        )
        if pyg_exists(graph_path):
            self.log.info(f"Graph {event_id} already exists, skipping...")
            return

        result = self._read_event_dataframes(event_id)
        if result is None:
            return
        detectable_particles, truth = result

        self._build_single_pyg_from_df(
            detectable_particles, truth, event_id_str, output_dir
        )

    def _read_event_dataframes(self, event_id):
        """Read one event from ROOT and build the (detectable_particles, truth)
        dataframes. Shared by the CSV and direct-PyG paths; returns None if the
        event should be skipped."""
        entry = self.evtsmap[event_id]["entry"]

        with uproot.open(
            self._file_key(event_id),
            filter_name=athena_root_utils.all_branches,
            library="np",
        ) as tree:
            self._check_spisoverlap(tree)

            if "SPisOverlap" not in tree.keys() and self.config.get("overlap_sp_cut"):
                raise ValueError(
                    "Error, we will try to cut on the overlap space points flag while it is absent in the TTree!"
                )

            part_branches = tree.arrays(
                athena_root_utils.particle_branch_names,
                entry_start=entry,
                entry_stop=(entry + 1),
                library="np",
            )
            sp_branches = tree.arrays(
                athena_root_utils.spacepoint_branch_names,
                entry_start=entry,
                entry_stop=(entry + 1),
                library="np",
            )
            cl_branches = tree.arrays(
                athena_root_utils.cluster_branch_names,
                entry_start=entry,
                entry_stop=(entry + 1),
                library="np",
            )

        particles = athena_root_utils.read_particles(part_branches)
        if particles is None or len(particles) == 0:
            self.log.warning(f"No particles found in event number {event_id}")
            return None
        particles = athena_utils.convert_barcodes(particles)
        particles = particles.astype(
            {k: v for k, v in PARTICLES_DATATYPES.items() if k in particles.columns}
        )

        spacepoints = athena_root_utils.read_spacepoints(
            sp_branches, self.config.get("overlap_sp_cut", 999)
        )
        if len(spacepoints) < 2:
            self.log.warning(
                f"Not enough spacepoints ({len(spacepoints)}) found in event number {event_id}"
            )
            return None

        clusters = athena_root_utils.read_clusters(
            cl_branches, particles, self.fix_index_mismatch
        )

        detectable_particles = athena_utils.get_detectable_particles(
            particles, clusters
        )
        if len(detectable_particles) == 0:
            self.log.warning(f"No detectable particles found in event {event_id}")
            return None

        truth = athena_utils.get_truth_spacepoints(
            spacepoints,
            clusters,
            SPACEPOINTS_DATATYPES,
            self.config.get("phi_overlap_sp_only_same_petal", True),
        )
        truth = athena_utils.remove_undetectable_particles(
            truth, detectable_particles
        )
        truth = athena_utils.add_region_labels(truth, self.config["region_labels"])
        truth = athena_utils.add_module_id(truth, self.module_lookup)

        truth = truth[athena_root_utils.truth_col_order]
        detectable_particles = detectable_particles[
            athena_root_utils.particles_col_order
        ]
        detectable_particles = self._add_track_particle_features(detectable_particles)

        return detectable_particles, truth

    def _add_track_particle_features(self, detectable_particles):
        """track_particle_phi/d0/z0, computed identically for the CSV and direct-PyG
        paths so a config requesting these features gets the same result either way."""
        track_features = self.config["feature_sets"]["track_features"]

        if "track_particle_phi" in track_features:
            detectable_particles["phi"] = np.arctan2(
                detectable_particles["py"], detectable_particles["px"]
            )

        if "track_particle_d0" in track_features:
            vx = detectable_particles["vx"]
            vy = detectable_particles["vy"]
            px = detectable_particles["px"]
            py = detectable_particles["py"]
            pt = detectable_particles["pt"]
            q = detectable_particles["charge"]
            B = 2.0

            cx = vx + np.sign(q) * py / (0.3 * B * np.abs(q))
            cy = vy - np.sign(q) * px / (0.3 * B * np.abs(q))
            R = pt / (B * 0.3 * np.abs(q))

            detectable_particles["d0"] = np.sqrt((cx) ** 2 + (cy) ** 2) - R

        if "track_particle_z0" in track_features:
            vx = detectable_particles["vx"]
            vy = detectable_particles["vy"]
            vz = detectable_particles["vz"]
            px = detectable_particles["px"]
            py = detectable_particles["py"]
            pz = detectable_particles["pz"]
            pt = detectable_particles["pt"]
            q = detectable_particles["charge"]
            B = 2.0

            cx = vx + np.sign(q) * py / (0.3 * B * np.abs(q))
            cy = vy - np.sign(q) * px / (0.3 * B * np.abs(q))
            R = pt / (B * 0.3 * np.abs(q))

            phi_v = np.arctan2(py, px)
            phi_c = np.sign(q) * np.pi / 2 + np.arctan2(cy, cx)

            phi_c = (phi_c + np.pi) % (2 * np.pi) - np.pi

            mask1 = (phi_c > 0) & (phi_c > 1) & (phi_v < 0)
            mask2 = (phi_c < 0) & (phi_c < -1) & (phi_v > 0)

            phi_c = phi_c.copy()
            phi_c[mask1] -= 2 * np.pi
            phi_c[mask2] += 2 * np.pi

            detectable_particles["z0"] = vz - R * np.abs(phi_c - phi_v) * pz / pt

        return detectable_particles

    def _build_single_csv(self, event, output_dir=None):
        # Trick to make all workers are using separate CPUs
        # https://stackoverflow.com/questions/15639779/why-does-multiprocessing-use-only-a-single-core-after-i-import-numpy
        os.sched_setaffinity(0, range(1000))

        # Check if file already exists
        if os.path.exists(
            os.path.join(
                output_dir, f"{self.event_prefix}event{event:09}-particles.csv"
            )
        ) and os.path.exists(
            os.path.join(output_dir, f"{self.event_prefix}event{event:09}-truth.csv")
        ):
            print(f"File for event number {event} already exists, skipping...")
            return

        result = self._read_event_dataframes(event)
        if result is None:
            return
        detectable_particles, truth = result

        truth.to_csv(
            os.path.join(
                output_dir, f"{self.event_prefix}event{int(event):09}-truth.csv"
            ),
            index=False,
        )
        detectable_particles.to_csv(
            os.path.join(
                output_dir, f"{self.event_prefix}event{int(event):09}-particles.csv"
            ),
            index=False,
        )
        self.log.debug(f"truth.csv and particles.csv made for event {event}")

        if self.log.getEffectiveLevel() == logging.DEBUG:
            print("\n*** Truth ***\n")
            print(truth)
            print(truth.dtypes)
            print("\n*** Particles ***\n")
            print(detectable_particles)
            print(detectable_particles.dtypes)
