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
import logging
from itertools import chain, product, combinations

import pandas as pd
import numpy as np
from torch.utils.data import random_split

from ..data_reading_stage import EventReader
from . import trackml_utils
from . import acts_utils


class ActsReader(EventReader):
    """
    This is a reader for the ACTS CSV format (see https://github.com/acts-project/acts). The CSV format comes usually in files like:
    * Truth particle information:               event000000000-particles_inital.csv / event000000000-particles.csv
    * Truth hit information:                    event000000000-hits.csv / event000000000-truth.csv
    * Surface local measurements:               event000000000-measurments.csv
    * Clusters associated with measurements     event000000000-cells.csv
    * Mapping between hits and measurements     event000000000-measurement-simhit-map.csv

    It currently has the following options:
    * Use either truth or measurement data for graph building [option `use_truth_hits`]
    * Add cluster information (implicitly by adding allowed values to `hit_features`)
    * Configurable readout window which is applied to truth time information [option `readout_window`]
    * Loop protection: How to handle looping particles. See code for details [option `loop_protection`]
    * Hit-index based track building [option `hit_index_based_track_building`]
    * Particle momentum threshold to assign noise to hits [option `noise_momentum_threshold`]
    """

    def __init__(self, config):
        super().__init__(config)
        """
        Here we initialize and load any attributes that are needed for the _build_single_csv function.
        """

        # ACTS allows to configure this, thus it can in vary
        self.simhit_stem = config["simhit_stem"] if "simhit_stem" in config else "truth"

        # This allows to either read only the primary particles from event enerator
        # (usualle 'particles') or all from the simulation (usually 'particles_inital')
        self.particles_stem = (
            config["particle_stem"]
            if "particle_stem" in config
            else "particles_initial"
        )

        # Determine if we try to add cell information
        self.cell_features = [
            "cell_count",
            "cell_val",
            "leta",
            "lphi",
            "lx",
            "ly",
            "lz",
            "geta",
            "gphi",
        ]

        self.use_cell_information = any(
            [
                feat in self.config["feature_sets"]["hit_features"]
                for feat in self.cell_features
            ]
        )

        # Import files
        input_dir = self.config["input_dir"]
        files = [
            self.simhit_stem,
            "measurements",
            self.particles_stem,
            "measurement-simhit-map",
        ]

        if self.use_cell_information:
            files.append("cells")

        self.raw_events = self.get_file_names(input_dir, filename_terms=files)

        assert type(self.config["data_split"]) == list
        assert len(self.config["data_split"]) == 3

        num_events = sum(self.config["data_split"])
        assert num_events <= len(self.raw_events)

        self.trainset, self.valset, self.testset = random_split(
            self.raw_events[:num_events], self.config["data_split"]
        )

        # Let's get the detector
        self.detector, self.detector_dims = trackml_utils.load_detector(
            self.config["detector_path"]
        )

        # Extract translation information additionally
        self.detector_dims["translations"] = np.zeros(
            (*trackml_utils.determine_array_size(self.detector), 3)
        )

        for i, r in self.detector.iterrows():
            v, l, m = tuple(map(int, (r.volume_id, r.layer_id, r.module_id)))
            self.detector_dims["translations"][v, l, m] = np.array(
                [r.cx.item(), r.cy.item(), r.cz.item()]
            )

        # Do we have a readout window?
        if "readout_window" in self.config:
            assert type(self.config["readout_window"]) == list
            assert len(self.config["readout_window"]) == 2
            assert all([type(v) == float for v in self.config["readout_window"]])
            assert self.config["readout_window"][0] < self.config["readout_window"][1]

        # Handle loop protection
        if "loop_protection" in self.config:
            assert self.config["loop_protection"]["mode"] in [
                "remove",
                "noise",
                "pseudo",
            ]
            if "min_track_extent" in self.config["loop_protection"]:
                assert self.config["loop_protection"]["min_track_extent"] >= 0
            else:
                self.config["loop_protection"] = None

        # We cannot use both true hits and cell information
        if self.use_cell_information and self.config["use_truth_hits"]:
            raise RuntimeError("Cannot use both true hits and cell information")

        # If we use custom track building
        self.custom_track_building = (
            "hit_index_based_track_building" in self.config
            and self.config["hit_index_based_track_building"] == True
        )

        if not self.custom_track_building:
            logging.warning(
                "Use radius-based track building. To use more robust hit-index "
                "based track building, set `hit_index_based_track_building: True`"
            )

        self.dtypes_dict = {
            "geometry_id": np.uint64,
            "particle_id": np.uint64,
        }

        if "noise_momentum_threshold" in config:
            self.noise_momentum_threshold = config["noise_momentum_threshold"]
        else:
            self.noise_momentum_threshold = 0.0
        assert self.noise_momentum_threshold >= 0.0

    def _build_single_csv(self, event, output_dir=None):
        event_id = event["event_id"]
        particles_file_exists = os.path.exists(
            os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id)))
        )
        truth_file_exists = os.path.exists(
            os.path.join(
                output_dir, "event{:09}-{}.csv".format(int(event_id), self.simhit_stem)
            )
        )
        if particles_file_exists and truth_file_exists:
            logging.warning(f"File {event_id} already exists, skipping...")
            return

        # Load truth
        truth = pd.read_csv(event[self.simhit_stem], dtype=self.dtypes_dict).rename(
            columns={"index": "hit_index"}
        )

        # Assign hit_id, so we don't need to care about the index.
        # Note this is not the hit_index, which is the the index of the hit inside the track
        truth["hit_id"] = np.arange(len(truth))

        # Apply readout window
        if "readout_window" in self.config:
            truth = truth[truth.tt.between(*self.config["readout_window"])].reset_index(
                drop=True
            )

        # Load particles
        particles = pd.read_csv(event[self.particles_stem], dtype=self.dtypes_dict)

        # Noise momentum threshold
        above_threshold = (
            np.sqrt(particles.px**2 + particles.py**2 + particles.pz**2)
            > self.noise_momentum_threshold
        )
        particles = particles[above_threshold].copy()

        # Do loop protection condionally
        if "loop_protection" in self.config:
            truth, particles = acts_utils.loop_protection(
                truth,
                particles,
                mode=self.config["loop_protection"]["mode"],
                min_track_extent=self.config["loop_protection"]["min_track_extent"],
            )

        # Remove particles with not associated hits
        particles = particles[
            particles.particle_id.isin(truth.particle_id)
        ].reset_index(drop=True)

        # Assign particle id 0 if there are missing particle-ids
        intersection_mask = truth.particle_id.isin(particles.particle_id)
        if not all(intersection_mask):
            logging.info("Missing particle IDs, assign particle_id=0")
            truth.loc[~intersection_mask, "particle_id"] = 0

        if len(particles) + int(0 in truth.particle_id.array) != len(
            truth.particle_id.unique()
        ):
            logging.warning(
                f"Inconsistency for {event_id}: {len(particles) + int(0 in truth.particle_id.array)} particles, but {len(truth.particle_id.unique())} particle-IDs in hits"
            )

        # Load & Process data
        truth = self._make_truth(event, truth)
        particles = self._make_particles(particles, truth)

        # Check for NaN
        assert not pd.isnull(particles).any().any()
        assert not pd.isnull(truth).any().any()
        assert len(particles) == len(particles.particle_id.unique())

        # Save to CSV
        truth.to_csv(
            os.path.join(output_dir, "event{:09}-truth.csv".format(int(event_id))),
            index=False,
        )
        particles.to_csv(
            os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id))),
            index=False,
        )

    def _make_truth(self, event, simhits):
        """
        Extract hit information based on configuration (true hits, cell information, ...)
        """

        # Add geometry information
        simhits = simhits.merge(
            self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]],
            on="geometry_id",
        )

        # Process hits
        if self.config["use_truth_hits"]:
            truth = simhits.rename(columns={"tx": "x", "ty": "y", "tz": "z"})
        else:
            measurements = pd.read_csv(event["measurements"])
            measurement_simhit_map = pd.read_csv(event["measurement-simhit-map"])

            truth = self._process_measurements(
                simhits, measurements, measurement_simhit_map
            )
            truth = truth.drop(columns=["tx", "ty", "tz"])

        # Add cluster information
        if self.use_cell_information:
            cells = pd.read_csv(event["cells"])
            cells = cells.rename({"channel0": "ch0", "channel1": "ch1"}, axis=1)
            assert len(cells) > 0

            truth = truth[truth.measurement_id.isin(np.unique(cells.hit_id))]

            # Prepare measurment df for the trackml cell info function
            measurements = measurements.merge(
                self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]],
                on="geometry_id",
            ).rename(columns={"measurement_id": "hit_id"})

            meas_with_cells = trackml_utils.add_cell_info(
                measurements, cells, self.detector_dims
            ).rename(columns={"hit_id": "measurement_id"})

            # merge cell information on hits
            truth = truth.merge(
                meas_with_cells[["measurement_id"] + self.cell_features],
                on="measurement_id",
            )

        # Add module_id and region_id
        truth = trackml_utils.add_region_labels(truth, self.config["region_labels"])

        return truth

    def _make_particles(self, particles, truth):
        """
        Calculate addtional information per particle
        """

        # Add nhits information
        particles["nhits"] = (
            particles["particle_id"]
            .map(truth.groupby("particle_id").size())
            .fillna(0)
            .astype(int)
        )

        # Remove particles with 0 hits
        particles = particles[particles.nhits > 0].copy()

        # only apply the following to valid particles
        is_valid = particles.particle_type != 0

        # Calculate the pT of the particle
        particles["pt"] = np.where(
            is_valid, np.hypot(particles["px"], particles["py"]), 0.0
        )

        # Remove particles 0 momentum if there are any (keep invalid particle ids as they might be pseudo particles)
        particles["p"] = np.where(
            is_valid, np.hypot(particles["pt"], particles["pz"]), 0.0
        )
        particles = particles[(particles["p"] > 0.0) | np.logical_not(is_valid)]

        # Calculate the eta of the particle
        particles["particle_eta"] = np.where(
            is_valid,
            np.arctanh(
                particles["pz"] / np.sqrt(particles["pt"] ** 2 + particles["pz"] ** 2)
            ),
            0.0,
        )

        # Calculate the radius of the particle
        particles["radius"] = np.hypot(particles["vx"], particles["vy"])

        return particles

    def _process_measurements(self, simhits, measurements, simhit_meas_map):
        """
        Create the hit information from the digitized measurements provided by ACTS
        """

        # Small helper class that returns -1 on missing values (allows to filter out hits without measurement, but does not convert the column to float as it would be done with default NAN behaviour)
        class MyDict(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

            def __missing__(self, key):
                return -1

        # Map measurment ids to simhits, and remove hits without measurment
        simhit_meas_dict = MyDict(
            zip(simhit_meas_map.hit_id, simhit_meas_map.measurement_id)
        )
        simhits["measurement_id"] = simhits.hit_id.map(simhit_meas_dict)
        simhits = simhits[simhits.measurement_id != -1].reset_index(drop=True)

        # Add local coordinates to simhits
        simhits["local0"] = simhits.measurement_id.map(
            dict(zip(measurements.measurement_id, measurements.local0))
        )
        simhits["local1"] = simhits.measurement_id.map(
            dict(zip(measurements.measurement_id, measurements.local1))
        )

        # Compute global positions from local coordinates
        simhits = self._add_measurements_global_pos(simhits)

        return simhits

    def _add_measurements_global_pos(self, hits):
        """
        As the measurements are given in 2D surface-local coordinates, transform them to the global detector frame
        """
        global_pos = np.zeros((len(hits.index), 3))

        for i, meas in enumerate(hits.itertuples()):
            v, l, m = meas.volume_id, meas.layer_id, meas.module_id
            trans = self.detector_dims["translations"][v, l, m]
            rot = self.detector_dims["rotations"][v, l, m]

            x = np.array([meas.local0, meas.local1, 0.0])
            global_pos[i] = trans + (x @ rot.T)

        hits[["x", "y", "z"]] = global_pos
        return hits

    def _build_true_tracks(self, hits):
        """
        This is a customized track building method that should overwrite the provided one by the framework.
        The key difference is that the tracks are built using the hit_index and not the radius, which
        should improve robustness for looping particles
        """

        if not self.custom_track_building:
            return super()._build_true_tracks(hits)

        required_cols = [
            "particle_id",
            "hit_id",
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            "hit_index",
        ]
        assert all(
            col in hits.columns for col in required_cols
        ), "Need to add (particle_id, hit_id), (x,y,z) and (vx,vy,vz) features to hits dataframe in custom EventReader class"

        signal = hits[(hits.particle_id != 0)]
        signal = signal.sort_values("hit_index").reset_index(drop=False)

        # Group by particle ID
        if "module_columns" not in self.config or self.config["module_columns"] is None:
            module_columns = [
                "volume_id",
                "layer_id",
                "module_id",
            ]
        else:
            module_columns = self.config["module_columns"]

        signal_index_list = (
            signal.groupby(
                ["particle_id"] + module_columns,
                sort=False,
            )["index"]
            .agg(lambda x: list(x))
            .groupby(level=0)
            .agg(lambda x: list(x))
        )

        track_index_edges = []
        for row in signal_index_list.values:
            for i, j in zip(row[:-1], row[1:]):
                track_index_edges.extend(list(product(i, j)))

        track_index_edges = np.array(track_index_edges).T
        track_edges = hits.hit_id.values[track_index_edges]

        assert (
            hits[hits.hit_id.isin(track_edges.flatten())].particle_id == 0
        ).sum() == 0, "There are hits in the track edges that are noise"

        track_features = self._get_track_features(hits, track_index_edges, track_edges)

        # Remap
        track_edges, track_features, hits = self.remap_edges(
            track_edges, track_features, hits
        )

        return track_edges, track_features, hits
