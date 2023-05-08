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
import pandas as pd
import numpy as np
from torch.utils.data import random_split

from ..data_reading_stage import EventReader
from . import trackml_utils
from . import acts_utils


class ActsReader(EventReader):
    def __init__(self, config):
        super().__init__(config)
        """
        Here we initialize and load any attributes that are needed for the _build_single_csv function.
        """

        # ACTS allows to configure this, thus it can in vary
        self.simhit_stem = config["simhit_stem"] if "simhit_stem" in config else "truth"

        # This allows to either read only the primary particles from event enerator (usualle 'particles') or all from the simulation (usually 'particles_inital')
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
            "particles",
            "measurement-simhit-map",
        ]

        if self.use_cell_information:
            files.append("cells")

        self.raw_events = self.get_file_names(input_dir, filename_terms=files)

        assert type(self.config["data_split"]) == list
        assert len(self.config["data_split"]) == 3

        num_events = sum(self.config["data_split"])
        print(self.raw_events)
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

        # Do we apply loop protection?
        self.loop_protection = config["loop_protection"]

        # We cannot use both true hits and cell information
        if self.use_cell_information and self.config["use_truth_hits"]:
            raise RuntimeError("Cannot use both true hits and cell information")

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
            logging.warn(f"File {event_id} already exists, skipping...")
            return

        # Load CSV files
        simhits = pd.read_csv(event[self.simhit_stem]).rename(
            columns={"index": "hit_index"}
        )
        particles = pd.read_csv(event["particles"])

        if self.config["use_truth_hits"]:
            measurements, measurement_simhit_map = None, None
        else:
            measurements = pd.read_csv(event["measurements"])
            measurement_simhit_map = pd.read_csv(event["measurement-simhit-map"])

        if self.use_cell_information:
            # Adjust column names so we can use trackml utils
            cells = pd.read_csv(event["cells"])
            cells = cells.rename({"channel0": "ch0", "channel1": "ch1"}, axis=1)
            assert len(cells) > 0
        else:
            cells = None

        # Process loaded data
        truth = self._process_truth(
            simhits, measurements, measurement_simhit_map, cells
        )
        particles = self._process_particles(particles, truth)

        # Check for NaN
        assert not pd.isnull(particles).any().any()
        assert not pd.isnull(truth).any().any()

        # Save to CSV
        truth.to_csv(
            os.path.join(output_dir, "event{:09}-truth.csv".format(int(event_id))),
            index=False,
        )
        particles.to_csv(
            os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id))),
            index=False,
        )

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

    def _loop_protection(self, hits):
        """
        This function tries to handle looping particles. It finds the hit with
        the maximum radius and removes the subsequent hits. Here the assumption is
        that due to energy loss the global maximum of r is also the first maximum.
        TODO: make it configurable, if the hits should be removed or
        assigned to particle_id 0 (=noise)
        """

        def f(df):
            peak = np.argmax(np.hypot(df.x, df.y))
            max_index = df.iloc[peak, :]["hit_index"]
            return df[df["hit_index"] <= max_index]

        return hits.groupby("particle_id").apply(f).reset_index(drop=True)

    def _process_truth(
        self, simhits, measurements=None, measurement_simhit_map=None, cells=None
    ):
        """
        Extract hit information based on configuration (true hits, cell information, ...)
        """
        # Assign hit_id, so we don't need to care about the index. Note this is not the hit_index, which is the the index of the hit inside the track
        simhits["hit_id"] = np.arange(len(simhits))

        # Do loop protection condionally
        if self.loop_protection:
            simhits = acts_utils.loop_protection(simhits)

        # Add geometry information
        simhits = simhits.merge(
            self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]],
            on="geometry_id",
        )

        # Process hits
        if measurements is None or measurement_simhit_map is None:
            truth = simhits.rename(columns={"tx": "x", "ty": "y", "tz": "z", "tt": "t"})
        else:
            truth = self._process_measurements(
                simhits, measurements, measurement_simhit_map
            )
            truth = truth.drop(columns=["tx", "ty", "tz", "tt"])

        # Add cluster information
        if not cells is None:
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

    def _process_particles(self, particles, truth):
        """
        Calculate addtional information per particle
        """

        # Remove particles with not associated hits
        particles = particles[particles.particle_id.isin(np.unique(truth.particle_id))]

        # Calculate the pT of the particle
        particles["pt"] = np.hypot(particles["px"], particles["py"])

        # Remove particles 0 momentum if there are any
        particles["p"] = np.hypot(particles["pt"], particles["pz"])
        particles = particles[particles["p"] > 0.0]

        # Calculate the eta of the particle
        particles["particle_eta"] = np.arctanh(
            particles["pz"] / np.sqrt(particles["pt"] ** 2 + particles["pz"] ** 2)
        )

        # Add nhits information
        particles["nhits"] = (
            particles["particle_id"]
            .map(truth.groupby("particle_id").size())
            .fillna(0)
            .astype(int)
        )

        # Calculate the radius of the particle
        particles["radius"] = np.hypot(particles["vx"], particles["vy"])

        return particles
