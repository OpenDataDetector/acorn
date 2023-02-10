import os
import logging
import pandas as pd
import numpy as np
from torch.utils.data import random_split

from ..data_reading_stage import EventReader
from . import trackml_utils

class ActsReader(EventReader):
    def __init__(self, config):
        super().__init__(config)
        """
        Here we initialize and load any attributes that are needed for the _build_single_csv function.
        """

        if "simhit_output_name" in config:
            self.simhit_output_name = config["simhit_output_name"]
        else:
            self.simhit_output_name = "truth"

        input_dir = self.config["input_dir"]
        self.raw_events = self.get_file_names(input_dir, filename_terms = [self.simhit_output_name, "measurements", "particles", "cells", "measurement-simhit-map"])

        assert type(self.config["data_split"]) == list 
        assert len(self.config["data_split"]) == 3
        
        num_events = sum(self.config["data_split"])
        assert num_events <= len(self.raw_events)

        self.trainset, self.valset, self.testset = random_split(self.raw_events[:num_events], self.config["data_split"])

        # Determine if we try to add cell information
        cell_features = ["cell_count", "cell_val", "leta", "lphi", "lx", "ly", "lz", "geta", "gphi"]
        self.use_cell_information = any([ feat in self.config["feature_sets"]["hit_features"] for feat in cell_features ])

        # Get detector
        self.get_detector()

    def get_detector(self):
        # Let's get the detector
        self.detector, self.detector_dims = trackml_utils.load_detector(self.config["detector_path"])
        self.detector_dims["translations"] = trackml_utils.Detector_Translations(self.detector).get_translations()

    def get_module_lookup(self):
        # Let's get the module lookup
        self.module_lookup = self.detector.reset_index()[ ["index"] + self.config["module_columns"] ].rename(columns={"index": "module_index"})

    def _build_single_csv(self, event, output_dir=None):

        # Check if file already exists
        event_id = event["event_id"]
        particles_file_exists = os.path.exists(os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id))))
        truth_file_exists = os.path.exists(os.path.join(output_dir, "event{:09}-{}.csv".format(int(event_id), self.simhit_output_name)))
        if particles_file_exists and truth_file_exists:
            logging.info(f"File {event_id} already exists, skipping...")
            return

        # Load CSV files
        truth = pd.read_csv(event[self.simhit_output_name])
        particles = pd.read_csv(event["particles"])
        cells = pd.read_csv(event["cells"])
        measurements = pd.read_csv(event["measurements"])
        measurement_simhit_map = pd.read_csv(event["measurement-simhit-map"])

        # Adjust column names so we can use trackml utils
        if self.use_cell_information:
            assert len(cells) > 0
            cells = cells.rename({"channel0" : "ch0", "channel1": "ch1"}, axis=1)
        
        # Process
        if self.config["use_truth_hits"]:
            truth = self._process_true_hits(truth, cells)
        else:
            truth = self._process_measurements(measurements, truth, measurement_simhit_map, cells)

        particles = self._process_particles(particles, truth)
        
        # Add module_id and region_id
        truth = trackml_utils.add_region_labels(truth, self.config["region_labels"])

        # Save to CSV
        truth.to_csv(os.path.join(output_dir, "event{:09}-truth.csv".format(int(event_id))), index=False)
        particles.to_csv(os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id))), index=False)
        
    def _process_measurements(self, measurements, truth, simhit_map, cells):
        # Add decoded geometry information
        measurements = measurements.merge(self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]], on="geometry_id")
        
        # Add global positions
        measurements = self._measurements_add_global_pos(measurements)
        
        # Add hit and particle id
        measurements["hit_id"] = measurements["measurement_id"].map(dict(zip(simhit_map.measurement_id, simhit_map.hit_id)))
        measurements["particle_id"] = measurements["hit_id"].map(dict(zip(truth.index, truth.particle_id)))

        # Add cell information
        if self.use_cell_information:
            measurements = trackml_utils.add_cell_info(measurements, cells, self.detector_dims)

        return measurements
        
        
    def _measurements_add_global_pos(self, measurements):
        global_pos = np.zeros((len(measurements.index), 3))
        
        for i, meas in enumerate(measurements.itertuples()):
            v, l, m = meas.volume_id, meas.layer_id, meas.module_id
            trans = self.detector_dims["translations"][v, l, m]
            rot = self.detector_dims["rotations"][v, l, m]

            x = np.array([meas.local0, meas.local1, 0.0])
            global_pos[i] = trans + (x @ rot.T)

        measurements[["x","y","z"]] = global_pos
        return measurements


    def _process_true_hits(self, truth, cells):
        # Add decoded geometry information
        truth = truth.merge(self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]], on="geometry_id")
        
        # Drop index axis as this has a different meaning in this context and confuses pandas
        truth = truth.drop("index", axis=1)
        
        # Rename to hits scheme
        truth = truth.rename(columns={"tx": "x", "ty": "y", "tz": "z", "tt": "t"})
        
        # Assign a hit id
        truth["hit_id"] = np.arange(len(truth))

        # Add cell information
        if self.use_cell_information:
            truth = truth[ truth["hit_id"].isin(np.unique(cells.hit_id)) ]
            truth = trackml_utils.add_cell_info(truth, cells, self.detector_dims)
        
        return truth

    def _process_particles(self, particles, hits):
        """
        Calculate the radius and pT of each particle
        """

        # Calculate the radius of the particle
        particles["radius"] = np.sqrt(particles["vx"]**2 + particles["vy"]**2)

        # Calculate the pT of the particle
        particles["pt"] = np.sqrt(particles["px"]**2 + particles["py"]**2)

        # Calculate the eta of the particle
        particles["particle_eta"] = np.arctanh(particles["pz"] / np.sqrt(particles["pt"]**2 + particles["pz"]**2))

        # Add nhits information
        particles["nhits"] = particles["particle_id"].map(hits.groupby("particle_id").size()).fillna(0).astype(int)

        return particles

