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

        input_dir = self.config["input_dir"]
        self.raw_events = self.get_file_names(input_dir, filename_terms = ["truth", "measurements", "particles", "cells", "measurement-simhit-map"])
        
        if "number_events" in self.config:
            self.raw_events = self.raw_events[:self.config["number_events"]]
        
        # Very opinionated: We split the data by 80/10/10: train/val/test
        self.trainset, self.valset, self.testset = random_split(self.raw_events, 
                                                                [int(len(self.raw_events)*0.8),
                                                                 int(len(self.raw_events)*0.1),
                                                                 int(len(self.raw_events)*0.1)]
                                                                )
        self.get_detector()
        #self.get_module_lookup()

    def get_detector(self):
        # Let's get the detector
        self.detector, self.detector_dims = trackml_utils.load_detector(self.config["detector_path"])
        self.detector_dims["translations"] = trackml_utils.Detector_Translations(self.detector).get_translations()

    def get_module_lookup(self):
        # Let's get the module lookup
        self.module_lookup = self.detector.reset_index()[ ["index"] + self.config["module_columns"] ].rename(columns={"index": "module_index"})

    def _build_single_csv(self, event, output_dir=None):

        truth = pd.read_csv(event["truth"])
        particles = pd.read_csv(event["particles"])
        cells = pd.read_csv(event["cells"])
        measurements = pd.read_csv(event["measurements"])
        measurement_simhit_map = pd.read_csv(event["measurement-simhit-map"])
        event_id = event["event_id"]

        # Check if file already exists
        if os.path.exists(os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id)))) and os.path.exists(os.path.join(output_dir, "event{:09}-truth.csv".format(int(event_id)))):
            print(f"File {event_id} already exists, skipping...")
            return
        
        particles = self._process_particles(particles)
        
        if self.config["use_cell_information"]:
            assert len(cells) > 0
        
        if self.config["use_truth_hits"]:
            truth = self._process_true_hits(truth, cells)
        else:
            truth = self._process_measurements(measurements, truth, measurement_simhit_map, cells)
            
        
        # Add module_id and region_id
        #truth = truth.merge(self.module_lookup, on=self.config["module_columns"], how="left")
        truth = trackml_utils.add_region_labels(truth, self.config["region_labels"])
        
        # Add cell information
        if self.config["use_cell_information"]:
            truth = trackml_utils.add_cell_info(truth, cells, self.detector_dims)

        # Save to CSV
        truth.to_csv(os.path.join(output_dir, "event{:09}-truth.csv".format(int(event_id))), index=False)
        particles.to_csv(os.path.join(output_dir, "event{:09}-particles.csv".format(int(event_id))), index=False)
        
    def _process_measurements(self, measurements, truth, simhit_map, cells):
        # Add decoded geometry information
        measurements = measurements.merge(self.detector[["geometry_id", "volume_id", "layer_id", "module_id"]], on="geometry_id")
        
        # Add global positions
        measurements = self._measurements_add_global_pos(measurements)
        
        # Add cell information
        if self.config["use_cell_information"]:
            truth = trackml_utils.add_cell_info(truth, cells, self.detector_dims)
        
        # Add hit and particle id
        measurements["hit_id"] = measurements["measurement_id"].map(dict(zip(simhit_map.measurement_id, simhit_map.hit_id)))
        measurements["particle_id"] = measurements["hit_id"].map(dict(zip(truth.index, truth.particle_id)))
        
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
        
        return truth

    def _process_particles(self, particles):
        """
        Calculate the radius and pT of each particle
        """

        # Calculate the radius of the particle
        particles["radius"] = np.sqrt(particles["vx"]**2 + particles["vy"]**2)

        # Calculate the pT of the particle
        particles["pt"] = np.sqrt(particles["px"]**2 + particles["py"]**2)

        return particles

