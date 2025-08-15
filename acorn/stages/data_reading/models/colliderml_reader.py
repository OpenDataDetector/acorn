import os
import logging
import pandas as pd
import numpy as np
import h5py
import re
import glob
from torch.utils.data import random_split
from typing import Dict, List, Tuple

from ..data_reading_stage import EventReader
from . import trackml_utils


class ColliderMLReader(EventReader):
    def __init__(self, config):
        super().__init__(config)
        """
        Initialize ColliderMLReader for HDF5 files containing tracker hits and particles data.
        """

        if self.config.get("skip_csv_conversion"):
            return

        # Discover HDF5 files and build event mapping
        input_dir = self.config["input_dir"]
        self.hdf5_files = self._discover_hdf5_files(input_dir)
        self.event_to_file_map = self._build_event_file_mapping(self.hdf5_files)

        # Build raw events list from available event IDs
        all_event_ids = sorted(self.event_to_file_map.keys())
        self.raw_events = [{"event_id": str(event_id)} for event_id in all_event_ids]

        # Split events into train/val/test
        if "data_split" in self.config:
            assert isinstance(self.config["data_split"], list)
        assert len(self.config["data_split"]) == 3

        num_events = sum(self.config["data_split"])
        if num_events > len(self.raw_events):
            logging.warning(f"Requested {num_events} events but only {len(self.raw_events)} available")
            num_events = len(self.raw_events)

            self.trainset, self.valset, self.testset = random_split(
                self.raw_events[:num_events], self.config["data_split"]
            )
        else:
            # Default split 80/10/10
            self.trainset, self.valset, self.testset = random_split(
                self.raw_events,
                [
                    int(len(self.raw_events) * 0.8),
                    int(len(self.raw_events) * 0.1),
                    len(self.raw_events) - int(len(self.raw_events) * 0.8) - int(len(self.raw_events) * 0.1),
                ],
            )

        # Load detector information if available
        if "detector_path" in self.config:
            self.detector, self.detector_dims = trackml_utils.load_detector(self.config["detector_path"])
        else:
            self.detector = None
            self.detector_dims = None
            logging.warning("No detector configuration provided - geometry info will be limited")

    def _discover_hdf5_files(self, input_dir: str) -> Dict[str, List[str]]:
        """
        Discover HDF5 files in the input directory.

        Expected naming patterns:
        - *.tracker_hits.events{start}-{end}.h5
        - *.particles.events{start}-{end}.h5

        Returns:
            Dictionary with 'tracker_hits' and 'particles' keys containing file lists
        """
        hdf5_files = {"tracker_hits": [], "particles": []}

        # Look for tracker hits files
        tracker_pattern = os.path.join(input_dir, "*tracker_hits*.h5")
        tracker_files = glob.glob(tracker_pattern)
        hdf5_files["tracker_hits"] = sorted(tracker_files)

        # Look for particles files
        particles_pattern = os.path.join(input_dir, "*particles*.h5")
        particles_files = glob.glob(particles_pattern)
        hdf5_files["particles"] = sorted(particles_files)

        logging.info(f"Found {len(tracker_files)} tracker hits files and {len(particles_files)} particles files")

        if not tracker_files:
            raise ValueError(f"No tracker hits HDF5 files found in {input_dir}")
        if not particles_files:
            raise ValueError(f"No particles HDF5 files found in {input_dir}")

        return hdf5_files

    def _parse_event_range(self, filename: str) -> Tuple[int, int]:
        """
        Parse event range from filename.

        Expected format: *.events{start}-{end}.h5

        Args:
            filename: HDF5 filename

        Returns:
            Tuple of (start_event, end_event)
        """
        match = re.search(r"events(\d+)-(\d+)\.h5", filename)
        if match:
            start_event = int(match.group(1))
            end_event = int(match.group(2))
            return start_event, end_event
        else:
            raise ValueError(f"Could not parse event range from filename: {filename}")

    def _build_event_file_mapping(self, hdf5_files: Dict[str, List[str]]) -> Dict[int, Dict[str, str]]:
        """
        Build mapping from event ID to containing HDF5 files.

        Args:
            hdf5_files: Dictionary of HDF5 file lists

        Returns:
            Dictionary mapping event_id -> {'tracker_hits': filepath, 'particles': filepath}
        """
        event_map = {}

        # Map tracker hits files
        for tracker_file in hdf5_files["tracker_hits"]:
            start_event, end_event = self._parse_event_range(tracker_file)
            for event_id in range(start_event, end_event + 1):
                if event_id not in event_map:
                    event_map[event_id] = {}
                event_map[event_id]["tracker_hits"] = tracker_file

        # Map particles files
        for particles_file in hdf5_files["particles"]:
            start_event, end_event = self._parse_event_range(particles_file)
            for event_id in range(start_event, end_event + 1):
                if event_id not in event_map:
                    event_map[event_id] = {}
                event_map[event_id]["particles"] = particles_file

        # Filter to events that have both tracker hits and particles
        complete_events = {
            event_id: files for event_id, files in event_map.items() if "tracker_hits" in files and "particles" in files
        }

        logging.info(f"Found {len(complete_events)} events with both tracker hits and particles data")
        return complete_events

    def _build_single_csv(self, event, output_dir=None):
        """
        Read HDF5 data for a single event and convert to CSV format.
        """
        event_id = int(event["event_id"])

        # Check if files already exist
        particles_csv = os.path.join(output_dir, f"event{event_id:09d}-particles.csv")
        truth_csv = os.path.join(output_dir, f"event{event_id:09d}-truth.csv")

        if os.path.exists(particles_csv) and os.path.exists(truth_csv):
            logging.info(f"Event {event_id} CSV files already exist, skipping...")
            return

        # Get HDF5 file paths for this event
        file_info = self.event_to_file_map[event_id]
        tracker_hits_file = file_info["tracker_hits"]
        particles_file = file_info["particles"]

        # Read measurements data from HDF5
        measurements = self._read_hdf5_measurements(tracker_hits_file, event_id)
        if measurements is None or len(measurements) == 0:
            logging.warning(f"No measurements found for event {event_id}")
            return

        # Read particles data from HDF5
        particles = self._read_hdf5_particles(particles_file, event_id)
        if particles is None or len(particles) == 0:
            logging.warning(f"No particles found for event {event_id}")
            return

        # Process measurements to truth format
        truth = self._process_measurements_to_truth(measurements)

        # Process particles to standard format
        particles = self._process_particles_to_csv(particles)

        # Add geometry/detector information if available
        if self.detector is not None and "region_labels" in self.config:
            truth = trackml_utils.add_region_labels(truth, self.config["region_labels"])

        # Save to CSV
        truth.to_csv(truth_csv, index=False)
        particles.to_csv(particles_csv, index=False)

        logging.debug(f"Saved event {event_id}: {len(truth)} hits, {len(particles)} particles")

    def _read_hdf5_measurements(self, filepath: str, event_id: int) -> pd.DataFrame:
        """
        Read measurements data for a specific event from HDF5 file.

        Args:
            filepath: Path to HDF5 file containing tracker hits
            event_id: Event ID to read

        Returns:
            DataFrame with measurements data
        """
        try:
            with h5py.File(filepath, "r") as f:
                event_group = f[f"events/event_{event_id}"]
                measurements_data = event_group["measurements"][:]

                # Convert structured array to DataFrame
                measurements_df = pd.DataFrame(measurements_data)
                return measurements_df

        except KeyError:
            logging.warning(f"Event {event_id} not found in {filepath}")
            return None
        except Exception as e:
            logging.error(f"Error reading measurements for event {event_id} from {filepath}: {e}")
            return None

    def _read_hdf5_particles(self, filepath: str, event_id: int) -> pd.DataFrame:
        """
        Read particles data for a specific event from HDF5 file.

        Args:
            filepath: Path to HDF5 file containing particles
            event_id: Event ID to read

        Returns:
            DataFrame with particles data
        """
        try:
            with h5py.File(filepath, "r") as f:
                event_group = f[f"events/event_{event_id}"]
                particles_data = event_group["particles"][:]

                # Convert structured array to DataFrame
                particles_df = pd.DataFrame(particles_data)
                return particles_df

        except KeyError:
            logging.warning(f"Event {event_id} not found in {filepath}")
            return None
        except Exception as e:
            logging.error(f"Error reading particles for event {event_id} from {filepath}: {e}")
            return None

    def _process_measurements_to_truth(self, measurements: pd.DataFrame) -> pd.DataFrame:
        """
        Process measurements DataFrame to truth CSV format.

        Args:
            measurements: Raw measurements DataFrame from HDF5

        Returns:
            Processed DataFrame in truth CSV format
        """
        truth = measurements.copy()

        # Add hit_id (sequential within event)
        truth["hit_id"] = range(len(truth))

        # Column mapping from HDF5 to CSV format:
        # Most columns are already in correct format, just ensure naming consistency

        # Ensure required columns exist
        required_cols = ["x", "y", "z", "particle_id"]
        missing_cols = [col for col in required_cols if col not in truth.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in measurements: {missing_cols}")

        # Add detector information and derived geometric features
        truth = self._add_detector_info(truth)

        # Add module ID information
        truth = self._add_module_id(truth)

        return truth

    def _process_particles_to_csv(self, particles: pd.DataFrame) -> pd.DataFrame:
        """
        Process particles DataFrame to particles CSV format.

        Args:
            particles: Raw particles DataFrame from HDF5

        Returns:
            Processed DataFrame in particles CSV format
        """
        particles_csv = particles.copy()

        # Column mapping from HDF5 to CSV format
        column_mapping = {
            "particle_id": "id",  # Standard naming for particles CSV
            "num_tracker_hits": "nhits",  # Standard naming
        }

        particles_csv = particles_csv.rename(columns=column_mapping)

        # Calculate derived features if not present
        if "pt" not in particles_csv.columns and all(col in particles_csv.columns for col in ["px", "py"]):
            particles_csv["pt"] = np.sqrt(particles_csv["px"] ** 2 + particles_csv["py"] ** 2)

        if "radius" not in particles_csv.columns and all(col in particles_csv.columns for col in ["vx", "vy"]):
            particles_csv["radius"] = np.sqrt(particles_csv["vx"] ** 2 + particles_csv["vy"] ** 2)

        # Calculate eta if not present
        if "eta" not in particles_csv.columns and all(col in particles_csv.columns for col in ["px", "py", "pz"]):
            pt = np.sqrt(particles_csv["px"] ** 2 + particles_csv["py"] ** 2)
            particles_csv["eta"] = np.arctanh(particles_csv["pz"] / np.sqrt(pt**2 + particles_csv["pz"] ** 2))

        return particles_csv

    def _add_detector_info(self, truth: pd.DataFrame) -> pd.DataFrame:
        """
        Add detector information and geometry features if missing.

        Args:
            truth: Truth DataFrame with measurements data

        Returns:
            Enhanced DataFrame with detector information
        """
        truth = truth.copy()

        # Add detector type mapping (reverse of convert_digihits.py mapping)
        if "detector" in truth.columns and "hardware" not in truth.columns:
            detector_type_mapping = {
                0: "PIXEL",  # PixelBarrelReadout
                1: "PIXEL",  # PixelEndcapReadout
                2: "STRIP",  # ShortStripBarrelReadout
                3: "STRIP",  # ShortStripEndcapReadout
                4: "STRIP",  # LongStripBarrelReadout
                5: "STRIP",  # LongStripEndcapReadout
            }
            truth["hardware"] = truth["detector"].map(detector_type_mapping)

        # Add barrel/endcap information if missing
        if "detector" in truth.columns and "barrel_endcap" not in truth.columns:
            barrel_endcap_mapping = {
                0: "barrel",  # PixelBarrelReadout
                1: "endcap",  # PixelEndcapReadout
                2: "barrel",  # ShortStripBarrelReadout
                3: "endcap",  # ShortStripEndcapReadout
                4: "barrel",  # LongStripBarrelReadout
                5: "endcap",  # LongStripEndcapReadout
            }
            truth["barrel_endcap"] = truth["detector"].map(barrel_endcap_mapping)

        # Add layer information based on detector type if missing
        if "detector" in truth.columns and "layer_disk" not in truth.columns:
            # This is a simple heuristic - in practice would need detector configuration
            layer_mapping = {
                0: 0,  # Pixel barrel layer 0
                1: 0,  # Pixel endcap disk 0
                2: 1,  # Strip barrel layer 1
                3: 1,  # Strip endcap disk 1
                4: 2,  # Strip barrel layer 2
                5: 2,  # Strip endcap disk 2
            }
            truth["layer_disk"] = truth["detector"].map(layer_mapping)

        # Calculate derived geometric features if coordinates exist
        if all(col in truth.columns for col in ["x", "y"]) and "r" not in truth.columns:
            truth["r"] = np.sqrt(truth["x"] ** 2 + truth["y"] ** 2)

        if all(col in truth.columns for col in ["x", "y"]) and "phi" not in truth.columns:
            truth["phi"] = np.arctan2(truth["y"], truth["x"])

        if all(col in truth.columns for col in ["x", "y", "z"]) and "eta" not in truth.columns:
            r = np.sqrt(truth["x"] ** 2 + truth["y"] ** 2)
            theta = np.arctan2(r, truth["z"])
            truth["eta"] = -np.log(np.tan(theta / 2.0))

        return truth

    def _add_module_id(self, truth: pd.DataFrame) -> pd.DataFrame:
        """
        Add module ID information if detector configuration is available.

        Args:
            truth: Truth DataFrame

        Returns:
            DataFrame with module information added
        """
        if self.detector is None:
            # Create a simple module ID based on detector type and spatial binning
            if "detector" in truth.columns and "phi" in truth.columns and "eta" in truth.columns:
                # Simple spatial binning for module ID
                phi_bins = pd.cut(truth["phi"], bins=20, labels=False)
                eta_bins = pd.cut(truth["eta"], bins=10, labels=False)
                truth["module_id"] = truth["detector"] * 1000 + phi_bins * 10 + eta_bins
            return truth

        # If detector configuration is available, use more sophisticated mapping
        # This would require implementing detector geometry lookup
        # For now, use the simple approach above
        return self._add_module_id_simple(truth)

    def _add_module_id_simple(self, truth: pd.DataFrame) -> pd.DataFrame:
        """Simple module ID assignment based on spatial binning."""
        if all(col in truth.columns for col in ["detector", "phi", "eta"]):
            phi_bins = pd.cut(truth["phi"], bins=20, labels=False, include_lowest=True)
            eta_bins = pd.cut(truth["eta"], bins=10, labels=False, include_lowest=True)
            truth["module_id"] = (
                truth["detector"] * 1000 + phi_bins.fillna(0).astype(int) * 10 + eta_bins.fillna(0).astype(int)
            )
        return truth
