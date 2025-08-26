import os
import logging
import pandas as pd
import numpy as np
import h5py
import re
import glob
from functools import partial
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from torch.utils.data import random_split
from typing import Dict, List, Tuple
import torch
import random

from ..data_reading_stage import EventReader


class ColliderMLReader(EventReader):
    def __init__(self, config):
        super().__init__(config)
        """
        Initialize ColliderMLReader for HDF5 files containing tracker hits and particles data.
        """

        # Set random seed if provided in config
        if "random_seed" in self.config:
            seed = self.config["random_seed"]
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            logging.info(f"Set random seed to {seed}")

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

        # Simplify truth-track construction: by default group only by particle id
        # (user can override with specific module columns in config)
        if "module_columns" not in self.config:
            self.config["module_columns"] = []

    def _build_all_pyg(self, dataset_name):
        """
        Build PyG graphs directly from HDF5 without CSVs.

        This overrides the base implementation to iterate over event IDs and
        construct graphs one event at a time.
        """
        stage_dir = os.path.join(self.config["stage_dir"], dataset_name)
        os.makedirs(stage_dir, exist_ok=True)

        if dataset_name == "trainset":
            dataset = self.trainset
        elif dataset_name == "valset":
            dataset = self.valset
        elif dataset_name == "testset":
            dataset = self.testset
        else:
            logging.warning(f"Unknown dataset name {dataset_name}")
            return

        if dataset is None:
            logging.warning(f"No dataset available for {dataset_name}")
            return

        events = list(dataset)

        max_workers = self.config.get("max_workers", 1)
        if max_workers != 1:
            process_map(
                partial(self._build_single_pyg_event_hdf5, output_dir=stage_dir),
                events,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Building {dataset_name} graphs (HDF5)",
            )
        else:
            for event in tqdm(events, desc=f"Building {dataset_name} graphs (HDF5)"):
                self._build_single_pyg_event_hdf5(event, output_dir=stage_dir)

    def _build_single_pyg_event_hdf5(self, event, output_dir=None):
        """
        Load a single event from HDF5 and construct a PyG graph.

        NOTE: Physics-specific feature selection/engineering should be added by the user.
        This scaffolding loads hits and particles, applies minimal transformations,
        and leverages the existing graph-building utilities from the base class.
        """
        # Ensure separate CPU affinity for multiprocessing
        os.sched_setaffinity(0, range(1000))

        event_id = int(event["event_id"]) if isinstance(event, dict) else int(event)

        graph_path = os.path.join(output_dir, f"{self.event_prefix}event{event_id}-graph.pyg")
        if os.path.exists(graph_path):
            logging.info(f"Graph {event_id} already exists, skipping...")
            return

        # Load per-event hits and particles from HDF5
        file_info = self.event_to_file_map.get(event_id)
        if file_info is None:
            logging.warning(f"No HDF5 files mapped for event {event_id}")
            return

        hits_df = self._read_hdf5_measurements(file_info["tracker_hits"], event_id)
        particles_df = self._read_hdf5_particles(file_info["particles"], event_id)

        if hits_df is None or len(hits_df) == 0:
            logging.warning(f"Empty hits for event {event_id}, skipping")
            return
        if particles_df is None or len(particles_df) == 0:
            logging.warning(f"Empty particles for event {event_id}, skipping")
            return

        # Minimal normalization for hits: ensure a sequential hit_id exists
        hits_df = hits_df.copy()
        if "hit_id" not in hits_df.columns:
            hits_df["hit_id"] = np.arange(len(hits_df), dtype=np.int64)

        # User-defined feature selection hook
        hits_df = self._select_hit_features(hits_df)
        particles_df = self._select_particle_features(particles_df)

        # Prefix columns to align with downstream expectations
        particles = self._add_column_name_prefix(particles_df, "particle")
        hits = self._add_column_name_prefix(hits_df, "hit")

        # Merge particles into hits (adds particle-based features to hits)
        hits, particles = self._merge_particles_to_hits(hits, particles)

        # Add hand-engineered features as configured (r, phi, eta, clusters, ...)
        hits = self._add_handengineered_features(hits)

        # Clean duplicates/noise according to base policy
        hits = self._clean_noise_duplicates(hits)

        # Build truth tracks (edges + per-edge features)
        tracks, track_features, hits = self._build_true_tracks(hits)
        if tracks.size == 0 or track_features == 0 or hits.size == 0:
            self.log.warning("Found issue in building true tracks... skipping event")
            return

        # Custom processing hook (user can override in config/subclass)
        hits, particles, tracks = self._custom_processing(hits, particles, tracks)

        # Assemble PyG graph and save
        graph = self._build_graph(hits, tracks, track_features, event_id)
        self._save_pyg_data(graph, output_dir, event_id)

    def _select_hit_features(self, hits_df: pd.DataFrame) -> pd.DataFrame:
        """
        Select hit features from the hits dataframe.
        """
        return hits_df

    def _select_particle_features(self, particles_df: pd.DataFrame) -> pd.DataFrame:
        """
        Select particle features from the particles dataframe.
        """

        # Add pt to particles
        particles_df["pt"] = np.sqrt(particles_df["px"] ** 2 + particles_df["py"] ** 2)

        # Add eta to particles
        particles_df["eta"] = np.arctanh(
            particles_df["pz"] / np.sqrt(particles_df["pt"] ** 2 + particles_df["pz"] ** 2)
        )

        particles_df["d0"] = np.sqrt(particles_df["vx"] ** 2 + particles_df["vy"] ** 2)
        particles_df["z0"] = particles_df["vz"]

        return particles_df

    def _discover_hdf5_files(self, input_dir: str) -> Dict[str, List[str]]:
        """
        Discover HDF5 files in the input directory and subdirectories.

        Expected naming patterns:
        - *.tracker_hits.events{start}-{end}.h5
        - *.particles.events{start}-{end}.h5

        Returns:
            Dictionary with 'tracker_hits' and 'particles' keys containing file lists
        """
        hdf5_files = {"tracker_hits": [], "particles": []}

        # Look for tracker hits files recursively
        tracker_pattern = os.path.join(input_dir, "**", "*tracker_hits*.h5")
        tracker_files = glob.glob(tracker_pattern, recursive=True)
        hdf5_files["tracker_hits"] = sorted(tracker_files)

        # Look for particles files recursively
        particles_pattern = os.path.join(input_dir, "**", "*particles*.h5")
        particles_files = glob.glob(particles_pattern, recursive=True)
        hdf5_files["particles"] = sorted(particles_files)

        logging.info(f"Found {len(tracker_files)} tracker hits files and {len(particles_files)} particles files")

        if not tracker_files:
            raise ValueError(f"No tracker hits HDF5 files found in {input_dir} or subdirectories")
        if not particles_files:
            raise ValueError(f"No particles HDF5 files found in {input_dir} or subdirectories")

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
