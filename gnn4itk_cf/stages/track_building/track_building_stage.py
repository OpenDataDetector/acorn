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

"""
This class represents the entire logic of the graph construction stage. In particular, it
1. Loads events from the Athena-dumped csv files
2. Processes them into PyG Data objects with the specificied structure (see docs)
3. Runs the training of the metric learning or module map
4. Can run inference to build graphs
5. Can run evaluation to plot/print the performance of the graph construction

TODO: Update structure with the latest Gravnet base class
"""

import os
import logging

from torch_geometric.data import Dataset
import torch
import pandas as pd
from tqdm import tqdm

from gnn4itk_cf.utils import (
    run_data_tests,
    load_datafiles_in_dir,
    handle_hard_cuts,
    handle_weighting,
)
from . import utils


class TrackBuildingStage:
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        self.dataset_class = GraphDataset

        # Logging config
        self.log=logging.getLogger('TrackBuilding')
        log_level = hparams["log_level"].upper() if "log_level" in hparams else 'WARNING'

        if log_level=='WARNING':
            self.log.setLevel(logging.WARNING)
        elif log_level=='INFO':
            self.log.setLevel(logging.INFO)
        elif log_level=='DEBUG':
            self.log.setLevel(logging.DEBUG)
        else:
            raise ValueError(f"Unknown logging level {log_level}")

        self.log.info("Using log level {}".format(logging.getLevelName(self.log.getEffectiveLevel())))

        # Using debug mode: reco on true graphs
        self.on_true_graph = hparams["on_true_graph"] if "on_true_graph" in hparams else False

        if self.on_true_graph:
            self.log.info("Debug mode, building tracks from truth label and not from GNN score.")
            

    def setup(self, stage="fit"):
        """
        The setup logic of the stage.
        1. Setup the data for training, validation and testing.
        2. Run tests to ensure data is of the right format and loaded correctly.
        3. Construct the truth and weighting labels for the model training
        """

        if stage in ["fit", "predict"]:
            self.load_data(stage, self.hparams["input_dir"])
            self.test_data(stage)
        elif stage == "test":
            self.load_data(stage, self.hparams["stage_dir"])

    def load_data(self, stage, input_dir):
        """
        Load in the data for training, validation and testing.
        """

        # if stage == "fit":
        for data_name, data_num in zip(
            ["trainset", "valset", "testset"], self.hparams["data_split"]
        ):
            if data_num > 0:
                dataset = self.dataset_class(
                    input_dir, data_name, data_num, stage, self.hparams
                )
                setattr(self, data_name, dataset)


    def test_data(self, stage):
        """
        Test the data to ensure it is of the right format and loaded correctly.
        """
        required_features = ["x", "edge_index", "track_edges", "truth_map", "y"]
        optional_features = ["particle_id", "nhits", "primary", "pdgId", "ghost", "shared", "module_id", 
                             "region", "hit_id", "pt", "radius", "eta_particle"]

        # Test only non empty data set
        datasets = [ getattr(self,data_name) for data_name in ["trainset", "valset", "testset"] if hasattr(self,data_name) ]

        run_data_tests(datasets, required_features, optional_features)


    @classmethod
    def infer(cls, config):
        """
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        """
        
        graph_constructor = cls(config)
        graph_constructor.setup(stage="predict")
        
        for data_name in ["trainset", "valset", "testset"]:
            if hasattr(graph_constructor, data_name):
                dataset = getattr(graph_constructor, data_name)
                if dataset is None:
                    continue
                graph_constructor.build_tracks(
                    dataset=dataset, data_name=data_name
                )

    def build_tracks(self, dataset, data_name):
        """
        Build the track candidates using the track building algorithm. This is the only function that needs to be overwritten by the child class.
        """
        pass

    @classmethod
    def evaluate(cls, config):
        """
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """

        # Load data from testset directory
        graph_constructor = cls(config)
        graph_constructor.setup(stage="test")

        all_plots = config["plots"]

        # TODO: Handle the list of plots properly
        for plot_config in all_plots:
            if hasattr(graph_constructor, plot_config["function"]):
                getattr(graph_constructor, plot_config["function"])(plot_config, config)
            else:
                print(f"Plot {plot_config['function']} not implemented")

    def tracking_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT of the edge.
        """
        all_y_truth, all_pt = [], []

        evaluated_events = []
        for event in tqdm(self.testset):
            evaluated_events.append(
                utils.evaluate_labelled_graph(
                    event,
                    matching_fraction=plot_config["matching_fraction"],
                    matching_style=plot_config["matching_style"],
                    sel_conf=config["target_tracks"],
                    min_track_length=plot_config["min_track_length"],
                )
            )

        evaluated_events = pd.concat(evaluated_events)

        evaluated_events.to_csv(self.hparams['stage_dir'] + "/labelled_tracks.csv")

        particles = evaluated_events[evaluated_events["is_reconstructable"]]
        reconstructed_particles = particles[
            particles["is_reconstructed"] & particles["is_matchable"]
        ]
        tracks = evaluated_events[evaluated_events["is_matchable"]]
        matched_tracks = tracks[tracks["is_matched"]] # & tracks["is_reconstructable"]? Otherwise a track can be matched to a not reconstructable particle

        n_particles = len(particles.drop_duplicates(subset=["event_id", "particle_id"]))
        n_reconstructed_particles = len(
            reconstructed_particles.drop_duplicates(subset=["event_id", "particle_id"])
        )

        n_tracks = len(tracks.drop_duplicates(subset=["event_id", "track_id"]))
        n_matched_tracks = len(
            matched_tracks.drop_duplicates(subset=["event_id", "track_id"])
        )

        n_dup_reconstructed_particles = (
            len(reconstructed_particles) - n_reconstructed_particles
        )

        eff = n_reconstructed_particles / n_particles
        fake_rate = 1 - (n_matched_tracks / n_tracks)
        dup_rate = n_dup_reconstructed_particles / n_reconstructed_particles

        result_summary = make_result_summary(n_reconstructed_particles,n_particles,n_matched_tracks,n_tracks,
                                             n_dup_reconstructed_particles,eff,fake_rate,dup_rate)
        
        self.log.info("Result Summary :\n\n"+result_summary)

        res_fname = os.path.join(self.hparams["plot_dir"],f"results_summary_{self.hparams['matching_style']}.txt")

        with open(res_fname,'w') as f:
            f.write(result_summary)



        print(f"Number of reconstructed particles: {n_reconstructed_particles}")
        print(f"Number of particles: {n_particles}")
        print(f"Number of matched tracks: {n_matched_tracks}")
        print(f"Number of tracks: {n_tracks}")
        print(
            "Number of duplicate reconstructed particles:"
            f" {n_dup_reconstructed_particles}"
        )
        print(f"Efficiency: {eff:.3f}")
        print(f"Fake rate: {fake_rate:.3f}")
        print(f"Duplication rate: {dup_rate:.3f}")

        if "subtext" in config:
            subtext = config["subtext"][0]
            for i in range(1, len(config["subtext"])):
                subtext += "\n" + str(config["subtext"][i])
        else:
            subtext = (
                r"$\sqrt{s}=14$TeV, single-$t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions)\n"
                r"$p_T > 1$GeV, $|\eta| < 4$"
            )
        
        # Plot the results across pT and eta
        # pt_units = plot_config["pt_units"] if "pt_units" in plot_config else "GeV"
        # utils.plot_pt_eff(
        #     particles,
        #     pt_units,
        #     save_path=os.path.join(
        #         self.hparams["stage_dir"], "track_reconstruction_eff_vs_pt.png"
        #     ),
        #     subtext=subtext,
        # )

        utils.plot_eta_eff(
            particles.drop_duplicates(subset=["event_id", "particle_id"]),
            reconstructed_particles.drop_duplicates(subset=["event_id", "particle_id"]),
            save_path=self.hparams["stage_dir"],
            subtext=subtext,
            matching_fraction=plot_config["matching_fraction"],
        )

    def apply_target_conditions(self, event, target_tracks):
        """
        Apply the target conditions to the event. This is used for the evaluation stage.
        Target_tracks is a list of dictionaries, each of which contains the conditions to be applied to the event.
        """
        passing_tracks = torch.ones(event.truth_map.shape[0], dtype=torch.bool)

        for key, values in target_tracks.items():
            if isinstance(values, list):
                # passing_tracks = passing_tracks & (values[0] <= event[key]).bool() & (event[key] <= values[1]).bool()
                passing_tracks = (
                    passing_tracks
                    * (values[0] <= event[key].float())
                    * (event[key].float() <= values[1])
                )
            else:
                passing_tracks = passing_tracks * (event[key] == values)

        event.target_mask = passing_tracks


def make_result_summary(n_reconstructed_particles,n_particles,n_matched_tracks,n_tracks,
                                             n_dup_reconstructed_particles,eff,fake_rate,dup_rate):
    
    summary = f"Number of reconstructed particles: {n_reconstructed_particles}\n"
    summary += f"Number of particles: {n_particles}\n"
    summary += f"Number of matched tracks: {n_matched_tracks}\n"
    summary += f"Number of tracks: {n_tracks}\n"
    summary += f"Number of duplicate reconstructed particles: {n_dup_reconstructed_particles}\n"
    summary += f"Efficiency: {eff:.3f}\n"
    summary += f"Fake rate: {fake_rate:.3f}\n"
    summary += f"Duplication rate: {dup_rate:.3f}\n"

    return summary

class GraphDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(
        self,
        input_dir,
        data_name=None,
        num_events=None,
        stage="fit",
        hparams=None,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        super().__init__(input_dir, transform, pre_transform, pre_filter)

        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.stage = stage

        self.input_paths = load_datafiles_in_dir(
            self.input_dir, self.data_name, self.num_events
        )
        self.input_paths.sort()  # We sort here for reproducibility

    def len(self):
        return len(self.input_paths)

    def get(self, idx):
        event_path = self.input_paths[idx]
        event = torch.load(event_path, map_location=torch.device("cpu"))
        self.preprocess_event(event)

        # return (event, event_path) if self.stage == "predict" else event
        return event

    def preprocess_event(self, event):
        """
        Process event before it is used in training and validation loops
        """

        self.apply_hard_cuts(event)
        self.construct_weighting(event)
        self.handle_edge_list(event)

    def apply_hard_cuts(self, event):
        """
        Apply hard cuts to the event. This is implemented by
        1. Finding which true edges are from tracks that pass the hard cut.
        2. Pruning the input graph to only include nodes that are connected to these edges.
        """

        if (
            self.hparams is not None
            and "hard_cuts" in self.hparams.keys()
            and self.hparams["hard_cuts"]
        ):
            assert isinstance(
                self.hparams["hard_cuts"], dict
            ), "Hard cuts must be a dictionary"
            handle_hard_cuts(event, self.hparams["hard_cuts"])

    def construct_weighting(self, event):
        """
        Construct the weighting for the event
        """

        assert event.y.shape[0] == event.edge_index.shape[1], (
            f"Input graph has {event.edge_index.shape[1]} edges, but"
            f" {event.y.shape[0]} truth labels"
        )

        if self.hparams is not None and "weighting" in self.hparams.keys():
            assert isinstance(self.hparams["weighting"], list) & isinstance(
                self.hparams["weighting"][0], dict
            ), "Weighting must be a list of dictionaries"
            event.weights = handle_weighting(event, self.hparams["weighting"])
        else:
            event.weights = torch.ones_like(event.y, dtype=torch.float32)

    def handle_edge_list(self, event):
        """
        TODO
        """
        pass
