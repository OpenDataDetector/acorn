import os
import yaml
import torch
import scipy.sparse as sps
import pandas as pd
from tqdm import tqdm
import time
import logging
import importlib
from pytorch_lightning import LightningModule
from collections import OrderedDict
import psutil

from acorn.stages.track_building import utils
from torch_geometric.utils import to_scipy_sparse_matrix
from acorn.utils.version_utils import get_pyg_data_keys
from acorn.stages.track_building.models import cc_and_walk_utils

from acorn.utils import handle_edge_features

pd.set_option("display.float_format", "{:10.4f}".format)

# Local imports
from ..pipeline_stage import PipeLineStage


class PipeLine(PipeLineStage):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Pipeline - a python implementation of the Inference Pipeline.
        """
        self.hparams = hparams
        self.use_pyg = True
        self.use_csv = True
        self.device = self.hparams.get(
            "accelerator", "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model_inference_function_lookup = {
            "AthenaReader": "AthenaReaderInfer",
            "PyModuleMap": "moduleMapInfer",
            "InteractionGNN2": "interactionGNN2Infer",
            "ConnectedComponents": "cCInfer",
        }

        logging.info("Initializing the pipeline...")
        self.stages = self.initialize_stages()
        self.log_memory_usage("After initializing stages: ")

    def log_memory_usage(self, message_prefix=""):
        memory_usage = psutil.Process().memory_info().rss / (
            1024 * 1024
        )  # Convert to MB
        logging.info(f"{message_prefix}Current memory usage: {memory_usage:.2f} MB")

    def initialize_stages(self):
        stages = []
        for stage_info in self.hparams["infer_stages"]:
            model_instance, model_function = self.setup_stage(stage_info)
            stages.append({"model": model_instance, "model_function": model_function})
        return stages

    def setup_stage(self, stage_info):
        config_path = stage_info["config"]
        model_name = stage_info["model"]
        module_path = f"acorn.stages.{stage_info['stage_type']}"
        model_class = self.get_class_from_module(module_path, model_name)
        model_config = self.load_config(config_path)
        model_instance = self.create_model_instance(model_class, model_config)
        model_function = self.get_inference_function(model_name)
        return model_instance, model_function

    def load_config(self, config_path):
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        self.log_memory_usage(f"After loading config {config_path}: ")
        return config

    def create_model_instance(self, model_class, model_config):
        if issubclass(model_class, LightningModule):
            checkpoint_path = model_config.get("checkpoint")
            if checkpoint_path:
                model_instance = model_class.load_from_checkpoint(
                    checkpoint_path, map_location=self.device
                )
                model_instance._hparams = self.merge_configs(
                    model_instance._hparams, model_config
                )
            else:
                model_instance = model_class(model_config)
        else:
            model_instance = model_class(model_config)
        return model_instance

    def merge_configs(self, model_hparams, pipeline_config):
        return {**model_hparams, **pipeline_config}

    def assign_device(self, model_instance):
        return model_instance.to(self.device)

    def get_inference_function(self, model_name):
        return getattr(self, self.model_inference_function_lookup[model_name])

    @staticmethod
    def get_class_from_module(module_path, class_name):
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    def to(self, device):
        return self

    def infer_events(self, dataset, data_name):
        """
        Build the graphs for the data.
        """
        logging.info(f"Run inference for {data_name}")
        os.makedirs(self.hparams["stage_dir"], exist_ok=True)

        resultsDF = pd.DataFrame()

        graphs = []
        all_metrics = []
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()

        if self.device == "cuda":
            starter.record()
            logging.info(f"Warming GPU up on {data_name}...")
            self.infer_event(dataset[0][0], dataset[0][2])

        for graph, _, truth in tqdm(dataset):
            self.log_memory_usage(f"Before inferring event {graph.event_id}: ")
            batch, metrics = self.infer_event(graph, truth)
            self.log_memory_usage(f"After inferring event {graph.event_id}: ")

            graphs.append(batch.to("cpu"))
            all_metrics.append(metrics)

        logging.info(all_metrics)

        resultsDF = metrics_to_dataframe(all_metrics)
        resultsDF.set_index("event_id", inplace=True)
        resultsDF.loc["mean"] = resultsDF.mean()
        resultsDF.loc["std"] = resultsDF.std()
        resultsDF["num_nodes"] = resultsDF["num_nodes"].astype(int)
        resultsDF["num_edges"] = resultsDF["num_edges"].astype(int)
        print(resultsDF)
        resultsDF.to_csv(
            self.hparams["stage_dir"] + "results_final.csv", mode="w", header=True
        )

        end = time.time()
        end_cpu = time.process_time()
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        print("Total: ", ((end - start), gpu_time))

    def infer_event(self, batch, truth):
        metrics = OrderedDict(
            [("event_id", batch.event_id), ("num_nodes", batch.x.size(0))]
        )

        for stage in self.stages:
            model = stage["model"]
            model_function = stage["model_function"]
            self.log_memory_usage(
                f"Before {model.__class__.__name__} stage inference: "
            )
            batch, stage_metrics = model_function(batch, model, truth=truth)
            self.log_memory_usage(f"After {model.__class__.__name__} stage inference: ")
            metrics.update(stage_metrics)

        return batch, metrics

    def moduleMapInfer(self, batch, model, truth):
        self.log_memory_usage("Before moduleMapInfer processing: ")
        metrics = OrderedDict()
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()
        if self.device == "cuda":
            starter.record()
        batch = model.build_graph(batch, truth)

        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
        metrics["moduleMap_time"] = end - start
        metrics["moduleMap_gpu_time"] = gpu_time
        metrics["num_edges"] = batch.edge_index.size(1)
        self.log_memory_usage("After moduleMapInfer processing: ")
        return batch, metrics

    def interactionGNN2Infer(self, batch, model, **kwargs):
        self.log_memory_usage("Before interactionGNN2Infer processing: ")
        metrics = OrderedDict()
        gpu_preprocess_time = 0
        gpu_gnn_time = 0
        if self.device == "cuda":
            starter_preprocess, ender_preprocess = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
            starter_gnn, ender_gnn = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        start_preprocess = time.time()
        if self.device == "cuda":
            starter_preprocess.record()

        if model.hparams["edge_features"] is not None:
            batch = add_edge_features(batch, model.hparams)

        if self.device == "cuda":
            ender_preprocess.record()
            torch.cuda.synchronize()
            gpu_preprocess_time = (
                starter_preprocess.elapsed_time(ender_preprocess) / 1000.0
            )
        end_preprocess = time.time()

        # Apply the GNN model to the batch
        start_gnn = time.time()
        if self.device == "cuda":
            starter_gnn.record()
        with torch.no_grad():
            if self.device == "cuda":
                with torch.cuda.amp.autocast():
                    batch.scores = torch.sigmoid(model(batch))
            else:
                batch.scores = torch.sigmoid(model(batch))
        if self.device == "cuda":
            ender_gnn.record()
            torch.cuda.synchronize()
            gpu_gnn_time = starter_gnn.elapsed_time(ender_gnn) / 1000.0
        end_gnn = time.time()

        metrics["preprocess_time"] = end_preprocess - start_preprocess
        metrics["preprocess_gpu_time"] = gpu_preprocess_time
        metrics["interactionGNN2_time"] = end_gnn - start_gnn
        metrics["interactionGNN2_gpu_time"] = gpu_gnn_time
        # Add metrics for the GNN application
        metrics["num_scores_above_threshold"] = (batch.scores > 0.5).sum().item()
        self.log_memory_usage("After interactionGNN2Infer processing: ")
        return batch, metrics

    def cCInfer(self, batch, model, **kwargs):
        self.log_memory_usage("Before cCInfer processing: ")
        metrics = OrderedDict()
        start_event = time.time()
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            starter.record()
        batch.labels = build_tracks_cc(batch, model.hparams["score_cut_cc"])

        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()

        metrics["cCInfer_time"] = end - start_event
        metrics["cCInfer_gpu_time"] = gpu_time
        self.log_memory_usage("After cCInfer processing: ")
        return batch, metrics


def make_result_summary(
    n_reconstructed_particles,
    n_particles,
    n_matched_tracks,
    n_tracks,
    n_dup_reconstructed_particles,
    eff,
    fake_rate,
    dup_rate,
):
    summary = f"Number of reconstructed particles: {n_reconstructed_particles}\n"
    summary += f"Number of particles: {n_particles}\n"
    summary += f"Number of matched tracks: {n_matched_tracks}\n"
    summary += f"Number of tracks: {n_tracks}\n"
    summary += (
        "Number of duplicate reconstructed particles:"
        f" {n_dup_reconstructed_particles}\n"
    )
    summary += f"Efficiency: {eff:.3f}\n"
    summary += f"Fake rate: {fake_rate:.3f}\n"
    summary += f"Duplication rate: {dup_rate:.3f}\n"

    return summary


def tracking_efficiency(dataset, config):
    """
    Plot the track efficiency vs. pT of the edge.
    """
    all_y_truth, all_pt = [], []
    # dataset = getattr(self, config["dataset"])

    evaluated_events = []
    for event in tqdm(dataset):
        evaluated_events.append(
            utils.evaluate_labelled_graph(
                event,
                matching_fraction=config["matching_fraction"],
                matching_style=config["matching_style"],
                sel_conf=config["target_tracks"],
                min_track_length=config["min_track_length"],
            )
        )

    evaluated_events = pd.concat(evaluated_events)
    # print("Debug: ", evaluated_events)
    particles = evaluated_events[evaluated_events["is_reconstructable"]]
    reconstructed_particles = particles[
        particles["is_reconstructed"] & particles["is_matchable"]
    ]
    tracks = evaluated_events[evaluated_events["is_matchable"]]
    matched_tracks = tracks[tracks["is_matched"]]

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

    result_summary = make_result_summary(
        n_reconstructed_particles,
        n_particles,
        n_matched_tracks,
        n_tracks,
        n_dup_reconstructed_particles,
        eff,
        fake_rate,
        dup_rate,
    )

    print(f"Number of reconstructed particles: {n_reconstructed_particles}")
    print(f"Number of particles: {n_particles}")
    print(f"Number of matched tracks: {n_matched_tracks}")
    print(f"Number of tracks: {n_tracks}")
    print(
        f"Number of duplicate reconstructed particles: {n_dup_reconstructed_particles}"
    )
    print(f"Efficiency: {eff:.3f}")
    print(f"Fake rate: {fake_rate:.3f}")
    print(f"Duplication rate: {dup_rate:.3f}")

    log = logging.getLogger("Track Building Results")
    log.info("Result Summary :\n\n" + result_summary)
    res_fname = os.path.join(
        config["stage_dir"],
        f"results_summary_{config['matching_style']}.txt",
    )

    with open(res_fname, "w") as f:
        f.write(result_summary)

    # First get the list of particles without duplicates
    grouped_reco_particles = particles.groupby("particle_id")["is_reconstructed"].any()
    # particles["is_reconstructed"] = particles["particle_id"].isin(grouped_reco_particles[grouped_reco_particles].index.values)
    particles.loc[
        particles["particle_id"].isin(
            grouped_reco_particles[grouped_reco_particles].index.values
        ),
        "is_reconstructed",
    ] = True
    particles = particles.drop_duplicates(subset=["particle_id"])

    # Plot the results across pT and eta (if provided in conf file)
    os.makedirs(config["stage_dir"], exist_ok=True)

    plot_config = config["plots"]["tracking_efficiency"]
    for var, varconf in plot_config["variables"].items():
        utils.plot_eff(
            particles,
            var,
            varconf,
            save_path=os.path.join(
                config["stage_dir"],
                f"track_reconstruction_eff_vs_{var}_{config['matching_style']}.png",
            ),
        )


def scale_features(event, config):
    """
    Handle feature scaling for the event
    """

    if (
        config is not None
        and "node_scales" in config.keys()
        and "node_features" in config.keys()
    ):
        assert isinstance(
            config["node_scales"], list
        ), "Feature scaling must be a list of ints or floats"
        for i, feature in enumerate(config["node_features"]):
            assert feature in get_pyg_data_keys(
                event
            ), f"Feature {feature} not found in event"
            event[feature] = event[feature] / config["node_scales"][i]

    return event


def add_edge_features(event, config):
    if "edge_features" in config.keys():
        assert isinstance(
            config["edge_features"], list
        ), "Edge features must be a list of strings"
        handle_edge_features(event, config["edge_features"])
    return event


def build_tracks_cc(batch, score_cut):
    edge_mask = batch.scores > score_cut
    # Get number of nodes
    if hasattr(batch, "num_nodes"):
        num_nodes = batch.num_nodes
    elif hasattr(batch, "x"):
        num_nodes = batch.x.size(0)
    elif hasattr(batch, "x_x"):
        num_nodes = batch.x_x.size(0)
    else:
        num_nodes = batch.edge_index.max().item() + 1
    # Convert to sparse scipy array
    sparse_edges = to_scipy_sparse_matrix(
        batch.edge_index[:, edge_mask], num_nodes=num_nodes
    )
    # Run connected components
    _, candidate_labels = sps.csgraph.connected_components(
        sparse_edges, directed=False, return_labels=True
    )
    return torch.from_numpy(candidate_labels).long()


def build_tracks_ccWalk(graph, score_cut, cc_only=False):
    # Remove cycles by pointing all edges outwards (necessary for topo-sort)
    graph = graph.to("cpu")
    all_trks = dict()

    score_name = "scores"
    threshold = 0.01

    R = graph.r**2 + graph.z**2
    graph = cc_and_walk_utils.remove_cycles(graph)

    # remove low-scoring edges
    G = cc_and_walk_utils.filter_graph(graph, score_name, threshold)
    # topological sort is really needed only if we run the wrangler afterwards
    G = cc_and_walk_utils.topological_sort_graph(G)

    # Simple paths from connected components
    all_trks["cc"] = cc_and_walk_utils.get_simple_path(G)

    # Walkthrough on remaining non simple paths (ie with branching)
    if not cc_only:
        all_trks["walk"] = cc_and_walk_utils.walk_through(
            G,
            score_name,
            0.1,  # self.hparams["score_cut_walk"]["min"],
            0.6,  # self.hparams["score_cut_walk"]["add"],
        )

    # Add tracks labels to the graph
    cc_and_walk_utils.add_track_labels(graph, all_trks)

    # Make a dataframe from pyg graph
    d = utils.load_reconstruction_df(graph)
    # Keep only hit_id associtated to a tracks (label >= 0, not -1)
    d = d[d.track_id >= 0]
    # Make a dataframe of list of hits (one row = one list of hits, ie one track)
    tracks = d.groupby("track_id")["hit_id"].apply(list)
    return tracks


def metrics_to_dataframe(metrics):
    """
    Convert a list of metric dictionaries to a pandas DataFrame.
    Handles cases where dictionaries may have different sets of keys.
    """
    # Ensure all dictionaries have the same set of keys
    all_keys = set().union(*(d.keys() for d in metrics))
    normalized_metrics = [
        {key: metric.get(key, None) for key in all_keys} for metric in metrics
    ]

    # Create DataFrame
    resultsDF = pd.DataFrame.from_records(normalized_metrics)

    return resultsDF
