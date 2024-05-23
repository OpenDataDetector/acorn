import os

# import gc
import yaml
import torch
import scipy.sparse as sps
import pandas as pd
from tqdm import tqdm
import time
from time import perf_counter
import logging
import importlib
from pytorch_lightning import LightningModule
from collections import OrderedDict
import psutil

from acorn.stages.graph_construction.models.utils import build_edges
from acorn.stages.track_building import utils
from torch_geometric.utils import to_scipy_sparse_matrix
import torch_geometric.transforms as T
from acorn.utils.version_utils import get_pyg_data_keys
from acorn.stages.track_building.models import cc_and_walk_utils

from acorn.utils import handle_edge_features

pd.set_option("display.float_format", "{:10.4f}".format)

# Set PYTORCH_CUDA_ALLOC_CONF environment variable
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "heuristic"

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
        self.gpu_available = torch.cuda.is_available()
        if self.gpu_available:
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.model_inference_function_lookup = {
            "AthenaReader": "AthenaReaderInfer",
            "PyModuleMap": "moduleMapInfer",
            "InteractionGNN2": "interactionGNN2Infer",
            "InteractionGNN2WithPyG": "interactionGNN2Infer",
            "ConnectedComponents": "cCInfer",
            "CCandWalk": "cCInfer",
            "MetricLearning": "metricLearningInfer",
            "GNNFilter": "FilteringInfer",
        }

        accelerator = self.hparams["accelerator"]
        self.device = "cuda" if accelerator == "gpu" else "cpu"

        logging.info("Initializing the pipeline...")
        print("Initializing the pipeline...")
        self.stages = self.initialize_stages()
        # self.log_memory_usage("After initializing stages: ")

    def log_memory_usage(self, message_prefix=""):
        if self.device == "cuda":
            stats = torch.cuda.memory_stats()
            current_bytes_requirement = stats["allocated_bytes.all.current"]
            peak_bytes_requirement = stats["allocated_bytes.all.peak"]
            logging.info(
                f"{message_prefix}Peak memory requirement: {peak_bytes_requirement / 1024 ** 3:.2f} GB"
            )
            # print(
            #     f"{message_prefix}Current memory requirement: {current_bytes_requirement / 1024 ** 3:.2f} GB"
            # )
            # print(
            #     f"{message_prefix}Peak memory requirement: {peak_bytes_requirement / 1024 ** 3:.2f} GB"
            # )
        else:
            memory_usage = psutil.Process().memory_info().rss / (
                1024 * 1024
            )  # Convert to MB
            logging.info(f"{message_prefix}Current memory usage: {memory_usage:.2f} MB")
            print(f"{message_prefix}Current memory usage: {memory_usage:.2f} MB")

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
        model_instance = self.create_model_instance(model_class, model_config).to(
            self.device
        )
        model_function = self.get_inference_function(model_name)
        return model_instance, model_function

    def load_config(self, config_path):
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        # self.log_memory_usage(f"After loading config {config_path}: ")

        return config

    def create_model_instance(self, model_class, model_config):
        if issubclass(model_class, LightningModule):
            checkpoint_path = model_config.get("checkpoint")
            if checkpoint_path:
                model_instance = model_class.load_from_checkpoint(
                    checkpoint_path, map_location=self.device
                )
                model_instance._hparams = {
                    **model_instance.hparams,
                    **model_config,
                }
                return model_instance

        model_instance = model_class(model_config)

        return model_instance

    # def merge_configs(self, model_hparams, pipeline_config):
    #     return {**model_hparams, **pipeline_config}

    # def assign_device(self, model_instance):
    #     return model_instance.to(self.device)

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

        # graphs = []
        all_metrics = []
        gpu_time = 0

        if self.device == "cuda":
            logging.info(f"Warming up on {data_name}...")
            self.infer_event(dataset[0][0], dataset[0][2], data_name)
            os.makedirs(self.hparams["stage_dir"], exist_ok=True)

        if self.device == "cuda":
            starter_all, ender_all = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        start_all = time.time()

        if self.device == "cuda":
            starter_all.record()

        # enable memory history, which will
        # add tracebacks and event history to snapshots
        # torch.cuda.memory._record_memory_history()

        for graph, _, truth in tqdm(dataset):
            if self.device == "cuda":
                starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
            start = time.time()

            if self.device == "cuda":
                starter.record()
            batch, metrics = self.infer_event(graph, truth, data_name)

            # graphs.append(batch.to("cpu"))
            all_metrics.append(metrics)

            end = time.time()
            end_cpu = time.process_time()
            if self.device == "cuda":
                ender.record()
                torch.cuda.synchronize()
                gpu_time = starter.elapsed_time(ender) / 1000.0
            metrics["total_event"] = end - start
            metrics["total_event_gpu"] = gpu_time

        logging.info(all_metrics)

        # torch.cuda.memory._dump_snapshot("my_snapshot.pickle")

        end = time.time()
        end_cpu = time.process_time()
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter_all.elapsed_time(ender) / 1000.0
        print("Total: ", ((end - start_all), gpu_time))

        resultsDF = metrics_to_dataframe(all_metrics)
        resultsDF.set_index("event_id", inplace=True)
        resultsDF.loc["mean"] = resultsDF.mean()
        resultsDF.loc["std"] = resultsDF.std()
        resultsDF["num_nodes"] = resultsDF["num_nodes"].astype(int)
        resultsDF["7_num_edges_bg"] = resultsDF["7_num_edges_bg"].astype(int)
        if self.hparams["infer_stages"][0]["model"] == "MetricLearning":
            resultsDF["7_num_edges_fil"] = resultsDF["7_num_edges_fil"].astype(int)
        resultsDF["7_num_edges_gnn"] = resultsDF["7_num_edges_gnn"].astype(int)

        resultsDF = resultsDF.loc[:, (resultsDF != 0).any(axis=0)]
        resultsDF = resultsDF.reindex(sorted(resultsDF.columns), axis=1)

        resultsDF.to_csv(
            self.hparams["stage_dir"] + self.hparams["output_file"],
            mode="w",
            header=True,
        )
        # config_tbe = yaml.load(
        #     open(
        #         "/global/homes/a/alazar/acorn_yaml/examples/CTD_2023/track_building_eval.yaml"
        #     ),
        #     Loader=yaml.FullLoader,
        # )
        # # tracking_efficiency(graphs, config_tbe)

    def infer_event(self, batch, truth, data_name):
        metrics = OrderedDict(
            [("event_id", batch.event_id), ("num_nodes", batch.x.size(0))]
        )
        batch = batch.to(self.device)
        for stage in self.stages:
            # print(
            #     f"Running {stage['model'].__class__.__name__} stage, with batch on device {batch.x.device}..."
            # )
            # print(
            #     "Auto-cast: ",
            #     self.hparams["amp_autocast"],
            #     "Torch Compile: ",
            #     self.hparams["torch_compile"],
            # )
            model = stage["model"]
            # if stage["model"].hparams.get("torch_compile", False) and self.device == "cuda":
            #     model = torch.compile(model, dynamic=True)
            model_function = stage["model_function"]
            batch, stage_metrics = model_function(batch, model, data_name, truth=truth)
            self.log_memory_usage(f"After {model.__class__.__name__} stage inference: ")
            metrics.update(stage_metrics)
        self.log_memory_usage("After event processing: ")
        # gc.collect()
        # torch.cuda.empty_cache()
        self.log_memory_usage("After event processing empty: ")
        return batch, metrics

    def moduleMapInfer(self, batch, model, data_name, truth):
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
        metrics["1_moduleMap_time"] = end - start
        metrics["1_moduleMap_gpu_time"] = gpu_time
        metrics["7_num_edges_bg"] = batch.edge_index.size(1)
        self.log_memory_usage("After ModuleMap processing: ")
        return batch, metrics

    def metricLearningInfer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        gpu_ml_time = 0

        # model = model.to(self.device)
        if self.device == "cuda":
            starter_ml, ender_ml = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)

        # Apply the Metric Learning model to the batch
        start_ml = time.time()
        if self.device == "cuda":
            starter_ml.record()
        model.eval()
        if self.hparams["torch_compile"]:
            model = torch.compile(model, dynamic=True)

        with torch.inference_mode():  # torch.no_grad():
            if self.device == "cuda" and self.hparams["amp_autocast"]:
                with torch.cuda.amp.autocast():
                    embedding = model.apply_embedding(batch)
            else:
                embedding = model.apply_embedding(batch)
        if self.device == "cuda":
            ender_ml.record()
            torch.cuda.synchronize()
            gpu_ml_time = starter_ml.elapsed_time(ender_ml) / 1000.0
        end_ml = time.time()

        metrics["1_metric_learing_time"] = end_ml - start_ml
        metrics["1_metric_learning_gpu_time"] = gpu_ml_time

        if self.device == "cuda":
            starter_bg, ender_bg = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        start_bg = time.time()
        start_time = perf_counter()
        if self.device == "cuda":
            starter_bg.record()

        batch.edge_index = build_edges(
            query=embedding,
            database=embedding,
            indices=None,
            r_max=0.115,
            k_max=250,
            backend="FRNN",  # "PyGR",  #
        )

        # # Calculate truth from intersection between Prediction graph and Truth graph
        batch.edge_index, batch.y, batch.truth_map, true_edges = model.get_truth(
            batch, batch.edge_index
        )

        model.remove_duplicate_edges(batch)

        if self.device == "cuda":
            ender_bg.record()
            torch.cuda.synchronize()
            gpu_bg_time = starter_bg.elapsed_time(ender_ml) / 1000.0
        end_bg = time.time()
        end_time = perf_counter()

        metrics["2_build_graph_time"] = end_bg - start_bg
        metrics["2_build_graph_time_perf"] = end_time - start_time
        metrics["2_build_graph_gpu_time"] = gpu_bg_time
        metrics["7_num_edges_bg"] = batch.edge_index.size(1)
        # Add metrics for the GNN application
        # metrics["num_scores_above_threshold"] = (batch.scores > 0.5).sum().item()
        self.log_memory_usage("After metricLearning processing: ")
        return batch, metrics

    def FilteringInfer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        gpu_fil_time = 0
        if self.device == "cuda":
            starter_fil, ender_fil = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)

        # Apply the Metric Learning model to the batch
        start_fil = time.time()
        if self.device == "cuda":
            starter_fil.record()

        R = batch.r**2 + batch.z**2
        flip_edge_mask = R[batch.edge_index[0]] > R[batch.edge_index[1]]
        batch.edge_index[:, flip_edge_mask] = batch.edge_index[:, flip_edge_mask].flip(
            0
        )

        if model.hparams.get("transform") is not None:
            t_list = []
            for t in model.hparams["transform"]:
                # dynamically initiate transformations from pyg. The 'transform' configuration should be a list of elements like
                # {module_name: torch_geometric.transforms, class_name: ToSparseTensor, init_kwargs: {remove_edge_index: false}}
                module = importlib.import_module(t["module_name"])
                t = getattr(module, t["class_name"])(**t["init_kwargs"])
                t_list.append(t)
            transform = T.Compose(t_list)
            batch = transform(batch)

        x = model.stack_x(batch)
        z = model.gnn(x, batch.adj_t)
        model.eval()
        if self.hparams["torch_compile"]:
            model.gnn = torch.compile(model.gnn, dynamic=True)
            model.net = torch.compile(model.net, dynamic=True)
        with torch.inference_mode():  # torch.no_grad():
            if self.device == "cuda" and self.hparams["amp_autocast"]:
                with torch.cuda.amp.autocast():
                    out = model.split_batch(
                        z, batch.edge_index, self.hparams["filter_batch_size"]
                    )
            else:
                out = model.split_batch(
                    z, batch.edge_index, self.hparams["filter_batch_size"]
                )

        batch.scores = torch.sigmoid(out)
        model.hparams["edge_cut"] = 0.0026
        batch.edge_index = batch.edge_index[:, batch.scores > model.hparams["edge_cut"]]
        # print("Filter:", batch.edge_index.size())
        if self.device == "cuda":
            ender_fil.record()
            torch.cuda.synchronize()
            gpu_fil_time = starter_fil.elapsed_time(ender_fil) / 1000.0
        end_fil = time.time()
        max_memory_py = torch.cuda.max_memory_allocated(self.device) / 1024**3

        metrics["3_filtering_time"] = end_fil - start_fil
        metrics["3_filtering_gpu_time"] = gpu_fil_time
        metrics["3_filtering_memory"] = max_memory_py
        metrics["7_num_edges_fil"] = batch.edge_index.size(1)
        # Add metrics for the GNN application
        # metrics["num_scores_above_threshold"] = (batch.scores > 0.5).sum().item()
        # del x, z, out
        # gc.collect()
        # torch.cuda.empty_cache()
        self.log_memory_usage("After Filtering processing: ")
        return batch, metrics

    def interactionGNN2Infer(self, batch, model, data_name, **kwargs):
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
        model.eval()
        if self.hparams["torch_compile"]:
            model = torch.compile(model, dynamic=True)
        with torch.inference_mode():
            if self.device == "cuda" and self.hparams["amp_autocast"]:
                with torch.cuda.amp.autocast():
                    batch.scores = torch.sigmoid(model(batch))
            else:
                batch.scores = torch.sigmoid(model(batch))

        # model.hparams["edge_cut"]=.5
        # batch.edge_index = batch.edge_index[:, batch.scores > model.hparams["edge_cut"]]

        if self.device == "cuda":
            ender_gnn.record()
            torch.cuda.synchronize()
            gpu_gnn_time = starter_gnn.elapsed_time(ender_gnn) / 1000.0
        end_gnn = time.time()
        # print("GNN:", batch.edge_index.size())
        metrics["4_preprocess_time"] = end_preprocess - start_preprocess
        metrics["4_preprocess_gpu_time"] = gpu_preprocess_time
        metrics["5_interactionGNN2_time"] = end_gnn - start_gnn
        metrics["5_interactionGNN2_gpu_time"] = gpu_gnn_time
        metrics["7_num_edges_gnn"] = batch.edge_index.size(1)
        # Add metrics for the GNN application
        metrics["8_num_scores_above_threshold"] = (batch.scores > 0.5).sum().item()
        self.log_memory_usage("After interactionGNN2Infer processing: ")
        return batch, metrics

    def cCInfer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        start_event = time.time()
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            starter.record()
        # batch.labels = build_tracks_cc(batch, model.hparams["score_cut_cc"])
        batch = model._build_event(
            batch,
            on_truth_particle_edges=False,
            on_true_graph_edges=False,
            score_cut=model.hparams["score_cut_cc"],
            # output_dir="",
        )

        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()

        metrics["6_cCInfer_time"] = end - start_event
        metrics["6_cCInfer_gpu_time"] = gpu_time
        self.log_memory_usage("After trackbuilding processing: ")
        # batch = batch.to("cpu")
        # model._save_event(
        #     batch,
        #     data_name,
        # )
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
    tracks = d.groupby("track_id", group_keys=False)["hit_id"].apply(list)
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
