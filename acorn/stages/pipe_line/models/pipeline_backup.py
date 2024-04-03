import os
import gc
import yaml
import torch
import scipy.sparse as sps
import pandas as pd
from tqdm import tqdm
import time
import logging
import importlib
import torch_geometric.transforms as T

# from rmm.allocators.torch import rmm_torch_allocator

from acorn.stages.graph_construction.models.metric_learning import MetricLearning
from acorn.stages.edge_classifier.models.filter import GNNFilter
from acorn.stages.edge_classifier import InteractionGNN2
from acorn.stages.graph_construction.models.py_module_map import PyModuleMap
from acorn.stages.graph_construction.models.utils import build_edges
from acorn.stages.track_building import utils
from torch_geometric.utils import to_scipy_sparse_matrix
from acorn.utils.version_utils import get_pyg_data_keys

# from acorn.stages.track_building.models.cc_and_walk import _build_tracks_one_evt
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
        self.gpu_available = torch.cuda.is_available()
        if self.gpu_available:
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.models = self.initialize_models()

        # Initializing the Model
        if self.hparams["graph_construction"] == "ModuleMap":
            configMm = "CTD_2023_B_dev/" + self.hparams["module_map"] + ".yaml"
            print("Loading Module Map", configMm)
            config_mm = yaml.load(open(configMm), Loader=yaml.FullLoader)
            self.model_mm = PyModuleMap(config_mm)
            self.model_mm.load_module_map()
            # model_mm.load_data(dataPath_ml)
            self.model_mm = self.model_mm.to(self.device)
            print("Loaded Module Map")
        else:
            print("Loading Metric Learning")
            # model_ml = MetricLearning(config_ml)
            self.model_ml = MetricLearning.load_from_checkpoint(
                self.hparam["metric_learning_stage_dir"]
                + "artifacts/best-11292882-f1=0.006355.ckpt",
                map_location=torch.device(self.device),
            )
            configML = self.model_ml.hparams
            print(configML)
            # config_fil = yaml.load(open(configFil), Loader=yaml.FullLoader)
            print("Loading Filtering")
            # model_fil = Filter(config_fil)
            self.model_fil = GNNFilter.load_from_checkpoint(
                self.hparams["filter_stage_dir"]
                + "artifacts/best-21725764-auc=0.991198-epoch=42.ckpt",
                map_location=torch.device(self.device),
            )
            configFil = self.model_fil.hparams
            print(configFil)
            # with open(exPath + 'filter_infer.yaml', "w", encoding = "utf-8") as yaml_file:
            #     dump = yaml.dump(configFil, default_flow_style = False, allow_unicode = True, encoding = None)
            #     yaml_file.write( dump )
            print(self.model_fil.hparams["edge_cut"])
            # model_fil.hparams['edge_cut'] = 0.02
            # model_fil.hparams['data_split'] = [1,1,100]
            # model_fil.load_data('fit',dataPath_fil)
            self.model_fil = self.model_fil.to(self.device)
            print("Loaded Filtering")
            # config_gnn = yaml.load(open(configGnn_infer), Loader=yaml.FullLoader)
        configTbi = "CTD_2023_B_dev/" + self.hparams["track_building"] + ".yaml"
        configTbe = "CTD_2023_B_dev/" + self.hparams["track_evaluation"] + ".yaml"
        self.config_tbi = yaml.load(open(configTbi), Loader=yaml.FullLoader)
        self.config_tbe = yaml.safe_load(open(configTbe, "r"))

        self.model_gnn = InteractionGNN2.load_from_checkpoint(
            self.hparams["gnn_stage_dir"] + "GNN_IN2_epochs169.ckpt",
            map_location=torch.device(self.device),
        )
        # model_gnn.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # model_gnn.hparams['input_dir'] = mmPath
        # model_gnn.setup('predict')
        self.model_gnn = self.model_gnn.to(self.device)

    def initialize_models(self):
        models = {}
        for stage in self.config["infer_stages"]:
            for stage_name, stage_info in stage.items():
                config_path = stage_info["config"]
                model_class_path = stage_info["model"]
                model_config = self.load_config(config_path)
                model_class = self.dynamic_import(model_class_path)
                models[stage_name] = model_class(model_config).to(self.device)
        return models

    @staticmethod
    def dynamic_import(path):
        module_name, class_name = path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    def to(self, device):
        return self

    def infer_events(self, dataset, data_name):
        """
        Build the graphs for the data.
        """
        # model_mm = self.load_models()
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"Run inference for {data_name}")

        # mr = rmm.mr.get_current_device_resource()
        # stats_pool_memory_resource = rmm.mr.StatisticsResourceAdaptor(mr)
        # rmm.mr.set_current_device_resource(stats_pool_memory_resource)
        resultsDF = pd.DataFrame()

        graphs = []
        all_events_time = []
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()

        if self.device == "cuda":
            starter.record()
        self.infer_event(0, dataset[0][0], dataset[0][2])
        # for graph, _, truth in tqdm(dataset):
        for batch_idx, (graph, _, truth) in enumerate(dataset):
            batch, running_time, mm_time_ind = self.infer_event(batch_idx, graph, truth)

            graphs.append(batch.to("cpu"))
            all_events_time.append(running_time)

        # print(all_events_time)
        resultsDF = save_results(all_events_time, resultsDF)
        resultsDF.set_index("event_id", inplace=True)
        resultsDF.loc["mean"] = resultsDF.mean()
        resultsDF.loc["std"] = resultsDF.std()
        resultsDF["#nodes"] = resultsDF["#nodes"].astype(int)
        resultsDF["#edges"] = resultsDF["#edges"].astype(int)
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
        # tracking_efficiency(graphs, self.config_tbe)

    def infer_event(self, batch_idx, batch, truth):
        running_time = []
        # if config['debug']==True:
        #    print(batch.event_id)

        running_time.append(batch.event_id)
        # if config['debug']==True:
        #    print(batch.x.size(0))
        running_time.append(batch.x.size(0))

        if self.hparams["graph_construction"] == "ModuleMap":
            gpu_time = 0
            if self.device == "cuda":
                starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
            start = time.time()
            start_event = start
            if self.device == "cuda":
                starter.record()  # gpu
                starter_event = starter
            batch = self.model_mm.build_graph(batch, truth)

            if self.device == "cuda":
                ender.record()
                torch.cuda.synchronize()
                gpu_time = starter.elapsed_time(ender) / 1000.0
            end = time.time()
            running_time.extend(((end - start), gpu_time))
            if self.hparams["debug"] is True:
                print("ModuleM: ", ((end - start), gpu_time))
            # print(nvsmi.DeviceQuery('memory.free, memory.used'))

        else:
            gpu_time = 0
            if self.device == "cuda":
                starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
            start = time.time()
            start_event = start
            if self.device == "cuda":
                starter.record()  # gpu
                starter_event = starter
            batch = batch.to(self.device)
            # print(batch.phi.min(), batch.phi.max())
            with torch.no_grad():
                if self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        embedding = self.model_ml.apply_embedding(batch)

            batch.edge_index = build_edges(
                query=embedding,
                database=embedding,
                indices=None,
                r_max=0.1,
                k_max=1000,
                backend="FRNN",
            )
            # print(batch.edge_index.shape)
            R = batch.r**2 + batch.z**2
            flip_edge_mask = R[batch.edge_index[0]] > R[batch.edge_index[1]]
            batch.edge_index[:, flip_edge_mask] = batch.edge_index[
                :, flip_edge_mask
            ].flip(0)
            batch = self.model_fil.testset[batch_idx]
            if self.model_fil.hparams.get("transform") is not None:
                t_list = []
                for t in self.model_fil.hparams["transform"]:
                    # dynamically initiate transformations from pyg. The 'transform' configuration should be a list of elements like
                    # {module_name: torch_geometric.transforms, class_name: ToSparseTensor, init_kwargs: {remove_edge_index: false}}
                    module = importlib.import_module(t["module_name"])
                    t = getattr(module, t["class_name"])(**t["init_kwargs"])
                    t_list.append(t)
                transform = T.Compose(t_list)
                batch = transform(batch)

            with torch.no_grad():
                if self.device == "cuda":
                    # with torch.cuda.amp.autocast():
                    # out = model_fil(batch['x'],batch['edge_index'],batch['adj_t'])
                    # out = model_fil.split_batch(batch['x'],batch['edge_index'],8)
                    batch = batch.to(self.device)
                    x = self.model_fil.stack_x(batch)
                    z = self.model_fil.gnn(x, batch.adj_t)
                    out = self.model_fil.memory_robust_eval(z, batch.edge_index)
            preds = torch.sigmoid(out)
            batch.edge_index = batch.edge_index[
                :, preds > self.model_fil.hparams["edge_cut"]
            ]
            if self.device == "cuda":
                ender.record()
                torch.cuda.synchronize()
                gpu_time = starter.elapsed_time(ender) / 1000.0
            end = time.time()
            running_time.extend(((end - start), gpu_time))
            if self.hparams["debug"] is True:
                print("MetricLearning: ", ((end - start), gpu_time))

        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()
        if self.device == "cuda":
            starter.record()  # gpu
        # handle_hard_cuts(batch, model_gnn.hparams["hard_cuts"])
        # batch = scale_features(batch, model_gnn.hparams)

        if self.model_gnn.hparams["edge_features"] is not None:
            batch = add_edge_features(
                batch, self.model_gnn.hparams
            )  # scaling must be done before adding features
        batch = batch.to(self.device)
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
        running_time.extend(((end - start), gpu_time))
        if self.hparams["debug"] is True:
            print("Preprocess GNN: ", ((end - start), gpu_time))

        # print(batch.edge_index.size(1))
        running_time.append(batch.edge_index.size(1))

        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()
        if self.device == "cuda":
            starter.record()  # gpu

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                batch.scores = torch.sigmoid(self.model_gnn(batch))
        max_memory_py = torch.cuda.max_memory_allocated(self.device) / 1024**3
        # max_memory_py = stats_pool_memory_resource.allocation_counts['peak_bytes'] / 1024**3
        # max_memory_py = 0
        if self.hparams["debug"] is True:
            print(f"Maximum memory allocated on {self.device}: {max_memory_py} GB")

        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
        running_time.extend(((end - start), gpu_time))
        if self.hparams["debug"] is True:
            print("GNN: ", ((end - start), gpu_time))

        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()

        if self.device == "cuda":
            starter.record()  # gpu

        batch.labels = build_tracks_cc(batch, self.config_tbi["score_cut_cc"])
        # batch = _build_tracks_one_evt(batch)

        # tracking_efficiency(graphs, config_tbe)
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
            gpu_time_event = starter_event.elapsed_time(ender) / 1000.0
        end = time.time()

        running_time.extend(((end - start), gpu_time))
        if self.hparams["debug"] is True:
            print("Tracking: ", ((end - start), gpu_time))
        running_time.extend(((end - start_event), gpu_time_event))
        if self.hparams["debug"] is True:
            print("Total per event: ", ((end - start_event), gpu_time_event))
        # max_memory_py = stats_pool_memory_resource.allocation_counts['peak_bytes'] / 1024**3
        # max_memory_py = 0
        running_time.extend([max_memory_py])
        gc.collect()
        torch.cuda.empty_cache()
        mm_time_ind = []
        return batch, running_time, mm_time_ind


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


def save_results(list1, resultsDF):
    """
    Save results to a file
    """
    df1 = pd.DataFrame(
        list1,
        columns=[
            "event_id",
            "#nodes",
            "MM",
            "MM_gpu",
            "Pre",
            "Pre_gpu",
            "#edges",
            "GNN",
            "GNN_gpu",
            "Track",
            "Track_gpu",
            "Total",
            "Total_gpu",
            "MemoryPyT",
        ],
    )
    # df2 = pd.DataFrame(list2, columns=['merge',"doublet","doublet2","triplet","concat","get y","max_memory"])
    # resultsIter = pd.concat([df1 , df2], axis=1)
    # resultsDF = pd.concat([resultsDF, resultsIter], axis=0)
    resultsDF = df1
    return resultsDF
