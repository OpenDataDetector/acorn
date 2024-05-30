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

# 3rd party imports
import os
import logging
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.utils import subgraph as subgraph
from skimage.util import map_array

try:
    import cudf
except ImportError:
    logging.warning("cuDF not found, using pandas instead")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Local imports
from ..graph_construction_stage import GraphConstructionStage
from . import utils


class PyModuleMap(GraphConstructionStage):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the PyModuleMap - a python implementation of the Triplet Module Map.
        """
        self.hparams = hparams
        self.use_pyg = True
        self.use_csv = True
        self.gpu_available = torch.cuda.is_available()
        if self.gpu_available:
            self.device = "cuda"
        else:
            self.device = "cpu"

        # Logging config
        self.log = logging.getLogger("PyModuleMap")
        log_level = (
            self.hparams["log_level"].upper()
            if "log_level" in self.hparams
            else "WARNING"
        )

        if log_level == "WARNING":
            self.log.setLevel(logging.WARNING)
        elif log_level == "INFO":
            self.log.setLevel(logging.INFO)
        elif log_level == "DEBUG":
            self.log.setLevel(logging.DEBUG)
        else:
            raise ValueError(f"Unknown logging level {log_level}")

    def to(self, device):
        return self

    def load_module_map(self):
        """
        Load in the module map dataframe. Should be in CSV format.
        """

        module_map_filename = self.hparams["module_map_path"]

        self.log.info(f"Loading module map from {module_map_filename}")

        if module_map_filename.endswith(".root"):
            self.MM = utils.load_module_map_uproot(self.hparams["module_map_path"])
        elif module_map_filename.endswith(".csv") or module_map_filename.endswith(
            ".txt"
        ):
            names = [
                "mid_1",
                "mid_2",
                "mid_3",
                "occurence",
                "z0max_12",
                "z0min_12",
                "dphimax_12",
                "dphimin_12",
                "phiSlopemax_12",
                "phiSlopemin_12",
                "detamax_12",
                "detamin_12",
                "z0max_23",
                "z0min_23",
                "dphimax_23",
                "dphimin_23",
                "phiSlopemax_23",
                "phiSlopemin_23",
                "detamax_23",
                "detamin_23",
                "diff_dzdr_max",
                "diff_dzdr_min",
                "diff_dydx_max",
                "diff_dydx_min",
            ]
            self.MM = pd.read_csv(
                self.hparams["module_map_path"],
                names=names,
                header=None,
                delim_whitespace=True,
            )
        else:
            raise ValueError(
                "Unsupported module map file extension, should be .root, .txt or .csv"
            )

        self.MM_1, self.MM_2, self.MM_triplet = self.get_module_features(self.MM)

        if self.gpu_available:
            self.MM_1 = cudf.from_pandas(self.MM_1)
            self.MM_2 = cudf.from_pandas(self.MM_2)
            self.MM_triplet = cudf.from_pandas(self.MM_triplet)

    def build_graphs(self, dataset, data_name):
        """
        Build the graphs for the data.
        """
        self.load_module_map()
        output_dir = os.path.join(self.hparams["stage_dir"], data_name)
        os.makedirs(output_dir, exist_ok=True)
        self.log.info(f"Building graphs for {data_name}")

        for graph, _, truth in tqdm(dataset):
            if graph is None:
                continue
            if os.path.exists(os.path.join(output_dir, f"event{graph.event_id}.pyg")):
                print(f"Graph {graph.event_id} already exists, skipping...")
                continue

            graph = self.build_graph(graph, truth)
            torch.save(graph, os.path.join(output_dir, f"event{graph.event_id}.pyg"))

    def build_graph(self, graph, truth):
        """
        Build the graph for the data.
        """

        doRegion = self.hparams["doRegion"] if "doRegion" in self.hparams else False
        doModuleRegion = (
            self.hparams["doModuleRegion"]
            if "doModuleRegion" in self.hparams
            else False
        )
        allHits = self.hparams["allHits"] if "allHits" in self.hparams else False

        # allHits = True, will pull all the hits from the CSVs
        # allHits = False, will only use hits from the pyg built from data_reading_stage
        # If you did not do regionalization in the data_reading_stage you can do it here with doRegion and doModuleRegion flags

        if allHits:
            hits = (
                cudf.from_pandas(truth.copy()) if self.gpu_available else truth.copy()
            )
            hits = self.get_hit_features(hits)
        else:
            hits = cudf.from_pandas(
                pd.DataFrame(
                    {
                        "hid": graph.hit_id,
                        "mid": graph.module_id,
                        "r": graph.r,
                        "x": graph.x,
                        "y": graph.y,
                        "z": graph.z,
                        "eta": graph.eta,
                        "phi": graph.phi,
                    }
                )
            )

        merged_hits_1 = hits.merge(
            self.MM_1, how="inner", left_on="mid", right_on="mid_2"
        ).to_pandas()  # .drop(columns="mid")
        merged_hits_2 = hits.merge(
            self.MM_2, how="inner", left_on="mid", right_on="mid_2"
        ).to_pandas()  # .drop(columns="mid")

        doublet_edges_1 = self.get_doublet_edges(
            hits, merged_hits_1, "mid", "mid_1", first_doublet=True
        )
        doublet_edges_1 = doublet_edges_1[
            [
                "hid_1",
                "hid_2",
                "mid_1",
                "mid_2",
                "mid_3",
                "x_1",
                "x_2",
                "y_1",
                "y_2",
                "r_1",
                "r_2",
                "z_1",
                "z_2",
            ]
        ]

        doublet_edges_2 = self.get_doublet_edges(
            hits, merged_hits_2, "mid", "mid_3", first_doublet=False
        )
        doublet_edges_2 = doublet_edges_2[
            [
                "hid_1",
                "hid_2",
                "mid_1",
                "mid_2",
                "mid_3",
                "x_2",
                "y_2",
                "r_2",
                "z_2",
            ]
        ].rename(
            columns={
                "hid_1": "hid_2",
                "hid_2": "hid_3",
                "x_2": "x_3",
                "y_2": "y_3",
                "r_2": "r_3",
                "z_2": "z_3",
            }
        )
        doublet_edges_2 = doublet_edges_2.merge(
            self.MM_triplet,
            how="inner",
            left_on=["mid_1", "mid_2", "mid_3"],
            right_on=["mid_1", "mid_2", "mid_3"],
        )

        triplet_edges = doublet_edges_1.merge(
            doublet_edges_2,
            how="inner",
            left_on=["mid_1", "hid_2", "mid_3"],
            right_on=["mid_1", "hid_2", "mid_3"],
            suffixes=("_1", "_2"),
        )
        triplet_edges = self.apply_triplet_cuts(triplet_edges)

        if self.gpu_available:
            doublet_edges = cudf.concat(
                [
                    triplet_edges[["hid_1", "hid_2"]],
                    triplet_edges[["hid_2", "hid_3"]].rename(
                        columns={"hid_2": "hid_1", "hid_3": "hid_2"}
                    ),
                ]
            )
            doublet_edges = doublet_edges.to_pandas()
        else:
            doublet_edges = pd.concat(
                [
                    triplet_edges[["hid_1", "hid_2"]],
                    triplet_edges[["hid_2", "hid_3"]].rename(
                        columns={"hid_2": "hid_1", "hid_3": "hid_2"}
                    ),
                ]
            )

        doublet_edges = doublet_edges.drop_duplicates()
        graph.edge_index = torch.tensor(doublet_edges.values.T, dtype=torch.long)
        y, truth_map = utils.graph_intersection(
            graph.edge_index.to(device),
            graph.track_edges.to(device),
            return_y_pred=True,
            return_truth_to_pred=True,
        )
        graph.y = y.cpu()
        graph.truth_map = truth_map.cpu()

        hit_features = [
            "hit_id",
            "x",
            "z",
            "r",
            "phi",
            "eta",
            "region",
            "module_id",
            "cluster_x_1",
            "cluster_y_1",
            "cluster_z_1",
            "cluster_x_2",
            "cluster_y_2",
            "cluster_z_2",
            "cluster_r_1",
            "cluster_r_2",
            "cluster_eta_1",
            "cluster_eta_2",
            "cluster_phi_1",
            "cluster_phi_2",
            "norm_x_1",
            "norm_y_1",
            "norm_z_1",
            "norm_x_2",
            "norm_y_2",
            "norm_z_2",
            "eta_angle_1",
            "phi_angle_1",
            "eta_angle_2",
            "phi_angle_2",
        ]
        track_features = [
            "pt",
            "nhits",
            "primary",
            "radius",
            "pdgId",
            "particle_id",
            "eta_particle",
            "redundant_split_edges",
            "truth_map",
        ]

        if doRegion:
            # For each hit in hits: determine whether it is in TestRegion0 based on z/phi spread
            # For hit inside TestRegion0: flag true | else: flag false
            in_region = []
            region_nodes = []
            d0_low = -0.002  # in m
            d0_high = 0.002  # in m
            z0_low = -0.150  # in m
            z0_high = 0.150  # in m
            q_low = -1.0  # q/pT in 1/GeV
            q_high = 1.0  # q/pT in 1/GeV
            A = 0.3  # in GeV
            rho_low = 1 / (2.0 * A * q_low)
            rho_high = 1 / (2.0 * A * q_high)

            # These can be changed to be a different area
            # Additionally, we can pass the module_ids for modules inside this region instead of direct eta/phi regions
            phi_region_low = 0.3
            phi_region_high = 0.5
            eta_region_low = 0.1
            eta_region_high = 0.3
            theta_region_low = 2.0 * np.arctan(np.exp(-1.0 * eta_region_low))
            theta_region_high = 2.0 * np.arctan(np.exp(-1.0 * eta_region_high))

            # I want a list of True/False based on whether the z and phi values from z_vals and phi_vals fit inside the z and phi spread vals

            for i in range(len(graph.x)):
                r = graph.r[i].numpy() / 1000.0
                z = graph.z[i].numpy() / 1000.0
                phi = graph.phi[i].numpy()

                z_low = z0_low + 2.0 * rho_low * 1.0 / np.tan(
                    theta_region_low
                ) * np.arcsin(r / (2.0 * rho_low))
                z_high = z0_high + 2.0 * rho_high * 1.0 / np.tan(
                    theta_region_high
                ) * np.arcsin(r / (2.0 * rho_high))
                phi_low = phi_region_low + np.arcsin(r / (2.0 * rho_low)) + d0_low / r
                phi_high = (
                    phi_region_high + np.arcsin(r / (2.0 * rho_high)) + d0_high / r
                )

                # If the node is inside the new r/phi region, record the node index to use for subgraph construction
                if (z >= z_low) & (z < z_high) & (phi >= phi_low) & (phi < phi_high):
                    in_region.append(True)
                else:
                    in_region.append(False)

            for i in range(len(region)):
                if in_region[i] is True:
                    region_nodes.append(i)

            if len(region_nodes) != 0:
                subset = torch.tensor(region_nodes)
                edge_attributes_list = []
                track_attributes_list = []

                for i in range(len(graph.y)):
                    edge_attributes_list.append(i)
                edge_attributes = torch.tensor(edge_attributes_list)

                for i in range(len(graph.truth_map)):
                    track_attributes_list.append(i)
                track_attributes = torch.tensor(track_attributes_list)

                region_edge_index, region_edge_attributes = subgraph(
                    subset,
                    graph.edge_index,
                    edge_attributes,
                    num_nodes=len(graph.x),
                    relabel_nodes=True,
                )
                region_track_edges, region_track_attributes = subgraph(
                    subset,
                    graph.track_edges,
                    track_attributes,
                    num_nodes=len(graph.x),
                    relabel_nodes=True,
                )

                graph.edge_index = region_edge_index
                graph.y = graph.y[region_edge_attributes]
                graph.track_edges = region_track_edges

            for feature in hit_features:
                graph[feature] = graph[feature][in_region]

            for feature in track_features:
                graph[feature] = graph[feature][region_track_attributes.numpy()]

            # Re-indexing the graph.truth_map so that the index points to the correct edges
            old_edge_values = region_edge_attributes.numpy()
            new_edge_values = np.arange(0, len(old_edge_values))
            old_edge_values = np.append(old_edge_values, -1)
            new_edge_values = np.append(new_edge_values, -1)

            relabeled_truth_map = map_array(
                graph.truth_map.numpy(), old_edge_values, new_edge_values
            )
            graph.truth_map = torch.tensor(relabeled_truth_map)

        if doModuleRegion:
            # This is a list of modules built from my own searching for modules with hits inside testRegion0
            # This can be modified for a different region later
            list_modules = [
                144141576354922496,
                144145974401433600,
                144150372447944704,
                144154770494455808,
                144159168540966912,
                144163566587478016,
                144172362680500224,
                144176760727011328,
                144185556820033536,
                144414255238610944,
                144418653285122048,
                144423051331633152,
                144427449378144256,
                144431847424655360,
                144436245471166464,
                144440643517677568,
                144445041564188672,
                144453837657210880,
                144458235703721984,
                144462633750233088,
                144467031796744192,
                144471429843255296,
                144475827889766400,
                144480225936277504,
                144484623982788608,
                162446245934137344,
                162450643980648448,
                162455042027159552,
                162459440073670656,
                162468236166692864,
                162472634213203968,
                162477032259715072,
                162481430306226176,
                162485828352737280,
                162727720910848000,
                162732118957359104,
                162736517003870208,
                162740915050381312,
                162749711143403520,
                162754109189914624,
                162758507236425728,
                162762905282936832,
                162767303329447936,
                180460644443619328,
                180465042490130432,
                180469440536641536,
                180473838583152640,
                180482634676174848,
                180487032722685952,
                180491430769197056,
                180495828815708160,
                180500226862219264,
                180742119420329984,
                180746517466841088,
                180750915513352192,
                180755313559863296,
                180764109652885504,
                180768507699396608,
                180772905745907712,
                180777303792418816,
                180781701838929920,
                181023594397040640,
                181027992443551744,
                181032390490062848,
                181036788536573952,
                181045584629596160,
                181049982676107264,
                181054380722618368,
                181058778769129472,
                181063176815640576,
                198479440999612416,
                198501431232167936,
                198760915976323072,
                198765314022834176,
                198769712069345280,
                198778508162367488,
                198782906208878592,
                198787304255389696,
                198791702301900800,
                198796100348411904,
                198800498394923008,
                199037992906522624,
                199042390953033728,
                199046788999544832,
                199051187046055936,
                199059983139078144,
                199064381185589248,
                199068779232100352,
                199073177278611456,
                199077575325122560,
                199081973371633664,
                199319467883233280,
                199323865929744384,
                199328263976255488,
                199332662022766592,
                199341458115788800,
                199345856162299904,
                199350254208811008,
                199354652255322112,
                199359050301833216,
                216775314485805056,
                216784110578827264,
                216792906671849472,
                216797304718360576,
                216801702764871680,
                216806100811382784,
                216810498857893888,
                216814896904404992,
                217056789462515712,
                217061187509026816,
                217065585555537920,
                217074381648560128,
                217078779695071232,
                217083177741582336,
                217087575788093440,
                217091973834604544,
                217096371881115648,
                217338264439226368,
                217342662485737472,
                217347060532248576,
                217355856625270784,
                217360254671781888,
                217364652718292992,
                217369050764804096,
                217373448811315200,
                217377846857826304,
                217619739415937024,
                217624137462448128,
                217628535508959232,
                217637331601981440,
                217641729648492544,
                217646127695003648,
                217650525741514752,
                217654923788025856,
                217659321834536960,
                720641911076945920,
                720646309123457024,
                720650707169968128,
                720769454425767936,
                720773852472279040,
                720782648565301248,
                720787046611812352,
                720791444658323456,
                720910191914123264,
                720914589960634368,
                720923386053656576,
                720927784100167680,
                720932182146678784,
                738647513493405696,
                738656309586427904,
                738660707632939008,
                738665105679450112,
                738669503725961216,
                738788250981761024,
                738797047074783232,
                738801445121294336,
                738805843167805440,
                738810241214316544,
                738928988470116352,
                738937784563138560,
                738942182609649664,
                738946580656160768,
                738950978702671872,
                739069725958471680,
                739078522051493888,
                739082920098004992,
                739087318144516096,
                739091716191027200,
                739210463446827008,
                739219259539849216,
                739223657586360320,
                739228055632871424,
                739232453679382528,
                756670708095909888,
                756679504188932096,
                756683902235443200,
                756802649491243008,
                756811445584265216,
                756815843630776320,
                756820241677287424,
                756824639723798528,
                756943386979598336,
                756952183072620544,
                756956581119131648,
                756960979165642752,
                756965377212153856,
                757084124467953664,
                757092920560975872,
                757097318607486976,
                757101716653998080,
                757106114700509184,
                757224861956308992,
                757233658049331200,
                757238056095842304,
                757242454142353408,
                757246852188864512,
                757365599444664320,
                757374395537686528,
                757378793584197632,
                757383191630708736,
                757387589677219840,
                757506336933019648,
                757515133026041856,
                757519531072552960,
                757528327165575168,
                774676310512369664,
                774685106605391872,
                774693902698414080,
                774825844093747200,
                774839038233280512,
                774843436279791616,
                774966581582102528,
                774970979628613632,
                774975377675124736,
                774979775721635840,
                774984173768146944,
                775111717116968960,
                775116115163480064,
                775120513209991168,
                775124911256502272,
                775248056558813184,
                775252454605324288,
                775256852651835392,
                775261250698346496,
                775265648744857600,
                775379997954146304,
                775388794047168512,
                775393192093679616,
                775397590140190720,
                775529531535523840,
                775533929582034944,
                775542725675057152,
                775547123721568256,
                775661472930856960,
                775670269023879168,
                775674667070390272,
                775679065116901376,
                775687861209923584,
                775802210419212288,
                775811006512234496,
                775819802605256704,
                775824200651767808,
                775956142047100928,
                775969336186634240,
                144198750959566848,
                198756517929811968,
                199363448348344320,
                216779712532316160,
                720628716937412608,
                720633114983923712,
                756661912002887680,
                774689504651902976,
                774698300744925184,
                774702698791436288,
                774817048000724992,
                774834640186769408,
                774957785489080320,
                775098522977435648,
                775107319070457856,
                775239260465790976,
                775401988186701824,
                775406386233212928,
                775538327628546048,
                775683463163412480,
                775815404558745600,
                775828598698278912,
                775960540093612032,
                784681866325131264,
                144181158773522432,
                144194352913055744,
                774830242140258304,
                775951744000589824,
                144189954866544640,
                144203149006077952,
                757523929119064064,
                775520735442501632,
                784677468278620160,
                144137178308411392,
                198505829278679040,
                775964938140123136,
                775942947907567616,
                756675106142420992,
                784695060464664576,
                198483839046123520,
                784686264371642368,
                198497033185656832,
                784690662418153472,
                198488237092634624,
                198514625371701248,
                198519023418212352,
                784668672185597952,
                198510227325190144,
                144132780261900288,
                198475042953101312,
            ]
            in_region = []
            region_nodes = []

            for i in range(len(graph.x)):
                if len(np.where(graph.module_id[i].numpy() == list_modules)[0]) != 0:
                    in_region.append(True)
                else:
                    in_region.append(False)

            for i in range(len(in_region)):
                if in_region[i] is True:
                    region_nodes.append(i)

            if len(region_nodes) != 0:
                subset = torch.tensor(region_nodes)
                edge_attributes_list = []
                track_attributes_list = []

                for j in range(len(graph.y)):
                    edge_attributes_list.append(j)
                edge_attributes = torch.tensor(edge_attributes_list)

                for j in range(len(graph.truth_map)):
                    track_attributes_list.append(j)
                track_attributes = torch.tensor(track_attributes_list)

                region_edge_index, region_edge_attributes = subgraph(
                    subset,
                    graph.edge_index,
                    edge_attributes,
                    num_nodes=len(graph.x),
                    relabel_nodes=True,
                )
                region_track_edges, region_track_attributes = subgraph(
                    subset,
                    graph.track_edges,
                    track_attributes,
                    num_nodes=len(graph.x),
                    relabel_nodes=True,
                )

                graph.edge_index = region_edge_index
                graph.y = graph.y[region_edge_attributes]
                graph.track_edges = region_track_edges

            for feature in hit_features:
                graph[feature] = graph[feature][in_region]

            for feature in track_features:
                graph[feature] = graph[feature][region_track_attributes.numpy()]

            # Re-indexing the graph.truth_map so that the index points to the correct edges
            old_edge_values = region_edge_attributes.numpy()
            new_edge_values = np.arange(0, len(old_edge_values))
            old_edge_values = np.append(old_edge_values, -1)
            new_edge_values = np.append(new_edge_values, -1)

            relabeled_truth_map = map_array(
                graph.truth_map.numpy(), old_edge_values, new_edge_values
            )
            graph.truth_map = torch.tensor(relabeled_truth_map)

        return graph

    def get_hit_features(self, hits):
        hits = hits.rename(columns={"hit_id": "hid", "module_id": "mid"})
        hits["r"] = np.sqrt(hits.x**2 + hits.y**2)
        hits["z"] = hits.z
        hits["eta"] = self.calc_eta(hits.r, hits.z)
        hits["phi"] = np.arctan2(hits.y, hits.x)

        # Drop all other columns
        hits = hits[["hid", "mid", "r", "x", "y", "z", "eta", "phi"]]
        return hits

    @staticmethod
    def calc_eta(r, z):
        theta = np.arctan2(r, z)
        return -1.0 * np.log(np.tan(theta / 2.0))

    def get_doublet_edges(
        self, hits, merged_hits, left_merge, right_merge, first_doublet=True
    ):
        """
        Get the doublet edges for the merged hits.
        """
        suffixes = ("_1", "_2") if first_doublet else ("_2", "_1")
        doublet_edges = []

        # Print memory usage with cudf
        # print(f"Memory usage 1: {merged_hits.memory_usage(deep=True).sum() / 1e9} GB")

        for batch_idx in np.arange(0, merged_hits.shape[0], self.batch_size):
            start_idx, end_idx = batch_idx, batch_idx + self.batch_size
            # subset_edges = hits.merge(merged_hits.iloc[start_idx:end_idx], how="inner", left_on=left_merge, right_on=right_merge, suffixes=suffixes)
            # print(f"Memory usage a: {subset_edges.memory_usage(deep=True).sum() / 1e9} GB")
            subset_merged = cudf.from_pandas(merged_hits.iloc[start_idx:end_idx])
            subset_edges = hits.merge(
                subset_merged,
                how="inner",
                left_on=left_merge,
                right_on=right_merge,
                suffixes=suffixes,
            )
            subset_edges = self.apply_doublet_cuts(subset_edges, first_doublet)
            # print(f"Memory usage b: {subset_edges.memory_usage(deep=True).sum() / 1e9} GB")
            doublet_edges.append(subset_edges)
            # print(f"Memory usage c: {subset_edges.memory_usage(deep=True).sum() / 1e9} GB")
            # Delete everything
            del subset_edges

        # print(f"Memory usage 2: {merged_hits.memory_usage(deep=True).sum() / 1e9} GB")

        return (
            cudf.concat(doublet_edges)
            if isinstance(doublet_edges[0], cudf.DataFrame)
            else pd.concat(doublet_edges)
        )

    @staticmethod
    def get_module_features(MM):
        cols_1 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "z0max_12",
            "z0min_12",
            "dphimax_12",
            "dphimin_12",
            "phiSlopemax_12",
            "phiSlopemin_12",
            "detamax_12",
            "detamin_12",
        ]
        MM_ids_1 = MM[cols_1]

        cols_2 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "z0max_23",
            "z0min_23",
            "dphimax_23",
            "dphimin_23",
            "phiSlopemax_23",
            "phiSlopemin_23",
            "detamax_23",
            "detamin_23",
        ]
        MM_ids_2 = MM[cols_2]

        cols_3 = [
            "mid_1",
            "mid_2",
            "mid_3",
            "diff_dzdr_max",
            "diff_dzdr_min",
            "diff_dydx_max",
            "diff_dydx_min",
        ]
        MM_triplet = MM[cols_3]

        return MM_ids_1, MM_ids_2, MM_triplet

    def get_deltas(self, hits):
        delta_eta = hits.eta_1 - hits.eta_2
        delta_z = hits.z_2 - hits.z_1
        delta_r = hits.r_2 - hits.r_1

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)

        z0 = hits.z_1 - (hits.r_1 * delta_z / delta_r)

        phi_slope = delta_phi / delta_r

        return delta_eta, delta_phi, z0, phi_slope

    @staticmethod
    def reset_angle(angles):
        angles[angles > np.pi] = angles[angles > np.pi] - 2 * np.pi
        angles[angles < -np.pi] = angles[angles < -np.pi] + 2 * np.pi

        return angles

    def apply_doublet_cuts(self, hits, first_doublet=True):
        suffix = "12" if first_doublet else "23"

        delta_eta = hits.eta_1 - hits.eta_2
        eta_mask = (delta_eta < hits[f"detamax_{suffix}"]) & (
            delta_eta > hits[f"detamin_{suffix}"]
        )

        hits = hits[eta_mask]

        delta_z = hits.z_2 - hits.z_1
        delta_r = hits.r_2 - hits.r_1
        z0 = hits.z_1 - (hits.r_1 * delta_z / delta_r)

        r_z_mask = (z0 < hits[f"z0max_{suffix}"]) & (z0 > hits[f"z0min_{suffix}"])
        hits = hits[r_z_mask]

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)

        phi_mask = (delta_phi < hits[f"dphimax_{suffix}"]) & (
            delta_phi > hits[f"dphimin_{suffix}"]
        )
        hits = hits[phi_mask]

        delta_phi = hits.phi_2 - hits.phi_1
        delta_phi = self.reset_angle(delta_phi)
        delta_r = hits.r_2 - hits.r_1
        phi_slope = delta_phi / delta_r
        phi_slope_mask = (phi_slope < hits[f"phiSlopemax_{suffix}"]) & (
            phi_slope > hits[f"phiSlopemin_{suffix}"]
        )

        hits = hits[phi_slope_mask]

        return hits

    @staticmethod
    def apply_triplet_cuts(triplet_edges):
        dy_12 = triplet_edges.y_2 - triplet_edges.y_1
        dy_23 = triplet_edges.y_2 - triplet_edges.y_3
        dx_12 = triplet_edges.x_1 - triplet_edges.x_2
        dx_23 = triplet_edges.x_2 - triplet_edges.x_3
        diff_dydx = dy_12 / dx_12 - dy_23 / dx_23
        diff_dydx[(dx_12 == 0) & (dx_23 == 0)] = 0

        dydz_mask = (diff_dydx < triplet_edges.diff_dydx_max) & (
            diff_dydx > triplet_edges.diff_dydx_min
        )
        triplet_edges = triplet_edges[dydz_mask]

        dz_12 = triplet_edges.z_2 - triplet_edges.z_1
        dz_23 = triplet_edges.z_3 - triplet_edges.z_2
        dr_12 = triplet_edges.r_2 - triplet_edges.r_1
        dr_23 = triplet_edges.r_3 - triplet_edges.r_2

        diff_dzdr = dz_12 / dr_12 - dz_23 / dr_23
        diff_dzdr[(dr_12 == 0) & (dr_23 == 0)] = 0

        dzdr_mask = (diff_dzdr < triplet_edges.diff_dzdr_max) & (
            diff_dzdr > triplet_edges.diff_dzdr_min
        )
        triplet_edges = triplet_edges[dzdr_mask]

        return triplet_edges

    # TODO: Refactor the apply_triplet_cuts function to use this function
    @staticmethod
    def get_triplet_mask(triplet_edges, feats_A, feats_B, feats_min_max):
        dA_12 = triplet_edges[feats_A[1]] - triplet_edges[feats_A[0]]
        dA_23 = triplet_edges[feats_A[1]] - triplet_edges[feats_A[2]]
        dB_12 = triplet_edges[feats_B[1]] - triplet_edges[feats_B[0]]
        dB_23 = triplet_edges[feats_B[1]] - triplet_edges[feats_B[2]]
        diff_dAdB = dA_12 / dB_12 - dA_23 / dB_23
        diff_dAdB[(dB_12 == 0) & (dB_23 == 0)] = 0

        return (diff_dAdB < triplet_edges[feats_min_max[1]]) & (
            diff_dAdB > triplet_edges[feats_min_max[0]]
        )

    @property
    def batch_size(self):
        return self.hparams["batch_size"] if "batch_size" in self.hparams else int(1e6)
