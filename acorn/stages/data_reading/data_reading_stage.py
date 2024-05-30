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

import numpy as np
import pandas as pd
import yaml
from typing import Union
import glob
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from functools import partial
import re
from itertools import chain, product, combinations
from torch_geometric.data import Data
import torch
import warnings
import logging


class EventReader:
    """
    A general class for reading simulated particle collision events from a set of files. Several convenience utilities are built in,
    and conversion to CSV and Pytorch Geometric data objects is enforced. However the reading of the input files is left up to the user.
    It is expected that general usage is, e.g.
    AthenaReader(path/to/files), which consists of:
    1. Raw files -> CSV
    2. CSV -> PyG data objects
    """

    def __init__(self, config):
        self.files = None
        if isinstance(config, dict):
            self.config = config
        elif isinstance(config, str):
            self.config = yaml.load(open(config, "r"), Loader=yaml.FullLoader)
        else:
            raise NotImplementedError

        # Logging config
        self.log = logging.getLogger("EventReader")
        log_level = (
            self.config["log_level"].upper()
            if "log_level" in self.config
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

        self.log.info(
            "Using log level {}".format(
                logging.getLevelName(self.log.getEffectiveLevel())
            )
        )

    @classmethod
    def infer(cls, config):
        """
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        It assumes a set of basic steps. These are:
        1. Convert to CSV - This should be implemented by the user
        2. Convert to PyG
        """

        reader = cls(config)
        reader.convert_to_csv()
        reader._test_csv_conversion()
        reader._convert_to_pyg()
        reader._test_pyg_conversion()

        return reader

    def convert_to_csv(self):
        """
        Convert the full set of Athena events to CSV. This produces files in /trainset, /valset and /testset to ensure no overlaps.
        """

        for dataset, dataset_name in zip(
            [self.trainset, self.valset, self.testset],
            ["trainset", "valset", "testset"],
        ):
            if dataset is not None:
                self._build_all_csv(dataset, dataset_name)

    def _build_all_csv(self, dataset, dataset_name):
        output_dir = os.path.join(self.config["stage_dir"], dataset_name)
        os.makedirs(output_dir, exist_ok=True)

        # Build CSV files, optionally with multiprocessing
        max_workers = self.config.get("max_workers", 1)
        if max_workers != 1:
            process_map(
                partial(self._build_single_csv, output_dir=output_dir),
                dataset,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Building {dataset_name} CSV files",
            )
        else:
            for event in tqdm(dataset, desc=f"Building {dataset_name} CSV files"):
                self._build_single_csv(event, output_dir=output_dir)

    def _build_single_csv(self, event, output_dir=None):
        """
        This is the user's responsibility. It should take a single event and convert it to CSV.
        """
        raise NotImplementedError

    def _test_pyg_conversion(self):
        """
        This is called after the base class has finished processing the hits, particles and tracks.
        TODO: Implement some tests!
        """
        pass

    def _convert_to_pyg(self):
        for dataset_name in ["trainset", "valset", "testset"]:
            self._build_all_pyg(dataset_name)

    def _build_single_pyg_event(self, event, output_dir=None):
        # Trick to make all workers are using separate CPUs
        # https://stackoverflow.com/questions/15639779/why-does-multiprocessing-use-only-a-single-core-after-i-import-numpy
        os.sched_setaffinity(0, range(1000))

        event_id = event["event_id"]

        if os.path.exists(os.path.join(output_dir, f"event{event_id}-graph.pyg")):
            print(f"Graph {event_id} already exists, skipping...")
            return

        particles = pd.read_csv(event["particles"])
        particles = particles.rename(columns={"eta": "eta_particle"})
        hits = pd.read_csv(event["truth"])
        hits, particles = self._merge_particles_to_hits(hits, particles)
        hits = self._add_handengineered_features(hits)
        hits = self._clean_noise_duplicates(hits)
        tracks, track_features, hits = self._build_true_tracks(hits)
        hits, particles, tracks = self._custom_processing(hits, particles, tracks)
        graph = self._build_graph(hits, tracks, track_features, event_id)
        self._save_pyg_data(graph, output_dir, event_id)

    def _build_all_pyg(self, dataset_name):
        stage_dir = os.path.join(self.config["stage_dir"], dataset_name)
        csv_events = self.get_file_names(
            stage_dir, filename_terms=["particles", "truth"]
        )
        if len(csv_events) == 0:
            warnings.warn(f"No event found in {stage_dir}")
            return
        max_workers = (
            self.config["max_workers"] if "max_workers" in self.config else None
        )
        if max_workers != 1:
            process_map(
                partial(self._build_single_pyg_event, output_dir=stage_dir),
                csv_events,
                max_workers=max_workers,
                chunksize=1,
                desc=f"Building {dataset_name} graphs",
            )
        else:
            for event in tqdm(csv_events, desc=f"Building {dataset_name} graphs"):
                self._build_single_pyg_event(event, output_dir=stage_dir)

    def _build_graph(self, hits, tracks, track_features, event_id):
        """
        Builds a PyG data object from the hits, particles and tracks.
        """

        doRegion = self.config["doRegion"] if "doRegion" in self.config else False
        doModuleRegion = (
            self.config["doModuleRegion"] if "doModuleRegion" in self.config else False
        )

        # If both doRegion and doModuleRegion are False (or not specified in the config file)
        # Then the default approach is to build_graph with ALL hits - no regions

        if doRegion:
            # For each hit in hits: determine whether it is in TestRegion0 based on z/phi spread
            # For hit inside TestRegion0: flag true | else: flag false
            in_region = []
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
            phi_region_low = 0.3
            phi_region_high = 0.5
            eta_region_low = 0.1
            eta_region_high = 0.3
            theta_region_low = 2.0 * np.arctan(np.exp(-1.0 * eta_region_low))
            theta_region_high = 2.0 * np.arctan(np.exp(-1.0 * eta_region_high))

            # I want a list of True/False based on whether the z and phi values from z_vals and phi_vals fit inside the z and phi spread vals

            for i in range(len(hits["r"])):
                r = hits["r"][i] / 1000.0
                z = hits["z"][i] / 1000.0
                phi = hits["phi"][i]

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

            # Only keep hits that are inside TestRegion0
            # Then build the graph using these hits
            hits = hits[in_region]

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

            for i in range(len(hits["r"])):
                if len(np.where(hits["module_id"][i] == list_modules)[0]) != 0:
                    in_region.append(True)
                else:
                    in_region.append(False)

            hits = hits[in_region]

        graph = Data()
        for feature in set(self.config["feature_sets"]["hit_features"]).intersection(
            set(hits.columns)
        ):
            graph[feature] = torch.from_numpy(hits[feature].values)

        graph.track_edges = torch.from_numpy(tracks)
        for feature in set(self.config["feature_sets"]["track_features"]).intersection(
            set(track_features.keys())
        ):
            graph[feature] = torch.from_numpy(track_features[feature])

        # Add config dictionary to the graph object, so every data has a record of how it was built
        graph.config = [self.config]
        graph.event_id = str(event_id)

        return graph

    def _save_pyg_data(self, graph, output_dir, event_id):
        """
        Save the PyG constructed graph
        """
        torch.save(graph, os.path.join(output_dir, f"event{event_id}-graph.pyg"))

    @staticmethod
    def calc_eta(r, z):
        theta = np.arctan2(r, z)
        return -1.0 * np.log(np.tan(theta / 2.0))

    def _merge_particles_to_hits(self, hits, particles):
        """
        Merge the particles and hits dataframes, and add some useful columns. These are defined in the config file.
        This is a bit messy, since Athena, ACTS and TrackML have a variety of different conventions and features for particles.
        """

        if "barcode" in particles.columns:
            particles = particles.assign(
                primary=(particles.barcode < 200000).astype(int)
            )

        if "nhits" not in particles.columns:
            hits["nhits"] = hits.groupby("particle_id")["particle_id"].transform(
                "count"
            )

        assert all(
            vertex in particles.columns for vertex in ["vx", "vy", "vz"]
        ), "Particles must have vertex information!"
        particle_features = self.config["feature_sets"]["track_features"] + [
            "vx",
            "vy",
            "vz",
        ]

        # Get intersection of particle features and the columns in particles
        particle_features = [
            feature for feature in particle_features if feature in particles.columns
        ]

        assert (
            "particle_id" in hits.columns and "particle_id" in particles.columns
        ), "Hits and particles must have a particle_id column!"
        hits = hits.merge(
            particles[particle_features],
            on="particle_id",
            how="left",
        )

        hits["particle_id"] = hits["particle_id"].fillna(0).astype(int)
        hits.loc[hits.particle_id == 0, "nhits"] = -1

        return hits, particles

    @staticmethod
    def _clean_noise_duplicates(hits):
        """
        This handles the case where a hit is assigned to both a particle and noise (e.g. in a ghost spacepoint).
        This is not sensible, so we remove those duplicated noise hits.
        """

        noise_hits = hits[hits.particle_id == 0].drop_duplicates(subset="hit_id")
        signal_hits = hits[hits.particle_id != 0]

        non_duplicate_noise_hits = noise_hits[
            ~noise_hits.hit_id.isin(signal_hits.hit_id)
        ]
        hits = pd.concat([signal_hits, non_duplicate_noise_hits], ignore_index=True)
        # Sort hits by hit_id for ease of processing
        hits = hits.sort_values("hit_id").reset_index(drop=True)

        return hits

    def get_pixel_regions_index(self, hits):
        pixel_regions_index = hits.hardware == "PIXEL"
        return pixel_regions_index

    def _add_handengineered_features(self, hits):
        # Assert that the necessary columns are present in the hits dataframe
        requested_features = self.config["feature_sets"]["hit_features"]

        # Ensure basic geometric features are calculated if configured
        if "r" in requested_features:
            if not all(col in hits.columns for col in ["x", "y"]):
                raise ValueError(
                    "Missing coordinates for calculating 'r'. Required: 'x', 'y'."
                )
            hits["r"] = np.sqrt(hits["x"] ** 2 + hits["y"] ** 2)
        if "phi" in requested_features:
            if not all(col in hits.columns for col in ["x", "y"]):
                raise ValueError(
                    "Missing coordinates for calculating 'phi'. Required: 'x', 'y'."
                )
            hits["phi"] = np.arctan2(hits["y"], hits["x"])
        if "eta" in requested_features:
            if not all(col in hits.columns for col in ["x", "y", "z"]):
                raise ValueError(
                    "Missing coordinates for calculating 'eta'. Required: 'x', 'y', 'z'."
                )
            hits["eta"] = self.calc_eta(hits["r"], hits["z"])

        # Calculate cluster features if the respective coordinates are available
        for i in [1, 2]:  # For each cluster
            for feature in ["r", "phi", "eta"]:
                if f"cluster_{feature}_{i}" in requested_features:
                    required_coords = (
                        ["x", "y"] if feature != "eta" else ["x", "y", "z"]
                    )
                    available_coords = [
                        coord
                        for coord in required_coords
                        if f"{cluster_prefix}{coord}{cluster_postfix}" in hits.columns
                    ]
                    if len(available_coords) != len(required_coords):
                        raise ValueError(
                            f"Missing coordinates for calculating '{cluster_prefix}{feature}{cluster_postfix}'. Required: {', '.join(required_coords)}."
                        )

                    # Calculate 'r' and 'phi' if both 'x' and 'y' are available
                    if feature in ["r", "phi"]:
                        hits[f"cluster_r_{i}"] = np.sqrt(
                            hits[f"cluster_x_{i}"] ** 2 + hits[f"cluster_y_{i}"] ** 2
                        )
                        hits[f"cluster_phi_{i}"] = np.arctan2(
                            hits[f"cluster_y_{i}"],
                            hits[f"cluster_x_{i}"],
                        )

                    # Calculate 'eta' if 'z' is also available
                    if feature == "eta":
                        hits[f"cluster_eta_{i}"] = self.calc_eta(
                            hits[f"cluster_r_{i}"],
                            hits[f"cluster_z_{i}"],
                        )

        # Apply pixel region adjustments if applicable
        pixel_regions_idx = self.get_pixel_regions_index(hits)
        for feature in ["r", "phi", "eta"]:
            for i in [1, 2]:
                if f"cluster_{feature}_{i}" in hits.columns and feature in hits.columns:
                    hits.loc[pixel_regions_idx, f"cluster_{feature}_{i}"] = hits.loc[
                        pixel_regions_idx, feature
                    ]

        return hits

    def _build_true_tracks(self, hits):
        assert all(
            col in hits.columns
            for col in ["particle_id", "hit_id", "x", "y", "z", "vx", "vy", "vz"]
        ), (
            "Need to add (particle_id, hit_id), (x,y,z) and (vx,vy,vz) features to hits"
            " dataframe in custom EventReader class"
        )

        # Sort by increasing distance from production
        hits = hits.assign(
            R=np.sqrt(
                (hits.x - hits.vx) ** 2
                + (hits.y - hits.vy) ** 2
                + (hits.z - hits.vz) ** 2
            )
        )

        signal = hits[(hits.particle_id != 0)]
        signal = signal.sort_values("R").reset_index(drop=False)

        # Group by particle ID
        if "module_columns" not in self.config or self.config["module_columns"] is None:
            module_columns = [
                "barrel_endcap",
                "hardware",
                "layer_disk",
                "eta_module",
                "phi_module",
            ]
        else:
            module_columns = self.config["module_columns"]

        signal_index_list = (
            signal.groupby(
                ["particle_id"] + module_columns,
                sort=False,
            )["index"]
            .agg(lambda x: list(x))
            .groupby(level=0)
            .agg(lambda x: list(x))
        )

        track_index_edges = []
        for row in signal_index_list.values:
            for i, j in zip(row[:-1], row[1:]):
                track_index_edges.extend(list(product(i, j)))

        track_index_edges = np.array(track_index_edges).T
        track_edges = hits.hit_id.values[track_index_edges]

        assert (
            hits[hits.hit_id.isin(track_edges.flatten())].particle_id == 0
        ).sum() == 0, "There are hits in the track edges that are noise"

        track_features = self._get_track_features(hits, track_index_edges, track_edges)

        # Remap
        track_edges, track_features, hits = self.remap_edges(
            track_edges, track_features, hits
        )

        return track_edges, track_features, hits

    def _get_track_features(self, hits, track_index_edges, track_edges):
        track_features = {}
        # There may be track_features in the config that are not in the hits dataframe, so loop over the intersection of the two
        for track_feature in set(
            self.config["feature_sets"]["track_features"]
        ).intersection(set(hits.columns)):
            assert (
                hits[track_feature].values[track_index_edges][0]
                == hits[track_feature].values[track_index_edges][1]
            ).all(), f"Track features must be the same for each side of edge: {track_feature}"
            track_features[track_feature] = hits[track_feature].values[
                track_index_edges[0]
            ]

        if "redundant_split_edges" in self.config["feature_sets"]["track_features"]:
            track_features["redundant_split_edges"] = self._get_redundant_split_edges(
                track_edges, hits, track_features
            )

        return track_features

    def _get_redundant_split_edges(self, track_edges, hits, track_features):
        """
        This is a boolean value of each truth track edge. If true, then the edge is leading to a split cluster, which is not the
        "primary" cluster; that is the cluster that is closest to the true particle production point.
        """

        truth_track_df = pd.concat(
            [
                pd.DataFrame(track_edges.T, columns=["hit_id_0", "hit_id_1"]),
                pd.DataFrame(track_features),
            ],
            axis=1,
        )
        hits_unique = hits.drop_duplicates(subset="hit_id")[
            ["hit_id", "module_id", "R"]
        ]
        truth_track_df = (
            truth_track_df[["hit_id_0", "hit_id_1", "particle_id"]]
            .merge(hits_unique, left_on="hit_id_0", right_on="hit_id", how="left")
            .drop(columns=["hit_id"])
            .merge(hits_unique, left_on="hit_id_1", right_on="hit_id", how="left")
            .drop(columns=["hit_id"])
        )
        primary_cluster_df = truth_track_df.sort_values(
            by=["module_id_y", "R_x", "R_y"]
        ).drop_duplicates(subset=["module_id_y", "particle_id"], keep="first")
        secondary_clusters = ~truth_track_df.index.isin(primary_cluster_df.index)

        return secondary_clusters

    def remap_edges(self, track_edges, track_features, hits):
        """
        Here we do two things:
        1. Remove duplicate hits from the hit list (since a hit is a node and therefore only exists once), and remap the corresponding truth track edge indices
        2. Remove duplicate truth track edges. This is a SMALL simplification for conceptual simplicity,
        but we apply a test to ensure the simplification does not throw away too many duplicate edges.
        """

        unique_hid = np.unique(hits.hit_id)
        hid_mapping = np.zeros(unique_hid.max() + 1).astype(int)
        hid_mapping[unique_hid] = np.arange(len(unique_hid))

        hits = hits.drop_duplicates(subset="hit_id", ignore_index=True).sort_values(
            "hit_id"
        )
        assert (
            hits.hit_id == unique_hid
        ).all(), "If hit IDs are not sequential, this will mess up graph structure!"

        track_edges = hid_mapping[track_edges]

        # Remove duplicate edges
        unique_track_edges, unique_track_edge_indices = np.unique(
            track_edges, axis=1, return_index=True
        )
        track_features = {
            k: v[unique_track_edge_indices] for k, v in track_features.items()
        }

        # This test imposes a limit to how we simplify the graph: We don't allow shared EDGES (i.e. two different particles can share a hit, but not an edge between the same two hits). We want to ensure these are in a tiny minority
        n_shared_edges = track_edges.shape[1] - unique_track_edges.shape[1]
        if n_shared_edges > 50:
            self.log.warning(
                f"WARNING : high number of shared EDGES ({n_shared_edges} shared edges for {track_edges.shape[1]} edges in total)"
            )

        assert n_shared_edges < 100, "Too many shared edges!"

        return unique_track_edges, track_features, hits

    def get_file_names(self, inputdir, filename_terms: Union[str, list] = None):
        """
        Takes a list of filename terms and searches for all files containing those terms AND a number. Returns the files and numbers.
        For the list of numbers, search for each of the matching terms and files containing that number AND ONLY THAT NUMBER.
        """

        if isinstance(filename_terms, str):
            filename_terms = [filename_terms]
        elif filename_terms is None:
            filename_terms = ["*"]

        all_files_in_template = [
            glob.glob(os.path.join(inputdir, f"*{template}*"))
            for template in filename_terms
        ]

        all_files_in_template = list(chain.from_iterable(all_files_in_template))
        all_event_ids = sorted(
            list({re.findall("[0-9]+", file)[-1] for file in all_files_in_template})
        )

        all_events = []
        for event_id in all_event_ids:
            event = {"event_id": event_id}
            for term in filename_terms:
                if template_file := [
                    file
                    for file in all_files_in_template
                    if term in os.path.basename(file)
                    and re.findall("[0-9]+", file)[-1] == event_id
                ]:
                    event[term] = template_file[0]
                else:
                    print(
                        f"Could not find file for term {term} and event id {event_id}"
                    )
                    break
            else:
                all_events.append(event)

        return all_events

    def _custom_processing(self, hits, particles, tracks):
        """
        This is called after the base class has finished processing the hits, particles and tracks in PyG format
        """
        return hits, particles, tracks

    def _test_csv_conversion(self):
        for data_name in ["trainset", "valset", "testset"]:
            dataset = getattr(self, data_name)
            if dataset is None:
                continue
            self.csv_events = self.get_file_names(
                os.path.join(self.config["stage_dir"], data_name),
                filename_terms=["truth", "particles"],
            )
            assert len(self.csv_events) > 0, (
                "No CSV files found in output directory matching the formats"
                " (event[eventID]-truth.csv, event[eventID]-particles.csv). Please"
                " check that the conversion to CSV was successful."
            )

            # Probe the first event
            event = self.csv_events[0]
            truth = pd.read_csv(event["truth"])
            particles = pd.read_csv(event["particles"])
            assert len(truth) > 0, (
                f"No truth spacepoints found in CSV file in {data_name}. Please check"
                " that the conversion to CSV was successful."
            )
            assert len(particles) > 0, (
                f"No particles found in CSV file in {data_name}. Please check that the"
                " conversion to CSV was successful."
            )

        for dataset1, dataset2 in combinations(["trainset", "valset", "testset"], 2):
            dataset1_files = {
                event["event_id"]
                for event in self.get_file_names(
                    os.path.join(self.config["stage_dir"], dataset1),
                    filename_terms=["truth", "particles"],
                )
            }
            dataset2_files = {
                event["event_id"]
                for event in self.get_file_names(
                    os.path.join(self.config["stage_dir"], dataset2),
                    filename_terms=["truth", "particles"],
                )
            }
            if dataset1_files.intersection(dataset2_files):
                warnings.warn(
                    f"There are overlapping files between the {dataset1} and"
                    f" {dataset2}. You should remove these overlapping files from one"
                    f" of the datasets: {dataset1_files.intersection(dataset2_files)}"
                )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return self.files[idx]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
