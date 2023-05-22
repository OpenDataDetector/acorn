# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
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

import sys
sys.path.append("../")
import os
import warnings
import re

from pytorch_lightning import LightningModule
import torch.nn.functional as F
from torch_geometric.data import Dataset
import torch
import numpy as np
import pandas as pd
from atlasify import atlasify
import matplotlib.pyplot as plt
from tqdm import tqdm

from gnn4itk_cf.utils import run_data_tests, get_ratio, plot_eff_pur_region

class GraphConstructionStage:
    def __init__(self):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """
        
        self.trainset, self.valset, self.testset = None, None, None
        self.use_pyg = False # You can set this to True if you want to use the PyG LightningModule
        self.use_csv = False # You can set this to True if you want to use CSV Reading
        self.dataset_class = EventDataset

    def setup(self, stage="fit"):
        """
        The setup logic of the stage.
        1. Setup the data for training, validation and testing.
        2. Run tests to ensure data is of the right format and loaded correctly.
        3. Construct the truth and weighting labels for the model training
        """
        if stage in ["fit", "predict"]:
            self.load_data(self.hparams["input_dir"])
            
            if self.use_pyg and not self.use_csv:
                self.test_data()
        
        elif stage == "test":
            self.load_data(self.hparams["stage_dir"])

        
    def load_data(self, input_dir):
        """
        Load in the data for training, validation and testing.
        """
        for data_name, data_num in zip(["trainset", "valset", "testset"], self.hparams["data_split"]):
            #PH: building ML graph: input_dir = stage_dir i.e. data/Example_2/metric_learning/
            dataset = self.dataset_class(input_dir, data_name, data_num, use_pyg = self.use_pyg, use_csv = self.use_csv, hparams = self.hparams)
            setattr(self, data_name, dataset)
            #PH: sets the value of data_name to dataset
        
        print(f"Loaded {len(self.trainset)} training events, {len(self.valset)} validation events and {len(self.testset)} testing events")

    def test_data(self):
        """
        Test the data to ensure it is of the right format and loaded correctly.
        """
        required_features = ["x", "track_edges"]
        optional_features = ["pid", "n_hits", "primary", "pdg_id", "ghost", "shared", "module_id", "region_id", "hit_id"]

        run_data_tests([self.trainset, self.valset, self.testset], required_features, optional_features)

        # TODO: Add test for the building of input data
        # assert self.trainset[0].x.shape[1] == self.hparams["spatial_channels"], "Input dimension does not match the data"

        # TODO: Add test for the building of truth data

    @classmethod
    def infer(cls, config):
        #PH: self used for instance methods; cls used for class methods
        """ 
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        """
        if isinstance(cls, LightningModule):
            graph_constructor = cls.load_from_checkpoint(os.path.join(config["input_dir"], "checkpoints", "last.ckpt"))
            graph_constructor.hparams.update(config) # Update the configs used in training with those to be used in inference
        else:
            graph_constructor = cls(config)
    
        graph_constructor.setup(stage="predict")

        for data_name in ["trainset", "valset", "testset"]:
            if hasattr(graph_constructor, data_name):
                graph_constructor.build_graphs(dataset = getattr(graph_constructor, data_name), data_name = data_name)

    def build_graphs(self, dataset, data_name):
        """
        Build the graphs using the trained model. This is the only function that needs to be overwritten by the child class.
        """
        pass
    
    @classmethod
    def evaluate(cls, config):
        """ 
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """
        # Load data from testset directory
        graph_constructor = cls(config)
        graph_constructor.use_csv = False
        graph_constructor.setup(stage="test")

        all_plots = config["plots"]

        # TODO: Handle the list of plots properly
        for plot_function, plot_config in all_plots.items():
            if plot_config["plot"] == True:
                if hasattr(graph_constructor, plot_function):
                    getattr(graph_constructor, plot_function)(plot_config, config)
                #PH: i.e. the above is equivalent to graph_constructor.graph_construction_efficiency(plot_config, config)

                else:
                    print(f"Plot {plot_function} not implemented due to lack of function")
            else:
                print(f"Plot {plot_function} not implemented due to .yaml file")
        
        

    def graph_construction_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT of the edge.
        """
        all_y_truth, all_pt = [], []
        #PH: For each event in the testset (GraphDataset(10) made in load_data stage):
        for event in tqdm(self.testset):
            if "target_tracks" in config: #PH: yes
                self.apply_target_conditions(event, config["target_tracks"])
                #PH: picks out all tracks for each event that adhere to the 'target conditions'
            else:
                event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

            #PH: I don't know what truth_map is; I think it records a tensor of true tracks for all events?
            all_y_truth.append(event.truth_map[event.target_mask] >= 0) #>=0: produces tensor with True if tm[tm] >=0 and False if not
            all_pt.append(event.pt[event.target_mask])
            #all_y_truth contains no False which is concerning as for individual particles it does
            

        #  TODO: Handle different pT units!
        all_pt = torch.cat(all_pt).cpu().numpy()
        all_y_truth = torch.cat(all_y_truth).cpu().numpy()
        #PH: Changes a list of tensors from each event into a nice list 


        # Get the edgewise efficiency
        # Build a histogram of true pTs, and a histogram of true-positive pTs
        pt_min, pt_max = 1, 50
        if "pt_units" in plot_config and plot_config["pt_units"] == "MeV":
            pt_min, pt_max = pt_min * 1000, pt_max * 1000
        else:
            print('Check pt_units: could cause error')

        pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)


        true_pt_hist, _ = np.histogram(all_pt, bins = pt_bins) 
        true_pos_pt_hist, _ = np.histogram(all_pt[all_y_truth], bins = pt_bins)

        #Divide the two histograms to get the edgewise efficiency
        #Efficiency: intersection of constructed graph edges with target graph edges /total # target graph edges
        #Target graph edges: truth?
        eff, err = get_ratio(true_pos_pt_hist,  true_pt_hist)
        err = np.array([err, err])
        xvals = (pt_bins[1:] + pt_bins[:-1]) / 2
        xerrs = (pt_bins[1:] - pt_bins[:-1]) / 2
        for j in range (len(eff)):
            if eff[j] + err[0,j] > 1:
                err[1,j] = 1 - eff[j]

        # Plot the edgewise efficiency
        pt_units = "GeV" if "pt_units" not in plot_config else plot_config["pt_units"]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.errorbar(xvals, eff, xerr=xerrs, yerr=err, fmt='o', color='black', label='Efficiency')
        ax.set_xlabel(f'$p_T [{pt_units}]$', ha='right', x=0.95, fontsize=14)
        ax.set_ylabel(plot_config["title"], ha='right', y=0.95, fontsize=14)
        ax.set_xscale('log')

        # Save the plot
        atlasify(atlas="Internal", 
            subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "\n"
            r"$p_T > 1$GeV, $|\eta| < 4$" + "\n" #PH: added a |
            r"Mean graph size: " + f"{np.mean([event.edge_index.shape[1] for event in self.testset]):.2f}")
        fig.savefig(os.path.join(config["stage_dir"], "edgewise_efficiency.png"))

        print(f'Plot [{config["stage_dir"]}] edgewise_efficiency.png created')


    def type_graph_construction_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT for each particle type.
        """
        id = []
        pdg = ['$\overline{\Xi^-}$', '$\overline{\Sigma^+}$', '$\overline{\Sigma^-}$', '$\overline{p}$', '$\overline{K^+}$', '$\overline{\pi^+}$', '$\mu^+$', '$e^+$', '$e^-$', '$\mu^-$', '$\pi^+$','$K^+$', 'p', '$\Sigma^-$', '$\Sigma^+$','$\Xi^-$',  '2-H', '3-H', '4-He', '3-He' ]
        pdgreal = ['-Xi', '-Sigma+', '-Sigma-', '-p', '-K+', '-pi+', 'mu+', 'e+', 'e-', 'mu-', 'pi+', 'K+', 'p', 'Sigma-', 'Sigma+', 'Xi-', '2-H', '3-H', '4-He', '3-He']
        #Creates a list id of all particle types in the testset 
        for event in tqdm(self.testset):
            newtype = event.pdgId.unique()
            for i in newtype:
                if i not in id:
                    id.append(int(i))
        
        #Creates a dictionary of lists for the pt_ and y_ of all particle types
        dct = {}
        count = np.zeros(len(id))
        for i in id:
            dct['pt_'+str(i)] = []
            dct['y_' +str(i)] = []

        #PH: For each event in the testset (GraphDataset(10) made in load_data stage), applies the target conditions
        #PH: And then splits into lists in the dictionary for different particle tpyes
        for event in tqdm(self.testset):
            if "target_tracks" in config: 
                self.apply_target_conditions(event, config["target_tracks"])
            else:
                event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)
            self.split_type(event, dct)
        print(dct['pt_211'])

        #PH: Changes a list of tensors into a list of floats; counts number of each particle type
        for i in range(len(id)):
            dct['pt_'+str(id[i])] = torch.cat(dct['pt_'+str(id[i])]).cpu().numpy()
            dct['y_'+str(id[i])]  = torch.cat(dct['y_'+str(id[i])]).cpu().numpy()
            count[i] = len(dct['pt_'+str(id[i])])
        print(count)
        print('dct[pt_211]', dct['pt_211'])


        # Build a histogram of true pTs, and a histogram of true-positive pTs
        pt_min, pt_max = 1, 50
        if "pt_units" in plot_config and plot_config["pt_units"] == "MeV":
            pt_min, pt_max = pt_min * 1000, pt_max * 1000
        else:
            print('Check pt_units: could cause error')

        pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)
        xvals = (pt_bins[1:] + pt_bins[:-1]) / 2
        xerrs = (pt_bins[1:] - pt_bins[:-1]) / 2
        pt_units = "GeV" if "pt_units" not in plot_config else plot_config["pt_units"]

        fig2, ax2 = plt.subplots(figsize = (8, 6))


        for i in range (len(id)):
            true_pt_hist, _ = np.histogram(dct['pt_'+str(id[i])], bins = pt_bins) 
            true_pos_pt_hist, _ = np.histogram(dct['pt_'+str(id[i])][dct['y_'+str(id[i])]], bins = pt_bins)

        #Divide the two histograms to get the edgewise efficiency
        #PH: Efficiency: intersection of constructed graph edges with target graph edges /total # target graph edges
        #PH: Target graph edges: truth?
            eff, err = get_ratio(true_pos_pt_hist,  true_pt_hist)
            err = np.array([err, err])
            
            #Removes errorbars that go over 100% efficiency
            for j in range (len(eff)):
                if eff[j] + err[0,j] > 1:
                    err[1,j] = 1 - eff[j]

            # Plot the edgewise efficiency
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.errorbar(xvals, eff, xerr=xerrs, yerr=err, fmt='o', color='black', label='Efficiency')
            ax.set_xlabel(f'$p_T [{pt_units}]$', ha='right', x=0.95, fontsize=14)
            ax.set_title(f'{pdg[i]}')
            ax.set_ylabel(plot_config["title"], ha='right', y=0.95, fontsize=14)
            ax.set_xscale('log')

            # Save the plot            
            atlasify(atlas="Internal",
                subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "{pdg[i]}" + "\n"
                r"$p_T > 1$GeV, $|\eta < 4$" + "\n" 
                r"Mean graph size: " + f"{np.mean([event.edge_index.shape[1] for event in self.testset]):.2f}")
            fig.savefig(os.path.join(config["stage_dir"]+'type_graphs', (pdgreal[i])+"_edgewise_efficiency.png"))
            plt.close(fig)

            #Histogram count plot
            ax2.plot(xvals, true_pt_hist, label = f'{pdg[i]}', marker = '.')
            ax2.set_xscale('symlog')
            ax2.set_yscale('symlog')


        #Save count plot
        ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax2.set_xlabel(f'$p_T [{pt_units}]$', ha='right', x=0.95, fontsize=14)
        ax2.set_ylabel('Particle Count', ha='right', y=0.95, fontsize=14)
        fig2.savefig(os.path.join(config["stage_dir"], 'count_vs_pt.png'))
        print(f'Plot [{config["stage_dir"]}] count_vs_pt.png created')
        print(f'Directory [{config["stage_dir"]}] "type_graphs" filled')



    def type_count_graph_construction_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT for each particle type, overlay particle count.
        """
        id = []
        pdg = ['$\overline{\Xi^-}$', '$\overline{\Sigma^+}$', '$\overline{\Sigma^-}$', '$\overline{p}$', '$\overline{K^+}$', '$\overline{\pi^+}$', '$\mu^+$', '$e^+$', '$e^-$', '$\mu^-$', '$\pi^+$','$K^+$', 'p', '$\Sigma^-$', '$\Sigma^+$','$\Xi^-$',  '2-H', '3-H', '4-He', '3-He' ]
        pdgreal = ['-Xi', '-Sigma+', '-Sigma-', '-p', '-K+', '-pi+', 'mu+', 'e+', 'e-', 'mu-', 'pi+', 'K+', 'p', 'Sigma-', 'Sigma+', 'Xi-', '2-H', '3-H', '4-He', '3-He']
        
        #Creates a list id of all particle types in the testset 
        for event in tqdm(self.testset):
            newtype = event.pdgId.unique()
            for i in newtype:
                if i not in id:
                    id.append(int(i))
        
        #Creates a dictionary of lists for the pt_ and y_ of all particle types
        dct = {}
        count = np.zeros(len(id))
        for i in id:
            dct['pt_'+str(i)] = []
            dct['y_' +str(i)] = []

        #PH: For each event in the testset (GraphDataset(10) made in load_data stage), applies the target conditions
        #PH: And then splits into lists in the dictionary for different particle tpyes
        for event in tqdm(self.testset):
            if "target_tracks" in config: 
                self.apply_target_conditions(event, config["target_tracks"])
            else:
                event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

            self.split_type(event, dct)


        #PH: Changes a list of tensors into a list of floats; counts number of each particle type
        for i in range(len(id)):
            dct['pt_'+str(id[i])] = torch.cat(dct['pt_'+str(id[i])]).cpu().numpy()
            dct['y_'+str(id[i])]  = torch.cat(dct['y_'+str(id[i])]).cpu().numpy()
            count[i] = len(dct['pt_'+str(id[i])])



        # Build a histogram of true pTs, and a histogram of true-positive pTs
        pt_min, pt_max = 1, 50
        if "pt_units" in plot_config and plot_config["pt_units"] == "MeV":
            pt_min, pt_max = pt_min * 1000, pt_max * 1000
        else:
            print('Check pt_units: could cause error')
        pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)
        xvals = (pt_bins[1:] + pt_bins[:-1]) / 2
        xerrs = (pt_bins[1:] - pt_bins[:-1]) / 2
        pt_units = "GeV" if "pt_units" not in plot_config else plot_config["pt_units"]


        for i in range (len(id)):
            true_pt_hist, _ = np.histogram(dct['pt_'+str(id[i])], bins = pt_bins) 
            true_pos_pt_hist, _ = np.histogram(dct['pt_'+str(id[i])][dct['y_'+str(id[i])]], bins = pt_bins)

        #Divide the two histograms to get the edgewise efficiency
        #PH: Efficiency: intersection of constructed graph edges with target graph edges /total # target graph edges
        #PH: Target graph edges: truth?
            eff, err = get_ratio(true_pos_pt_hist,  true_pt_hist)
            err = np.array([err, err])
            for j in range (len(eff)):
                if eff[j] + err[0,j] > 1:
                    err[1,j] = 1 - eff[j]

            # Plot the edgewise efficiency
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.errorbar(xvals, eff, xerr=xerrs, yerr=err, fmt='o', color='black', label='Efficiency')
            ax.set_xlabel(f'$p_T [{pt_units}]$', ha='right', x=0.95, fontsize=14)
            ax.set_title(f'{pdg[i]}')
            ax.set_ylabel(plot_config["title1"], ha='right', y=0.95, fontsize=14)
            ax.set_xscale('log')
            #ax.set_ylim([0, 1.2])

            twinax = ax.twinx()
            twinax.plot(xvals, true_pt_hist, linestyle = '--')
            twinax.set_ylabel(plot_config["title2"])
            #twinax.set_yscale('symlog')
            #twinax.tick_params(axis = 'y', which = 'minor', right = False)

            # Save the plot            
            atlasify(atlas="Internal", outside = True,
                subtext=r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "{pdg[i]}" + "\n"
                r"$p_T > 1$GeV, $|\eta < 4$" + "\n" 
                r"Mean graph size: " + f"{np.mean([event.edge_index.shape[1] for event in self.testset]):.2f}")
            fig.savefig(os.path.join(config["stage_dir"]+'type_graphs_with_count', (pdgreal[i])+"_edgewise_efficiency.png"))
 
        print(f'Directory [{config["stage_dir"]}] "type_graphs_with_count" filled')
         



    def graph_region_efficiency_purity(self, plot_config, config):
        edge_truth, edge_regions  = [], []
        node_r, node_z, node_regions = [], [], []

        for event in tqdm(self.testset):
            edge_truth.append(event.y)
            edge_regions.append(event.x_region[event.edge_index[0]]) # Assign region depending on first node in edge

            node_r.append(event.x_r)
            node_z.append(event.x_z)
            node_regions.append(event.x_region)

        edge_truth = torch.cat(edge_truth).cpu().numpy()
        edge_positive = np.ones(len(edge_truth))
        edge_regions = torch.cat(edge_regions).cpu().numpy()

        node_r = torch.cat(node_r).cpu().numpy()
        node_z = torch.cat(node_z).cpu().numpy()
        node_regions = torch.cat(node_regions).cpu().numpy()

        fig, ax = plot_eff_pur_region(edge_truth, edge_positive, edge_regions, node_r, node_z, node_regions, plot_config)
        fig.savefig(os.path.join(config["stage_dir"], "region_eff_pur.png"))


    def apply_target_conditions(self, event, target_tracks):
        """
        Apply the target conditions to the event. This is used for the evaluation stage.
        Target_tracks is a list of dictionaries, each of which contains the conditions to be applied to the event.
        """

        passing_tracks = torch.ones(event.truth_map.shape[0], dtype = torch.bool)
        #PH: creates a tensor of shape 1st argument, filled with True
        #PH: event.truth_map.shape[0] is just the length of the event.truth_map tensor
        #PH: I don't know what truth_map details = but the tensor event.truth_map is always the same size as event["pt/nhits/pdgId"]
        
        for key, values in target_tracks.items():
            #Key is pt, nhits; values are [] after each
            if isinstance(values, list): #PH: Yes they are a list (as they are []))
                #PH: passing_tracks is a tensor with #particle id entries, all True
                #PH: event[key].float() takes the tensor for that key e.g. pt from the DataBatch for that event
                #PH: e.g. there might be 15175 particles from that event; event[nhits] provides a tensor shape ([15175]) with the value of nhit for each particle
                #PH: then they are discarded as false for each pt/nhit outside the accepted range 
                #PH: producing a passing_tracks with True entries for particles within the accepted range and False for outside
                #PH: for each event 
                passing_tracks = passing_tracks * (values[0] <= event[key].float()) * (event[key].float() <= values[1])
            else:
                passing_tracks = passing_tracks * (event[key] == values)
        event.target_mask = passing_tracks
        #PH: creates a new tensor on end of the event DataBatch, called target_mask



    def split_type(self, event, dct):
        """
        Splits pt into different categories for pdgID
        """
        types = event.pdgId.unique()
        for i in types:
            i = int(i)
            blank = torch.ones((event.target_mask>=0).shape[0], dtype = torch.bool)
            for j in range (blank.shape[0]):
                if i != event.pdgId[j]:
                    blank[j] = 0
            event.ids = blank.bool()
            dct['y_' +str(i)].append(event.truth_map[event.ids]>=0)
            dct['pt_'+str(i)].append(event.pt[event.ids])
        

            



class EventDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name, num_events, use_pyg=False, use_csv=False, preload=False, hparams=None, transform=None, pre_transform=None, pre_filter=None, **kwargs):
        super().__init__(input_dir, transform, pre_transform, pre_filter)
        
        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.loaded = False
        self.use_pyg = use_pyg
        self.use_csv = use_csv
        
        self.evt_ids = self.find_evt_ids()
        
    def len(self):
        return len(self.evt_ids)

    def get(self, idx):
        """
        Handles the iteration through the dataset. Depending on how dataset is configured for PyG and CSV file loading,
        will return either PyG events (automatically batched by PyG), CSV files (not batched/concatenated), or both (not batched/concatenated).
        Assumes files are saved correctly from EventReader as: event000...-truth.csv, -particles.csv and -graph.pyg
        """        

        graph = None
        particles = None
        hits = None

        if self.use_pyg:
            # Check if file event{self.evt_ids[idx]}-graph.pyg exists
            if os.path.exists(os.path.join(self.input_dir, self.data_name, f"event{self.evt_ids[idx]}-graph.pyg")):
                graph = torch.load(os.path.join(self.input_dir, self.data_name, f"event{self.evt_ids[idx]}-graph.pyg"))
            else:
                graph = torch.load(os.path.join(self.input_dir, self.data_name, f"event{self.evt_ids[idx]}.pyg"))
            if not self.use_csv:
                return graph

        if self.use_csv:
            particles = pd.read_csv(os.path.join(self.input_dir, self.data_name, f"event{self.evt_ids[idx]}-particles.csv"))
            hits = pd.read_csv(os.path.join(self.input_dir, self.data_name, f"event{self.evt_ids[idx]}-truth.csv"))
            if not self.use_pyg:
                return particles, hits

        return graph, particles, hits

    def find_evt_ids(self):
        """
        Returns a list of all event ids, which are the numbers in filenames that end in .csv and .pyg
        """

        all_files = os.listdir(os.path.join(self.input_dir, self.data_name))
        all_files = [f for f in all_files if f.endswith(".csv") or f.endswith(".pyg")]
        all_event_ids = sorted(list({re.findall("[0-9]+", file)[-1] for file in all_files}))
        if self.num_events is not None:
            all_event_ids = all_event_ids[:self.num_events]

        # Check that events are present for the requested filetypes
        if self.use_csv:
            all_event_ids = [evt_id for evt_id in all_event_ids if (f"event{evt_id}-truth.csv" in all_files) and (f"event{evt_id}-particles.csv" in all_files)]
        if self.use_pyg:
            all_event_ids = [evt_id for evt_id in all_event_ids if f"event{evt_id}-graph.pyg" or f"event{evt_id}.pyg" in all_files]

        return all_event_ids

    def construct_truth(self, event):
        """
        Construct the truth and weighting labels for the model training.
        """
        # TODO: Implement!
        pass
