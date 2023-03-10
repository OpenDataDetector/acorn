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
import warnings
import re

from pytorch_lightning import LightningModule
import torch.nn.functional as F
from torch_geometric.data import Dataset, DataLoader
import torch
import numpy as np
import pandas as pd
from atlasify import atlasify
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchmetrics

from gnn4itk_cf.utils import run_data_tests, get_ratio, load_datafiles_in_dir, handle_hard_node_cuts, get_optimizers
from .utils import create_regression_targets, apply_log_targets

class NodeRegressorStage(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """
        
        self.trainset, self.valset, self.testset = None, None, None
        self.dataset_class = GraphDataset
        self.save_hyperparameters(hparams)

    def setup(self, stage="fit"):
        """
        The setup logic of the stage.
        1. Setup the data for training, validation and testing.
        2. Run tests to ensure data is of the right format and loaded correctly.
        3. Construct the truth and weighting labels for the model training
        """

        if stage in ["fit", "predict"]:
            self.load_data(self.hparams["input_dir"])
            self.test_data()
        
        elif stage == "test":
            self.load_data(self.hparams["stage_dir"])

        
    def load_data(self, input_dir):
        """
        Load in the data for training, validation and testing.
        """

        for data_name, data_num in zip(["trainset", "valset", "testset"], self.hparams["data_split"]):
            dataset = self.dataset_class(input_dir, data_name, data_num, hparams = self.hparams)
            setattr(self, data_name, dataset)
        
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

    def train_dataloader(self):
        if self.trainset is not None:
            return DataLoader(
                self.trainset, batch_size=1, num_workers=8
            )  
        else:
            return None

    def val_dataloader(self):
        if self.valset is not None:
            return DataLoader(
                self.valset, batch_size=1, num_workers=1
            )  
        else:
            return None

    def test_dataloader(self):
        if self.testset is not None:
            return DataLoader(
                self.testset, batch_size=1, num_workers=0
            )  
        else:
            return None

    def predict_dataloader(self):

        datasets = []
        for data_name, data_num in zip(["trainset", "valset", "testset"], self.hparams["data_split"]):
            if data_num > 0:
                dataset = self.dataset_class(self.hparams["input_dir"], data_name, data_num, "predict", self.hparams)
                datasets.append(dataset) 
        return datasets

    def configure_optimizers(self):
        optimizer, scheduler = get_optimizers(self.parameters(), self.hparams)
        return optimizer, scheduler

    def get_input_data(self, batch):

        input_data = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        input_data[input_data != input_data] = 0 # Replace NaNs with 0s

        return input_data
    
    def training_step(self, batch, batch_idx):
        
        input_data = self.get_input_data(batch)
        output = self(input_data)
        loss = self.loss_function(output, batch)     

        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=1)

        return loss

    def loss_function(self, output, batch):
        """
        Applies a nodewise loss function to the output of the model, given the list of regression targets
        """

        truth = torch.stack([batch[target + "_nodewise"] for target in self.hparams["regression_targets"]], dim=-1).float()

        # Remove pt=0 from the truth and output
        truth = truth[batch["pt_nodewise"] != 0]
        output = output[batch["pt_nodewise"] != 0]

        if "loss_function" not in self.hparams or self.hparams["loss_function"] == "mse":
            return F.mse_loss(output, truth)
        elif self.hparams["loss_function"] == "smooth":
            return F.smooth_l1_loss(output, truth)
        elif self.hparams["loss_function"] == "poisson":
            return F.poisson_nll_loss(output, truth, log_input=False)


    def shared_evaluation(self, batch, batch_idx):
        
        input_data = self.get_input_data(batch)
        output = self(input_data)
        loss = self.loss_function(output, batch)   

        all_truth = torch.stack([batch[target + "_nodewise"] for target in self.hparams["regression_targets"]], dim=-1).float()
        # Remove pt=0 from the truth and output
        all_truth = all_truth[batch["pt_nodewise"] != 0]
        output = output[batch["pt_nodewise"] != 0]

        return {"loss": loss, "all_truth": all_truth, "output": output}

    def validation_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def test_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def validation_epoch_end(self, outputs):

        if len(outputs) > 0 and  hasattr(self, "trainer") and self.trainer.state.stage in ["train", "validate"]:
            loss = torch.stack([x["loss"] for x in outputs]).mean()
            output = torch.cat([x["output"] for x in outputs])
            all_truth = torch.cat([x["all_truth"] for x in outputs])

            self.log_metrics(output, all_truth, loss)

    def log_metrics(self, output, all_truth, loss):

        """
        We are now logging metrics for a regression target, so we need to use the regression metrics
        """

        # Mean absolute error
        mae = torchmetrics.functional.regression.mean_absolute_error(output, all_truth)
        mape = torchmetrics.functional.regression.mean_absolute_percentage_error(output, all_truth)

        # Mean absolute error between log of output and log of truth
        log_mae = torchmetrics.functional.regression.mean_absolute_error(torch.log(output), torch.log(all_truth))
        log_mape = torchmetrics.functional.regression.mean_absolute_percentage_error(torch.log(output), torch.log(all_truth))

        # Get high order statistics about distribution of predictions and truth
        output_mean = torch.mean(output, dim=0)
        output_std = torch.std(output, dim=0)
        truth_mean = torch.mean(all_truth, dim=0)
        truth_std = torch.std(all_truth, dim=0)

        # Log metrics
        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log_dict({"val_loss": loss, "mae": mae, "mape": mape, "log_mae": log_mae, "log_mape": log_mape, 
                        "output_mean": output_mean, "output_std": output_std, "truth_mean": truth_mean, "truth_std": truth_std, "lr": current_lr}, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)
        


    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_idx, optimizer_closure=None, on_tpu=False, using_native_amp=False, using_lbfgs=False):
        """
        Use this to manually enforce warm-up. In the future, this may become built-into PyLightning
        """
        # warm up lr
        if (self.hparams["warmup"] is not None) and (self.trainer.current_epoch < self.hparams["warmup"]):
            lr_scale = min(1.0, float(self.trainer.current_epoch + 1) / self.hparams["warmup"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()

    @classmethod
    def infer(cls, config):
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
            if hasattr(graph_constructor, plot_function):
                getattr(graph_constructor, plot_function)(plot_config, config)
            else:
                print(f"Plot {plot} not implemented")

    def graph_construction_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT of the edge.
        """
        all_y_truth, all_pt = [], []

        for event in tqdm(self.testset):
            if "target_tracks" in config:
                self.apply_target_conditions(event, config["target_tracks"])
            else:
                event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

            all_y_truth.append(event.truth_map[event.target_mask] >= 0)
            all_pt.append(event.pt[event.target_mask])

        #  TODO: Handle different pT units!
        all_pt = torch.cat(all_pt).cpu().numpy()
        all_y_truth = torch.cat(all_y_truth).cpu().numpy()

        # Get the edgewise efficiency
        # Build a histogram of true pTs, and a histogram of true-positive pTs
        pt_min, pt_max = 1, 50
        if "pt_units" in plot_config and plot_config["pt_units"] == "MeV":
            pt_min, pt_max = pt_min * 1000, pt_max * 1000
        pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)

        true_pt_hist, _ = np.histogram(all_pt, bins = pt_bins)
        true_pos_pt_hist, _ = np.histogram(all_pt[all_y_truth], bins = pt_bins)

        # Divide the two histograms to get the edgewise efficiency
        eff, err = get_ratio(true_pos_pt_hist,  true_pt_hist)
        xvals = (pt_bins[1:] + pt_bins[:-1]) / 2
        xerrs = (pt_bins[1:] - pt_bins[:-1]) / 2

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
            r"$p_T > 1$GeV, $|\eta < 4$" + "\n"
            r"Mean graph size: " + f"{np.mean([event.edge_index.shape[1] for event in self.testset]):.2f}")
        fig.savefig(os.path.join(config["stage_dir"], "edgewise_efficiency.png"))

    def apply_target_conditions(self, event, target_tracks):
        """
        Apply the target conditions to the event. This is used for the evaluation stage.
        Target_tracks is a list of dictionaries, each of which contains the conditions to be applied to the event.
        """
        passing_tracks = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

        for key, values in target_tracks.items():
            if isinstance(values, list):
                passing_tracks = passing_tracks * (values[0] <= event[key].float()) * (event[key].float() <= values[1])
            else:
                passing_tracks = passing_tracks * (event[key] == values)

        event.target_mask = passing_tracks

class GraphDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name = None, num_events = None, stage="fit", hparams=None, transform=None, pre_transform=None, pre_filter=None, **kwargs):
        super().__init__(input_dir, transform, pre_transform, pre_filter)
        
        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.stage = stage
        
        self.input_paths = load_datafiles_in_dir(self.input_dir, self.data_name, self.num_events)
        self.input_paths.sort() # We sort here for reproducibility
        
    def len(self):
        return len(self.input_paths)

    def get(self, idx):

        event_path = self.input_paths[idx]
        event = torch.load(event_path, map_location=torch.device("cpu"))
        self.preprocess_event(event)

        return event

    def preprocess_event(self, event):
        """
        Process event before it is used in training and validation loops
        """
        
        self.cleaning_and_tests(event)
        self.apply_hard_cuts(event)
        # self.remove_split_cluster_truth(event) TODO: Should handle this at some point
        self.scale_features(event)
        self.create_regression_targets(event)
        
    def apply_hard_cuts(self, event):
        """
        Apply hard cuts to the event. This is implemented by 
        1. Finding which true edges are from tracks that pass the hard cut.
        2. Pruning the input graph to only include nodes that are connected to these edges.
        """
        
        if self.hparams is not None and "hard_cuts" in self.hparams.keys() and self.hparams["hard_cuts"]:
            assert isinstance(self.hparams["hard_cuts"], dict), "Hard cuts must be a dictionary"
            handle_hard_node_cuts(event, self.hparams["hard_cuts"])
            
    def cleaning_and_tests(self, event):
        """
        Ensure that data is clean and has the correct shape
        """

        if not hasattr(event, "num_nodes"):
            assert "x" in event.keys, "No node features found in event"
            event.num_nodes = event.x.shape[0]

    def create_regression_targets(self, event):
        """
        Create pdgId classes for the event. This is implemented by creating a new node feature called "x_pdgId_class" which is a 
        one-hot encoding of the pdgId.
        """
        
        if self.hparams is not None and "regression_targets" in self.hparams.keys() and self.hparams["regression_targets"]:
            create_regression_targets(event, self.hparams["regression_targets"])

        if self.hparams is not None and "log_target" in self.hparams.keys() and self.hparams["log_target"]:
            apply_log_targets(event, self.hparams["regression_targets"])

    def scale_features(self, event):
        """
        Handle feature scaling for the event
        """
        
        if self.hparams is not None and "node_scales" in self.hparams.keys() and "node_features" in self.hparams.keys():
            assert isinstance(self.hparams["node_scales"], list), "Feature scaling must be a list of ints or floats"
            for i, feature in enumerate(self.hparams["node_features"]):
                assert feature in event.keys, f"Feature {feature} not found in event"
                event[feature] = event[feature] / self.hparams["node_scales"][i]
 
    def unscale_features(self, event):
        """
        Unscale features when doing prediction
        """
        
        if self.hparams is not None and "node_scales" in self.hparams.keys() and "node_features" in self.hparams.keys():
            assert isinstance(self.hparams["node_scales"], list), "Feature scaling must be a list of ints or floats"
            for i, feature in enumerate(self.hparams["node_features"]):
                assert feature in event.keys, f"Feature {feature} not found in event"
                event[feature] = event[feature] * self.hparams["node_scales"][i]


    def handle_edge_list(self, event):
        """
        TODO 
        """ 
        pass
