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
import warnings
from itertools import product
from pytorch_lightning import LightningModule
import torch.nn.functional as F
from torch_geometric.data import Dataset, Data, HeteroData
from torch_geometric.loader import DataLoader

# import roc auc
from sklearn.metrics import roc_auc_score
import torch
import numpy as np
from tqdm import tqdm
from atlasify import atlasify
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from gnn4itk_cf.utils import load_datafiles_in_dir, run_data_tests, handle_weighting, handle_hard_cuts, remap_from_mask, get_ratio, handle_edge_features, get_optimizers, plot_eff_pur_region, get_condition_lambda
from gnn4itk_cf.stages.graph_construction.models.utils import graph_intersection

# TODO: What is this for??
torch.multiprocessing.set_sharing_strategy('file_system')

class EdgeClassifierStage(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """

        self.save_hyperparameters(hparams)

        # Assign hyperparameters
        self.trainset, self.valset, self.testset = None, None, None
        self.dataset_class = eval(self.hparams['dataset_class'])
        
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

        try:
            print("Defining figures of merit")
            self.logger.experiment.define_metric("val_loss" , summary="min")
            self.logger.experiment.define_metric("auc" , summary="max")
        except Exception:
            warnings.warn("Failed to define figures of merit, due to logger unavailable")

    def load_data(self, stage, input_dir):
        """
        Load in the data for training, validation and testing.
        """

        # if stage == "fit":
        for data_name, data_num in zip(["trainset", "valset", "testset"], self.hparams["data_split"]):
            if data_num > 0:
                dataset = self.dataset_class(input_dir, data_name, data_num, stage, self.hparams)
                setattr(self, data_name, dataset)

    def test_data(self, stage):
        """
        Test the data to ensure it is of the right format and loaded correctly.
        """
        required_features = ["x", "edge_index", "track_edges", "truth_map", "y"]
        optional_features = ["particle_id", "nhits", "primary", "pdgId", "ghost", "shared", "module_id", "region", "hit_id", "pt"]

        run_data_tests([self.trainset, self.valset, self.testset], required_features, optional_features)

    def train_dataloader(self):
        if self.trainset is None:
            return None
        num_workers = 16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][0]
        return DataLoader(
            self.trainset, batch_size=1, num_workers=num_workers, shuffle=False
        )

    def val_dataloader(self):
        if self.valset is None:
            return None
        num_workers = 16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][1]
        return DataLoader(
            self.valset, batch_size=1, num_workers=num_workers
        )

    def test_dataloader(self):
        if self.testset is None:
            return None
        num_workers = 16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][2]
        return DataLoader(
            self.testset, batch_size=1, num_workers=num_workers
        )

    def predict_dataloader(self):

        self.datasets = []
        dataloaders = []
        for i, (data_name, data_num) in enumerate(zip(["trainset", "valset", "testset"], self.hparams["data_split"])):
            if data_num > 0:
                dataset = self.dataset_class(self.hparams["input_dir"], data_name, data_num, "predict", self.hparams)
                self.datasets.append(dataset)
                num_workers = 16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][i]
                dataloaders.append(DataLoader(dataset, batch_size=1, num_workers=num_workers))
        return dataloaders

    def configure_optimizers(self):
        optimizer, scheduler = get_optimizers(self.parameters(), self.hparams)
        return optimizer, scheduler
    
    def on_before_optimizer_step(self, optimizer, *args, **kwargs):
        # warm up lr
        # optimizer = self.optimizers()
        if (self.hparams["warmup"] is not None) and (self.trainer.current_epoch < self.hparams["warmup"]):
            lr_scale = min(1.0, float(self.trainer.current_epoch + 1) / self.hparams["warmup"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]
            
        for pg in optimizer.param_groups:
            pg['lr'] = max(pg['lr'], self.hparams.get('min_lr', 0.00005))

    def training_step(self, batch, batch_idx):

        output = self(batch)
        loss = self.loss_function(output, batch)

        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)

        return loss

    def loss_function(self, output, batch):
        """
        Applies the loss function to the output of the model and the truth labels.
        To balance the positive and negative contribution, simply take the means of each separately.
        Any further fine tuning to the balance of true target, true background and fake can be handled
        with the `weighting` config option.
        """

        assert hasattr(batch, "y"), "The batch does not have a truth label. Please ensure the batch has a `y` attribute."
        assert hasattr(batch, "weights"), "The batch does not have a weighting label. Please ensure the batch weighting is handled in preprocessing."

        negative_mask = ((batch.y == 0) & (batch.weights != 0)) | (batch.weights < 0)

        negative_loss = F.binary_cross_entropy_with_logits(
            output[negative_mask], torch.zeros_like(output[negative_mask]), weight=batch.weights[negative_mask].abs()
        )

        positive_mask = (batch.y == 1) & (batch.weights > 0)
        positive_loss = F.binary_cross_entropy_with_logits(
            output[positive_mask], torch.ones_like(output[positive_mask]), weight=batch.weights[positive_mask].abs()
        )

        return positive_loss + negative_loss

    def shared_evaluation(self, batch, batch_idx):

        output = self(batch)
        loss = self.loss_function(output, batch)
        batch.output = output.detach() 

        all_truth = batch.y.bool()
        target_truth = (batch.weights > 0) & all_truth
        
        return {"loss": loss.detach(), "all_truth": all_truth, "target_truth": target_truth, "output": output.detach(), 'batch': batch}

    def validation_step(self, batch, batch_idx):
        
        output_dict = self.shared_evaluation(batch, batch_idx)
        self.log_metrics( output_dict['output'], output_dict['all_truth'], output_dict['target_truth'], output_dict['loss'] )
        self.log("val_loss", output_dict['loss'], on_step=False, on_epoch=True, batch_size=1, sync_dist=True)        

    def test_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def log_metrics(self, output, all_truth, target_truth, loss):

        preds = torch.sigmoid(output) > self.hparams["edge_cut"]

        # Positives
        edge_positive = preds.sum().float()

        # Signal true & signal tp
        target_true = target_truth.sum().float()
        target_true_positive = (target_truth.bool() & preds).sum().float()
        all_true_positive = (all_truth.bool() & preds).sum().float()
        target_auc = roc_auc_score(
            target_truth.bool().cpu().detach(), torch.sigmoid(output).cpu().detach()
        )
        true_and_fake_positive = edge_positive - (preds & (~ target_truth) & all_truth).sum().float()

        # Eff, pur, auc
        target_eff = target_true_positive / target_true
        target_pur = target_true_positive / edge_positive
        total_pur = all_true_positive / edge_positive
        purity = target_true_positive / true_and_fake_positive
        current_lr = self.optimizers().param_groups[0]["lr"]

        self.log_dict(
            {
                "current_lr": current_lr,
                "eff": target_eff,
                "target_pur": target_pur,
                "total_pur": total_pur,
                "pur": purity,
                "auc": target_auc,
            },  # type: ignore
            sync_dist=True,
            batch_size=1, 
            on_epoch=True, 
            on_step=False
        )

        return preds

    def on_train_start(self):
        self.trainer.strategy.optimizers = [self.trainer.lr_scheduler_configs[0].scheduler.optimizer]

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """
        Use this to manually enforce warm-up. In the future, this may become built-into PyLightning
        """
        if (self.hparams["warmup"] is not None) and (self.trainer.current_epoch < self.hparams["warmup"]):
            lr_scale = min(1.0, float(epoch + 1) / self.hparams["warmup"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]
            
        for pg in optimizer.param_groups:
            pg['lr'] = max(pg['lr'], self.hparams.get('min_lr', 0.00005))

        if batch_idx==1 and self.hparams.get('debug'):
            print('='*20 + 'node encoder param grads')
            for param in self.node_encoder.parameters():
                if not param.get_device() == 0: continue
                print(param.grad.sum() if param.grad is not None else param.grad)
            
            print('='*20 +'edge encoder param grads')
            for param in self.edge_encoder.parameters():
                if not param.get_device() == 0: continue
                print(param.grad.sum() if param.grad is not None else param.grad)

            print('='*20 +"node network params grads")
            for param in self.node_networks.parameters():
                if not param.get_device() == 0: continue
                print(param.grad.sum() if param.grad is not None else param.grad)
            print('='*20 +"edge network params grads")
            for param in self.edge_networks.parameters():
                if not param.get_device() == 0: continue
                print(param.grad.sum() if param.grad is not None else param.grad)
            print('='*20 +'edge classifiers param grads')
            for param in self.output_edge_classifier.parameters():
                if not param.get_device() == 0: continue
                print(param.grad.sum() if param.grad is not None else param.grad)

        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        This function handles the prediction of each graph. It is called in the `infer.py` script.
        It can be overwritted in your custom stage, but it should implement three simple steps:
        1. Run an edge-scoring model on the input graph
        2. Add the scored edges to the graph, as `scores` attribute
        3. Append the stage config to the `config` attribute of the graph
        """

        dataset = self.datasets[dataloader_idx]
        if os.path.exists(os.path.join(self.hparams["stage_dir"], dataset.data_name , f"event{batch.event_id}.pyg")):
            return
        eval_dict = self.shared_evaluation(batch, batch_idx)
        output = eval_dict['output']
        batch = eval_dict['batch']
        self.save_edge_scores(batch, output, dataset)

    # def on_predict_batch_end(self, outputs: dict, batch, batch_idx, dataloader_idx=0):
    #     if outputs is None: return
    #     event = outputs['batch']
    #     event.scores = torch.sigmoid(outputs['output'])
    #     datatype = self.datasets[dataloader_idx].data_name
    #     event.truth_map = graph_intersection(event.edge_index, event.track_edges, return_y_pred=False, return_y_truth=False, return_truth_to_pred=True)
    #     event.config.append(self.hparams)
    #     os.makedirs(os.path.join(self.hparams["stage_dir"], datatype), exist_ok=True)
    #     torch.save(event.cpu(), os.path.join(self.hparams["stage_dir"], datatype, f"event{event.event_id}.pyg"))
    #     del outputs, event
    #     return


    def save_edge_scores(self, event, output, dataset):
        event.scores = torch.sigmoid(output)
        event = dataset.unscale_features(event)

        event.config.append(self.hparams)
        event.truth_map = graph_intersection(event.edge_index, event.track_edges, return_y_pred=False, return_y_truth=False, return_truth_to_pred=True)

        datatype = dataset.data_name
        os.makedirs(os.path.join(self.hparams["stage_dir"], datatype), exist_ok=True)
        torch.save(event.cpu(), os.path.join(self.hparams["stage_dir"], datatype, f"event{event.event_id}.pyg"))

    @classmethod
    def evaluate(cls, config, checkpoint=None):
        """ 
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """

        # Load data from testset directory
        graph_constructor = cls(config)
        if checkpoint is not None:
            print(f'Restoring model from {checkpoint}')
            graph_constructor = cls.load_from_checkpoint(checkpoint, hparams=config).to(device)
        graph_constructor.setup(stage="predict" if graph_constructor.hparams.get('reprocess_classifier') else "test")

        all_plots = config["plots"]

        # TODO: Handle the list of plots properly
        for plot_function, plot_config in all_plots.items():
            if hasattr(graph_constructor, plot_function):
                getattr(graph_constructor, plot_function)(plot_config, config)
            else:
                print(f"Plot {plot_function} not implemented")

    def graph_scoring_efficiency(self, plot_config, config):
        """
        Plot the graph construction efficiency vs. pT of the edge.
        """
        print("Plotting efficiency against pT")
        true_positive, target_pt  = [], []
        pred = []
        graph_truth = []

        for event in tqdm(self.testset):
            event = event.to(device)
            if config.get('reprocess_classifier'):
                with torch.no_grad():
                    eval_dict = self.shared_evaluation(event, 0)
                event = eval_dict['batch']
                event.scores = torch.sigmoid(eval_dict['output'])
            
            # Need to apply score cut and remap the truth_map 
            if "score_cut" in config:
                self.apply_score_cut(event, config["score_cut"])
            if "target_tracks" in config:
                self.apply_target_conditions(event, config["target_tracks"])
            else:
                event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)
            
            # get all target true positives
            true_positive.append((event.truth_map[event.target_mask] > -1).cpu())
            # get all target pt. Length = number of target true
            target_pt.append(event.pt[event.target_mask].cpu())
            # get all edges passing edge cut
            pred.append((event.scores >= config["score_cut"]).cpu())
            # get all target edges in input graphs
            graph_truth.append((event.graph_truth_map[event.target_mask] > -1))
            
        target_pt = torch.cat(target_pt).cpu().numpy()
        true_positive = torch.cat(true_positive).cpu().numpy()
        graph_truth = torch.cat(graph_truth).cpu().numpy()
        n_graphs = len(pred)
        pred = torch.cat(pred).cpu().numpy()
        mean_graph_size = pred.sum() / n_graphs
        target_efficiency = true_positive.sum() / len(target_pt)
        target_purity = true_positive.sum() / pred.sum()
        graph_construction_efficiency = graph_truth.mean()

        # Get the edgewise efficiency
        # Build a histogram of true pTs, and a histogram of true-positive pTs
        pt_min, pt_max = 1, 50
        if "pt_units" in plot_config and plot_config["pt_units"] == "MeV":
            pt_min, pt_max = pt_min * 1000, pt_max * 1000
        pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)

        true_pt_hist, true_bins = np.histogram(all_pt, bins=pt_bins)
        true_pos_pt_hist, _ = np.histogram(all_pt[all_y_truth], bins=pt_bins)

        # Divide the two histograms to get the edgewise efficiency
        eff, err = get_ratio(true_pos_pt_hist, true_pt_hist)
        xvals = (true_bins[1:] + true_bins[:-1]) / 2
        xerrs = (true_bins[1:] - true_bins[:-1]) / 2

        # Plot the edgewise efficiency
        pt_units = "GeV" if "pt_units" not in plot_config else plot_config["pt_units"]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.errorbar(xvals, eff, xerr=xerrs, yerr=err, fmt='o', color='black', label='Efficiency')
        ax.set_xlabel(f'$p_T [{pt_units}]$', ha='right', x=0.95, fontsize=14)
        ax.set_ylabel(plot_config["title"], ha='right', y=0.95, fontsize=14)
        ax.set_xscale('log')

        # Save the plot
        atlasify("Internal", 
         r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "\n"
         r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
         r"Edge score cut: " + str(config["score_cut"]) + "\n"
         f"Mean graph size: {mean_graph_size:.0f}, Graph Construction Efficiency: {graph_construction_efficiency:.3f}" + "\n"
         f"Signal Efficiency: {target_efficiency:.3f}" + "\n"
         f"Signal Purity: {target_purity:.4f}" + "\n"
        )
        plt.tight_layout()
        fig.savefig(os.path.join(config["stage_dir"], "edgewise_efficiency.png"))
        print(f'Finish plotting. Find the plot at {os.path.join(config["stage_dir"], "edgewise_efficiency.png")}')

    def graph_roc_curve(self, plot_config, config):
        """
        Plot the ROC curve for the graph construction efficiency.
        """
        print("Plotting the ROC curve")
        all_y_truth, all_scores  = [], []

        for event in tqdm(self.testset):
            event = event.to(device)
            if self.hparams.get('reprocess_classifier'):
                with torch.no_grad():
                    eval_dict = self.shared_evaluation(event, 0)
                event = eval_dict['batch']
                event.scores = torch.sigmoid(eval_dict['output'])
                
            # Need to apply score cut and remap the truth_map 
            if "weights" in event.keys:
                target_y = event.weights.bool() & event.y.bool()
            else:
                target_y = event.y.bool()

            all_y_truth.append(target_y)
            all_scores.append(event.scores)

        all_scores = torch.cat(all_scores).cpu().numpy()
        all_y_truth = torch.cat(all_y_truth).cpu().numpy()

        # Get the ROC curve
        fpr, tpr, _ = roc_curve(all_y_truth, all_scores)
        auc_score = auc(fpr, tpr)

        # Plot the ROC curve
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='black', label='ROC curve')
        ax.plot([0, 1], [0, 1], color='black', linestyle='--', label='Random classifier')
        ax.set_xlabel('False Positive Rate', ha='right', x=0.95, fontsize=14)
        ax.set_ylabel('True Positive Rate', ha='right', y=0.95, fontsize=14)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(loc='lower right', fontsize=14)
        ax.text(0.95, 0.20, f"AUC: {auc_score:.3f}", ha='right', va='bottom', transform=ax.transAxes, fontsize=14)

        # Save the plot
        atlasify("Internal", 
         f"{plot_config['title']} \n"
         r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "\n"
         r"$p_T > 1$GeV, $|\eta| < 4$")
        fig.savefig(os.path.join(config["stage_dir"], "roc_curve.png"))
        print(f'Finish plotting. Find the ROC curve at {os.path.join(config["stage_dir"], "roc_curve.png")}')

    def graph_region_efficiency_purity(self, plot_config, config):
        print("Plotting efficiency and purity by region")
        edge_truth, edge_regions, edge_positive  = [], [], []
        node_r, node_z, node_regions = [], [], []

        for event in tqdm(self.testset):
            with torch.no_grad():
                eval_dict = self.shared_evaluation(event.to(device), 0)
            event = eval_dict['batch']
            event.scores = torch.sigmoid(eval_dict['output'])

            edge_truth.append(event.y)
            edge_regions.append(event.x_region[event.edge_index[0]])  # Assign region depending on first node in edge
            edge_positive.append(event.scores > config["edge_cut"])

            node_r.append(event.x_r)
            node_z.append(event.x_z)
            node_regions.append(event.x_region)

        edge_truth = torch.cat(edge_truth).cpu().numpy()
        edge_regions = torch.cat(edge_regions).cpu().numpy()
        edge_positive = torch.cat(edge_positive).cpu().numpy()

        node_r = torch.cat(node_r).cpu().numpy()
        node_z = torch.cat(node_z).cpu().numpy()
        node_regions = torch.cat(node_regions).cpu().numpy()

        fig, ax = plot_eff_pur_region(edge_truth, edge_positive, edge_regions, node_r, node_z, node_regions, plot_config)
        fig.savefig(os.path.join(config["stage_dir"], "region_eff_pur.png"))
        print(f'Finish plotting. Find the plot at {os.path.join(config["stage_dir"], "region_eff_pur.png")}')


    def apply_score_cut(self, event, score_cut):
        """
        Apply a score cut to the event. This is used for the evaluation stage.
        """
        passing_edges_mask = event.scores >= score_cut
    
        event.graph_truth_map = graph_intersection(event.edge_index, event.track_edges, return_y_pred=False, return_y_truth=False, return_truth_to_pred=True)
        event.truth_map = graph_intersection(event.edge_index[:, passing_edges_mask], event.track_edges, return_y_pred=False, return_truth_to_pred=True)
        # remap_from_mask(event, passing_edges_mask)

    def apply_target_conditions(self, event, target_tracks):
        """
        Apply the target conditions to the event. This is used for the evaluation stage.
        Target_tracks is a list of dictionaries, each of which contains the conditions to be applied to the event.
        """
        passing_tracks = torch.ones(event.truth_map.shape[0], dtype = torch.bool).to(device)

        for condition_key, condition_val in target_tracks.items():
            condition_lambda = get_condition_lambda(condition_key, condition_val)
            passing_tracks = passing_tracks * condition_lambda(event)

        event.target_mask = passing_tracks

class GraphDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name = None, num_events = None, stage="fit", hparams={}, transform=None, pre_transform=None, pre_filter=None):
    def __init__(self, input_dir, data_name=None, num_events=None, stage="fit", hparams=None, transform=None, pre_transform=None, pre_filter=None):
        super().__init__(input_dir, transform, pre_transform, pre_filter)

        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.stage = stage

        self.input_paths = load_datafiles_in_dir(self.input_dir, self.data_name, self.num_events)
        self.input_paths.sort()  # We sort here for reproducibility

    def len(self):
        return len(self.input_paths)

    def get(self, idx):

        event_path = self.input_paths[idx]
        event = torch.load(event_path, map_location=torch.device("cpu"))
        if self.stage=='test':
            return event
        event = self.preprocess_event(event)

        # return (event, event_path) if self.stage == "predict" else event
        return event

    def preprocess_event(self, event):
        """
        Process event before it is used in training and validation loops
        """
        # print(event)
        if self.hparams.get('undirected'):
            event = self.to_undirected(event)
        event = self.apply_hard_cuts(event)
        event = self.construct_weighting(event)
        event = self.handle_edge_list(event)
        event = self.add_edge_features(event)
        event = self.scale_features(event)
        return event
        
    def apply_hard_cuts(self, event):
        """
        Apply hard cuts to the event. This is implemented by
        1. Finding which true edges are from tracks that pass the hard cut.
        2. Pruning the input graph to only include nodes that are connected to these edges.
        """

        if self.hparams is not None and "hard_cuts" in self.hparams.keys() and self.hparams["hard_cuts"]:
            assert isinstance(self.hparams["hard_cuts"], dict), "Hard cuts must be a dictionary"
            handle_hard_cuts(event, self.hparams["hard_cuts"])
        
        return event

    def construct_weighting(self, event):
        """
        Construct the weighting for the event
        """

        assert event.y.shape[0] == event.edge_index.shape[1], f"Input graph has {event.edge_index.shape[1]} edges, but {event.y.shape[0]} truth labels"

        if self.hparams is not None and "weighting" in self.hparams.keys():
            assert isinstance(self.hparams["weighting"], list) & isinstance(self.hparams["weighting"][0], dict), "Weighting must be a list of dictionaries"
            event.weights = handle_weighting(event, self.hparams["weighting"])
        else:
            event.weights = torch.ones_like(event.y, dtype=torch.float32)
        
        return event
            
    def handle_edge_list(self, event):

        if "input_cut" in self.hparams.keys() and self.hparams["input_cut"] and "scores" in event.keys:
            # Apply a score cut to the event
            self.apply_score_cut(event, self.hparams["input_cut"])

        # if "undirected" in self.hparams.keys() and self.hparams["undirected"]:
        #     # Flip event.edge_index and concat together
        #     self.to_undirected(event)
        return event
            
    
    def to_undirected(self, event):
        """
        Add the reverse of the edge_index to the event. This then requires all edge features to be duplicated.
        Additionally, the truth map must be duplicated.
        """

        num_edges = event.edge_index.shape[1]
        # Flip event.edge_index and concat together
        event.edge_index = torch.cat([event.edge_index, event.edge_index.flip(0)], dim=1)
        # event.edge_index, unique_edge_indices = torch.unique(event.edge_index, dim=1, return_inverse=True)
        num_track_edges = event.track_edges.shape[1]
        event.track_edges = torch.cat([event.track_edges, event.track_edges.flip(0)], dim=1)

        # Concat all edge-like features together
        for key in event.keys:
            if key=='truth_map': continue
            if isinstance(event[key], torch.Tensor) and ((event[key].shape[0] == num_edges)):
                event[key] = torch.cat([event[key], event[key]], dim=0)
                # event[key] = torch.zeros_like(event.edge_index[0], dtype=event[key].dtype).scatter(0, unique_edge_indices, event[key])
            
            # Concat track-like features for evaluation
            elif isinstance(event[key], torch.Tensor) and ((event[key].shape[0] == num_track_edges)):
                event[key] = torch.cat([event[key], event[key]], dim=0)    

        # handle truth_map separately
        truth_map = event.truth_map.clone()
        truth_map[truth_map >=0 ] = truth_map[truth_map >= 0] + num_edges
        event.truth_map = torch.cat([event.truth_map, truth_map], dim=0)
        return event

    def add_edge_features(self, event):
        if "edge_features" in self.hparams.keys():
            assert isinstance(self.hparams["edge_features"], list), "Edge features must be a list of strings"
            handle_edge_features(event, self.hparams["edge_features"])
        return event

    def scale_features(self, event):
        """
        Handle feature scaling for the event
        """

        if self.hparams is not None and "node_scales" in self.hparams.keys() and "node_features" in self.hparams.keys():
            assert isinstance(self.hparams["node_scales"], list), "Feature scaling must be a list of ints or floats"
            for i, feature in enumerate(self.hparams["node_features"]):
                assert feature in event.keys, f"Feature {feature} not found in event"
                event[feature] = event[feature] / self.hparams["node_scales"][i]
        
        return event
 
    def unscale_features(self, event):
        """
        Unscale features when doing prediction
        """

        if self.hparams is not None and "node_scales" in self.hparams.keys() and "node_features" in self.hparams.keys():
            assert isinstance(self.hparams["node_scales"], list), "Feature scaling must be a list of ints or floats"
            for i, feature in enumerate(self.hparams["node_features"]):
                assert feature in event.keys, f"Feature {feature} not found in event"
                event[feature] = event[feature] * self.hparams["node_scales"][i]
        return event

    def apply_score_cut(self, event, score_cut):
        """
        Apply a score cut to the event. This is used for the evaluation stage.
        """
        passing_edges_mask = event.scores >= score_cut
        num_edges = event.edge_index.shape[1]
        for key in event.keys:
            if isinstance(event[key], torch.Tensor) and event[key].shape and (event[key].shape[0] == num_edges or event[key].shape[-1] == num_edges):
                event[key] = event[key][..., passing_edges_mask]

        remap_from_mask(event, passing_edges_mask)
        return event
    
class HeteroGraphDataset(GraphDataset):

    def get_node_type(self, event):
        assert 'region_ids' in self.hparams.keys() and isinstance(self.hparams['region_ids'], list ), "To create a heterogeneous graph, must define region id"
        region = event.region
        node_type = torch.zeros_like(region, dtype=torch.int64)
        node_type_name = []

        for idx, region_id in enumerate(self.hparams['region_ids']):
            mask = torch.isin(region, torch.tensor(region_id['id']))
            node_type[mask] = idx
            node_type_name.append(region_id['name'])
        
        event.node_type = node_type
        event.node_type_name = node_type_name
        return event
    
    def get_edge_type(self, event):
        assert 'node_type' in event, "event must have node_type. Run it through self.get_node_type"
        assert 'region_ids' in self.hparams.keys() and isinstance(self.hparams['region_ids'], list ), "To create a heterogeneous graph, must define region id"
        edge_index = event.edge_index
        node_type = event.node_type
        edge_type = torch.zeros_like(edge_index[0], dtype=torch.int64)
        edge_type_name = []

        for id, link in enumerate(product(node_type.unique(), node_type.unique())):
            src, dst = link
            mask = ((node_type[edge_index[0]] == src) & (node_type[edge_index[1]] == dst))
            edge_type[mask] = id
            edge_type_name.append(
                (self.hparams['region_ids'][src]['name'], 'to', self.hparams['region_ids'][dst]['name'])
            )

        event.edge_type = edge_type
        event.edge_type_name = edge_type_name
        return event
    
    def convert_heterogeneous(self, event):
        assert 'node_type' in event and 'edge_type' in event and 'node_type_name' in event and 'edge_type_name' in event, "Must run through both self.get_node_type and self.get_edge_type"
        return event.to_heterogeneous(node_type=event.node_type, edge_type=event.edge_type, node_type_names=event.node_type_name, edge_type_names=event.edge_type_name)
    
    def get_input_data(self, event):
        event.input_node_features = torch.stack([event[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        edge_feature_list = self.hparams.get('edge_features', [])
        if len(edge_feature_list) > 0:
            event.input_edge_features = torch.stack([event[feature] for feature in edge_feature_list], dim=-1).float()
        return event
    
    def preprocess_event(self, event):
        event = super().preprocess_event(event)
        event = Data(**event.to_dict())
        event = self.get_input_data(event)
        event = self.get_node_type(event)
        event = self.get_edge_type(event)
        event = self.convert_heterogeneous(event)
        return event
         
