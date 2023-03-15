"""
This class represents the entire logic of the graph construction stage. In particular, it
1. Loads events from the Athena-dumped csv files
2. Processes them into PyG Data objects with the specificied structure (see docs)
3. Runs the training of the metric learning or module map
4. Can run inference to build graphs
5. Can run evaluation to plot/print the performance of the graph construction

TODO: Update structure with the latest Gravnet base class
"""

from pytorch_lightning import LightningModule
import torch.nn.functional as F
from torch_geometric.data import Dataset, DataLoader
import torch
import torchmetrics
import numpy as np

from gnn4itk_cf.utils import run_data_tests, load_datafiles_in_dir, handle_hard_node_cuts, get_optimizers
from .utils import create_track_features, apply_log_targets, conformal_mapping

class TrackRegressorStage(LightningModule):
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

    def train_dataloader(self):
        if self.trainset is not None:
            return DataLoader(
                self.trainset, batch_size=self.hparams["train_batch_size"], num_workers=32
            )  
        else:
            return None

    def val_dataloader(self):
        if self.valset is not None:
            return DataLoader(
                self.valset, batch_size=self.hparams["val_batch_size"], num_workers=32
            )  
        else:
            return None

    def test_dataloader(self):
        if self.testset is not None:
            return DataLoader(
                self.testset, batch_size=self.hparams["val_batch_size"], num_workers=0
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
    
    def training_step(self, batch, batch_idx):
        
        output = self(batch.x)
        loss = self.loss_function(output, batch)     

        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=self.hparams["train_batch_size"])

        return loss

    def loss_function(self, output, batch):
        """
        Applies a nodewise loss function to the output of the model, given the list of regression targets
        """

        output, truth, _ = self.prune_to_helix(output, batch)

        if "loss_function" not in self.hparams or self.hparams["loss_function"] == "mse":
            return F.mse_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "smooth":
            return F.smooth_l1_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "poisson":
            return F.poisson_nll_loss(output, truth, log_input=False)

    def prune_to_helix(self, output, batch):

        good_fit_mask = []

        for track in batch.x:
            # Reshape [27, 1] to [9, 3]
            track = track.reshape(9, 3)
            x, y, z = track[:, 0].cpu().numpy()*1000, track[:, 1].cpu().numpy()*1000, track[:, 2].cpu().numpy()*1000
            # Find the helix centre
            e, z0, eta, phi, pT, dev = conformal_mapping(x, y, z)
            if np.abs(eta) < 3 and np.abs(dev) < 1e-4 and np.abs(e) < 0.2:
                good_fit_mask.append(True)
            else:
                good_fit_mask.append(False)

        good_fit_mask = torch.tensor(good_fit_mask).to(output.device)

        output = output[good_fit_mask].float()
        truth = batch.y[good_fit_mask].float()

        return output, truth, good_fit_mask

    def shared_evaluation(self, batch, batch_idx):
        
        output = self(batch.x)

        loss = self.loss_function(output, batch)   

        output, all_truth, _ = self.prune_to_helix(output, batch)

        return {"loss": loss, "all_truth": all_truth, "output": output}

    def validation_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def test_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def validation_epoch_end(self, outputs):

        if len(outputs) > 0 and  hasattr(self, "trainer") and self.trainer.state.stage in ["train", "validate"]:
            loss = torch.stack([x["loss"] for x in outputs]).mean()
            output = torch.cat([x["output"] for x in outputs]).squeeze()
            all_truth = torch.cat([x["all_truth"] for x in outputs]).squeeze()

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
                        "output_mean": output_mean, "output_std": output_std, "truth_mean": truth_mean, "truth_std": truth_std, "lr": current_lr}, on_step=False, on_epoch=True, batch_size=self.hparams["val_batch_size"])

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
        self.scale_features(event)
        self.create_track_features(event)
        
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

        event["x_coord"], event["y_coord"] = event["x"], event["y"]      

    def create_track_features(self, event):
        """
        Create pdgId classes for the event. This is implemented by creating a new node feature called "x_pdgId_class" which is a 
        one-hot encoding of the pdgId.
        """

        # Remove all features except for those in the node_features list and pt and track_edges and particle_id
        for key in event.keys:
            if key not in self.hparams["node_features"] and key != "pt" and key != "track_edges" and key != "particle_id" and key != "x" and key != "y":
                delattr(event, key)

                
        if self.hparams is not None and "num_hits" in self.hparams.keys() and self.hparams["num_hits"]:
            create_track_features(event, self.hparams["num_hits"], self.hparams["node_features"])

        if self.hparams is not None and "log_target" in self.hparams.keys() and self.hparams["log_target"]:
            apply_log_targets(event)

        # for key in self.hparams["node_features"] + ["track_edges", "particle_id", "pt"]:
        #     event[key] = event[key].unsqueeze(-1)

        event.track_edges = event.track_edges.T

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
