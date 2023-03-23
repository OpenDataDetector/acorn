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
from torch_geometric.nn import aggr

from gnn4itk_cf.utils import load_datafiles_in_dir, handle_hard_node_cuts, get_optimizers, handle_weighting, map_tensor_handler
from .utils import build_edges, graph_intersection, build_signal_edges

class HybridRegressorStage(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """
        
        self.trainset, self.valset, self.testset = None, None, None
        self.dataset_class = GraphDataset
        self.median_aggregation = aggr.MedianAggregation()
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
        """
        Inputs batch to the model, which returns an embedding and a pt prediction.
        Applies a loss function to the output of the model, given the list of regression targets and embedding
        """
        
        # Get input data and run through model
        embedding, pt_pred, node_labels = self(batch)

        # Get training edge and truth
        batch.edge_index = self.get_training_edges(embedding, batch)
        batch.edge_index, batch.y, batch.truth_map, _ = self.get_embedding_truth(batch, batch.edge_index)
        pt_truth = self.get_pt_truth(batch, node_labels)
        weights = self.get_weights(batch)

        # Calculate loss
        loss, _, _ = self.loss_function(embedding, batch.y, batch.edge_index, pt_pred, pt_truth, weights)     
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=self.hparams["train_batch_size"])

        return loss

    def get_embedding_truth(self, batch, pred_edges):

        # Calculate truth from intersection between Prediction graph and Truth graph
        if "undirected" in self.hparams and self.hparams["undirected"]:
            true_edges = torch.cat(
                [batch.track_edges, batch.track_edges.flip(0)], dim=-1
            )
        else:
            true_edges = batch.track_edges

        pred_edges, truth, truth_map = graph_intersection(pred_edges, true_edges, return_y_pred=True, return_truth_to_pred=True, unique_pred=False)

        return pred_edges, truth, truth_map, true_edges

    def get_pt_truth(self, batch, node_labels):
        """
        Given the labels for each node, do a median aggregation on the batch.pt_nodewise to get the truth for each track
        """

        return self.median_aggregation(batch.pt_nodewise, node_labels)

    def get_weights(self, batch):#, true_edges, truth_map):

        return handle_weighting(batch, self.hparams["weighting"])#, true_edges=true_edges, truth_map=truth_map)

    def loss_function(self, embedding_pred, embedding_truth, edges, pt_pred, pt_truth, weights):
        """
        Calculates hinge embedding loss, and MSE/Smooth loss. Takes a weighted sum of the two.
        """

        # Calculate hinge embedding loss
        d = self.get_distances(embedding_pred, edges)
        hinge_loss = self.weighted_hinge_loss(embedding_truth, d, weights)

        # Calculate regression loss
        if "loss_function" not in self.hparams or self.hparams["loss_function"] == "mse":
            regression_loss = F.mse_loss(pt_pred.squeeze(), pt_truth.squeeze())
        elif self.hparams["loss_function"] == "smooth":
            regression_loss = F.smooth_l1_loss(pt_pred.squeeze(), pt_truth.squeeze())
        else:
            raise ValueError("Loss function not recognized")

        total_loss = self.loss_weighting["hinge_weight"] * hinge_loss + self.loss_weighting["regression_weight"] * regression_loss

        # Calculate weighted sum of losses
        return total_loss, hinge_loss, regression_loss

    def get_training_edges(self, embedding, batch):

        # Instantiate empty prediction edge list
        training_edges = torch.empty([2, 0], dtype=torch.int64, device=self.device)

        query_indices, query = self.get_query_points(batch, embedding)
        
        # Append Hard Negative Mining (hnm) with KNN graph
        training_edges = self.append_hnm_pairs(training_edges, query, query_indices, embedding)

        # Append random edges pairs (rp) for stability
        training_edges = self.append_random_pairs(training_edges, query_indices, embedding)

        # Append true signal edges
        training_edges = self.append_signal_edges(batch, training_edges)

        # Remove duplicate edges
        training_edges = torch.unique(training_edges, dim=-1)

        return training_edges

    def weighted_hinge_loss(self, truth, d, weights):
        """
        Calculates the weighted hinge loss

        Given a set of edges, we partition into signal true (truth=1, weight>0), background true (truth=1, weight=0 or weight<0) and false (truth=0). 
        The choice of weights for each set (as specified in the weighting config) defines how these are treated. Weights of 0 are simply masked from the loss function.
        Weights below 0 are treated as false, such that background true edges can be treated as false edges. The same behavior is used in calculating metrics.

        Args:
            truth (``torch.tensor``, required): The truth tensor of composed of 0s and 1s, of shape (E,)
            d (``torch.tensor``, required): The distance tensor between nodes at edges[0] and edges[1] of shape (E,)
            weights (``torch.tensor``, required): The weight tensor of shape (E,)
        Returns:
            ``torch.tensor`` The weighted hinge loss mean as a tensor
        """
        
        negative_mask = ((truth == 0) & (weights != 0)) | (weights < 0) 

        # Handle negative loss, but don't reduce vector
        negative_loss = torch.nn.functional.hinge_embedding_loss(
            d[negative_mask],
            torch.ones_like(d[negative_mask])*-1,
            margin=self.hparams["margin"]**2,
            reduction= "none",
        )

        # Now reduce the vector with non-zero weights
        negative_loss = torch.mean(negative_loss * weights[negative_mask].abs())

        positive_mask = (truth == 1) & (weights > 0)

        # Handle positive loss, but don't reduce vector
        positive_loss = torch.nn.functional.hinge_embedding_loss(
            d[positive_mask],
            torch.ones_like(d[positive_mask]),
            margin=self.hparams["margin"]**2,
            reduction= "none",
        )

        # Now reduce the vector with non-zero weights
        positive_loss = torch.mean(positive_loss * weights[positive_mask].abs())

        return negative_loss + positive_loss

    def shared_evaluation(self, batch, batch_idx):
        
        # Get input data and run through model
        embedding, pt_pred, node_labels = self(batch)

        # Build whole KNN graph
        batch.edge_index = build_edges(
            query=embedding, database=embedding, indices=None, r_max=self.hparams["r_train"], k_max=self.hparams["knn_val"], backend="FRNN"
        )

        # Get truth
        pt_truth = self.get_pt_truth(batch, node_labels)
        batch.edge_index, batch.y, batch.truth_map, true_edges = self.get_embedding_truth(batch, batch.edge_index)

        # Get weights
        weights = self.get_weights(batch)

        # Calculate loss
        total_loss, hinge_loss, regression_loss = self.loss_function(embedding, batch.y, batch.edge_index, pt_pred, pt_truth, weights)

        if hasattr(self, "trainer") and self.trainer.state.stage in ["train", "validate"]:
            self.log_metrics(batch, total_loss, hinge_loss, regression_loss, pt_pred, pt_truth, batch.y, batch.edge_index, true_edges, weights)

        # return {"total_loss": total_loss, "hinge_loss": hinge_loss, "regression_loss": regression_loss,
                #  "pt_truth": pt_truth, "pt_pred": pt_pred, "embedding_truth": batch.y, "embedding_pred": batch.edge_index, "weights": weights}

        return total_loss

    def validation_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    def test_step(self, batch, batch_idx):

        return self.shared_evaluation(batch, batch_idx)

    # def validation_epoch_end(self, outputs):

    #     if len(outputs) > 0 and  hasattr(self, "trainer") and self.trainer.state.stage in ["train", "validate"]:
    #         total_loss = torch.stack([x["total_loss"] for x in outputs]).mean()
    #         hinge_loss = torch.stack([x["hinge_loss"] for x in outputs]).mean()
    #         regression_loss = torch.stack([x["regression_loss"] for x in outputs]).mean()
    #         pt_pred = torch.cat([x["pt_pred"] for x in outputs]).squeeze()
    #         pt_truth = torch.cat([x["pt_truth"] for x in outputs]).squeeze()
    #         embedding_truth = torch.cat([x["embedding_truth"] for x in outputs]).squeeze()
    #         embedding_pred = torch.cat([x["embedding_pred"] for x in outputs], dim=-1).squeeze()
    #         weights = torch.cat([x["weights"] for x in outputs], dim=-1).squeeze()

    #         self.log_metrics(total_loss, hinge_loss, regression_loss, pt_pred, pt_truth, embedding_truth, embedding_pred, weights)

    def log_metrics(self, batch, total_loss, hinge_loss, regression_loss, pt_pred, pt_truth, embedding_truth, embedding_pred, true_edges, weights):

        """
        We are now logging metrics for a regression target, so we need to use the regression metrics
        """

        ### pT Regression Metrics ###

        # Mean absolute error
        mae = torchmetrics.functional.regression.mean_absolute_error(pt_pred, pt_truth)
        mape = torchmetrics.functional.regression.mean_absolute_percentage_error(pt_pred, pt_truth)

        # Get high order statistics about distribution of predictions and truth
        output_mean = torch.mean(pt_pred, dim=0)
        output_std = torch.std(pt_pred, dim=0)
        truth_mean = torch.mean(pt_truth, dim=0)
        truth_std = torch.std(pt_truth, dim=0)

        ### Embedding Metrics ###

        # Get the true edges
        signal_true_edges = build_signal_edges(batch, self.hparams["weighting"], true_edges)
        true_edges_pred = embedding_pred[:, embedding_truth == 1]
        signal_true_edges_pred = embedding_pred[:, (embedding_truth == 1) & (weights > 0)]

        # Calculate the efficiency and purity
        total_eff = true_edges_pred.shape[1] / true_edges.shape[1]
        signal_eff = signal_true_edges_pred.shape[1] / signal_true_edges.shape[1]
        total_pur = true_edges_pred.shape[1] / embedding_pred.shape[1]
        signal_pur = signal_true_edges_pred.shape[1] / embedding_pred.shape[1]
        f1 = 2 * (signal_eff * signal_pur) / (signal_eff + signal_pur)


        # Log metrics
        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log_dict({"val_loss_total": total_loss, "val_loss_embedding": hinge_loss, "val_loss_pt": regression_loss,
                       "pt_output_mean": output_mean, "pt_output_std": output_std, "pt_truth_mean": truth_mean, "pt_truth_std": truth_std,
                       "pt_mae": mae, "pt_mape": mape, "total_eff": total_eff, "signal_eff": signal_eff, "total_pur": total_pur, "signal_pur": signal_pur, "f1": f1, "lr": current_lr}, on_step=False, on_epoch=True, batch_size=self.hparams["val_batch_size"])
    
    def get_query_points(self, batch, spatial):

        query_indices = torch.arange(len(spatial), device=self.device)
        query_indices = query_indices[torch.randperm(len(query_indices))][
            : self.hparams["points_per_batch"]
        ]
        query = spatial[query_indices]       

        return query_indices, query

    def append_hnm_pairs(self, e_spatial, query, query_indices, spatial, r_train=None, knn=None):
        if r_train is None:
            r_train = self.hparams["r_train"]
        if knn is None:
            knn = self.hparams["knn_train"]
        
        knn_edges = build_edges(
            query=query,
            database=spatial,
            indices=query_indices,
            r_max=r_train,
            k_max=knn,
            backend="FRNN",
            return_indices=False
        )

        e_spatial = torch.cat([e_spatial, knn_edges], dim=-1)

        return e_spatial

    def append_random_pairs(self, e_spatial, query_indices, spatial):
        n_random = int(self.hparams["randomisation"] * len(query_indices))
        indices_src = torch.randint(
            0, len(query_indices), (n_random,), device=self.device
        )
        indices_dest = torch.randint(0, len(spatial), (n_random,), device=self.device)
        random_pairs = torch.stack([query_indices[indices_src], indices_dest])

        e_spatial = torch.cat(
            [e_spatial, random_pairs],
            dim=-1,
        )
        return e_spatial

    def append_signal_edges(self, batch, edges):

        # Instantiate bidirectional truth (since KNN prediction will be bidirectional)
        if "undirected" in self.hparams and self.hparams["undirected"]:
            true_edges = torch.cat(
                [batch.track_edges, batch.track_edges.flip(0)], dim=-1
            )
        else:
            true_edges = batch.track_edges

        # Append the signal edges
        signal_true_edges = build_signal_edges(
            batch,
            self.hparams["weighting"],
            true_edges
        )

        edges = torch.cat(
            [edges, signal_true_edges], dim=-1,
        )

        return edges

    def get_distances(self, embedding, pred_edges):
        reference = embedding[pred_edges[1]]
        neighbors = embedding[pred_edges[0]]

        try: # This can be resource intensive, so we chunk it if it fails
            d = torch.sum((reference - neighbors) ** 2, dim=-1)
        except RuntimeError:
            d = [torch.sum((ref - nei) ** 2, dim=-1) for ref, nei in zip(reference.chunk(10), neighbors.chunk(10))]
            d = torch.cat(d)
        
        return d
    
    @property
    def loss_weighting(self):
        if "loss_weighting" not in self.hparams:
            return {"hinge_weight": 1.0, "regression_weight": 1.0}
        else:
            if isinstance(self.hparams["loss_weighting"]["hinge_weight"], float):
                hinge_weight = self.hparams["loss_weighting"]["hinge_weight"]
            elif isinstance(self.hparams["loss_weighting"]["hinge_weight"], list):
                hinge_weight_list = self.hparams["loss_weighting"]["hinge_weight"]
                if len(hinge_weight_list) == 2:
                    hinge_weight = hinge_weight_list[0] + (hinge_weight_list[1] - hinge_weight_list[0]) * self.trainer.current_epoch / self.hparams["max_epochs"]
                elif len(hinge_weight_list) == 3:
                    if self.trainer.current_epoch < self.hparams["max_epochs"] / 2:
                        hinge_weight = hinge_weight_list[0] + (hinge_weight_list[1] - hinge_weight_list[0]) * self.trainer.current_epoch / (self.hparams["max_epochs"] / 2)
                    else:
                        hinge_weight = hinge_weight_list[1] + (hinge_weight_list[2] - hinge_weight_list[1]) * (self.trainer.current_epoch - self.hparams["max_epochs"] / 2) / (self.hparams["max_epochs"] / 2)
                else:
                    raise ValueError("hinge_weight list must be of length 2 or 3")
            else:
                raise ValueError("hinge_weight must be a float or a list")
            
            if isinstance(self.hparams["loss_weighting"]["regression_weight"], float):
                regression_weight = self.hparams["loss_weighting"]["regression_weight"]
            elif isinstance(self.hparams["loss_weighting"]["regression_weight"], list):
                regression_weight_list = self.hparams["loss_weighting"]["regression_weight"]
                if len(regression_weight_list) == 2:
                    regression_weight = regression_weight_list[0] + (regression_weight_list[1] - regression_weight_list[0]) * self.trainer.current_epoch / self.hparams["max_epochs"]
                elif len(regression_weight_list) == 3:
                    if self.trainer.current_epoch < self.hparams["max_epochs"] / 2:
                        regression_weight = regression_weight_list[0] + (regression_weight_list[1] - regression_weight_list[0]) * self.trainer.current_epoch / (self.hparams["max_epochs"] / 2)
                    else:
                        regression_weight = regression_weight_list[1] + (regression_weight_list[2] - regression_weight_list[1]) * (self.trainer.current_epoch - self.hparams["max_epochs"] / 2) / (self.hparams["max_epochs"] / 2)
                else:
                    raise ValueError("regression_weight list must be of length 2 or 3")
            else:
                raise ValueError("regression_weight must be a float or a list")

        return {"hinge_weight": hinge_weight, "regression_weight": regression_weight}


    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_idx, optimizer_closure=None, on_tpu=False, using_lbfgs=False):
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

    def create_track_features(self, event):
        """
        Create nodewise pT
        """

        event.pt_nodewise = map_tensor_handler(event.pt, output_type="node-like", input_type="track-like", track_edges=event.track_edges).float().unsqueeze(-1)
        event.message_edges = self.create_message_edges(event)

    def create_message_edges(self, event):
        """
        Create message edges for the event
        """
        
        if self.hparams is not None and "message_edges" in self.hparams.keys():
            if self.hparams["message_edges"] == "perfect":
                return event.track_edges
            else:
                raise NotImplementedError("Only true message edges are implemented")           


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
