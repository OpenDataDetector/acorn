from torch_geometric.data import Dataset
from torch_geometric.data import Data
import numpy as np
import torch
import warnings
from typing import Type
import functools

import torch.nn.functional as F

from ..track_regressor_stage import TrackRegressorStage
from .utils import make_mlp


class ToyRegressorMLP(TrackRegressorStage):
    def __init__(self, hparams):
        super().__init__(hparams)

        # Construct architecture
        # -------------------------

        input_dim = hparams["track_length"] * 2 if "track_length" in hparams and hparams["track_length"] else hparams["num_layers"] * 2

        self.network = make_mlp(
            int(input_dim),
            [hparams["hidden"]] * hparams["nb_layer"] + [1],
            hidden_activation=hparams["activation"],
            output_activation=None,
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
        )

        if "dataset" not in hparams or hparams["dataset"] == "infinite":
            self.dataset_class = ToyGraphDataset
            print("Using infinite dataset")
        elif hparams["dataset"] == "finite":
            self.dataset_class = ToyGraphDatasetFinite
            print("Using finite dataset")
        else:
            raise ValueError(f"Unknown dataset type {hparams['dataset']}")


        self.save_hyperparameters(hparams)

    def forward(self, x):

        x = self.network(x)

        return x

    def loss_function(self, output, batch):
        """
        Applies a nodewise loss function to the output of the model, given the list of regression targets
        """

        truth = batch.pt

        if "loss_function" not in self.hparams or self.hparams["loss_function"] == "mse":
            return F.mse_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "smooth":
            return F.smooth_l1_loss(output.squeeze(), truth.squeeze())
        elif self.hparams["loss_function"] == "poisson":
            return F.poisson_nll_loss(output, truth, log_input=False)

    def shared_evaluation(self, batch, batch_idx):
        
        output = self(batch.x)

        loss = self.loss_function(output, batch)   

        return {"loss": loss, "all_truth": batch.pt, "output": output}
    
def ignore_warning(warning: Type[Warning]):
    """
    Ignore a given warning occurring during method execution.
    Args:
        warning (Warning): warning type to ignore.
    Returns:
        the inner function
    """

    def inner(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category= warning)
                return func(*args, **kwargs)

        return wrapper

    return inner

class ToyGraphDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name = None, num_events = None, stage="fit", hparams=None, transform=None, pre_transform=None, pre_filter=None, **kwargs):
        super().__init__(input_dir, transform, pre_transform, pre_filter)
        
        self.hparams = hparams
        self.num_events = num_events
        
    def len(self):
        return self.num_events

    def get(self, idx):

        return self.generate_toy_event()
        
    @ignore_warning(RuntimeWarning)
    def generate_toy_event(self):

        tracks = []
        # Generate all the tracks
        while len(tracks) < self.hparams["num_tracks"]:
            track = self.generate_single_track( self.hparams["min_pt"], self.hparams["max_pt"], self.hparams["num_layers"], self.hparams["detector_width"])
            if len(track[0]) == self.hparams["num_layers"]:
                if "track_length" in self.hparams and self.hparams["track_length"]:
                    
                    # Mask a random number of layers between random_start and random_start + track_length
                    mask = np.zeros(self.hparams["num_layers"], dtype=bool)
                    random_start = np.random.randint(0, self.hparams["num_layers"] - self.hparams["track_length"] + 1)
                    mask[random_start:random_start + self.hparams["track_length"]] = True
                    track[0] = track[0][mask]
                    
                tracks.append(track)

        # Stack together track features
        x = np.vstack([track[0].flatten() for track in tracks])
        pt = np.vstack([track[1] for track in tracks])

        return Data(x= torch.from_numpy(x).float(), pt = torch.from_numpy(pt).float())

    def generate_single_track(self, min_pt, max_pt, num_layers, detector_width):

        pt = np.random.uniform(min_pt, max_pt)
        theta = np.random.uniform(0, np.pi)
        sign = np.random.choice([-1, 1])

        x = np.linspace(0.05, detector_width + 0.05, num = num_layers, endpoint=False)
        y = sign*(np.sqrt(pt**2 - (x - pt*np.cos(theta))**2) - pt*np.sin(theta))
        
        mask = (y == y)
        x, y = x[mask], y[mask]

        return [np.vstack([x, y]).T, pt]

class ToyGraphDatasetFinite(ToyGraphDataset):
    """
    The custom GNN dataset to create a finite number of events
    """

    def __init__(self, input_dir, data_name = None, num_events = None, stage="fit", hparams=None, transform=None, pre_transform=None, pre_filter=None, **kwargs):
        super().__init__(input_dir, data_name, num_events, stage, hparams, transform, pre_transform, pre_filter, **kwargs)

        self.hparams = hparams
        self.num_events = num_events

        self.events = []
        self.events.extend(self.generate_toy_event() for _ in range(self.num_events))
        
    def len(self):
        return self.num_events

    def get(self, idx):

        return self.events[idx]