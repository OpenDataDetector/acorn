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

import warnings
import torch

from gnn4itk_cf.utils import make_mlp
from ..edge_classifier_stage import EdgeClassifierStage
from torch_geometric.data import Dataset

from gnn4itk_cf.utils import load_datafiles_in_dir

class PermutationInvariantFilter(EdgeClassifierStage):

    """
    An edge classifier that is permutation invariant.
    """

    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """
        # self.dataset_class = EdgesDataset

        self.save_hyperparameters(hparams)

        hparams["batchnorm"] = (
            False if "batchnorm" not in hparams else hparams["batchnorm"]
        )

        # Setup input network
        # Construct the DeepSet architecture
        num_node_features = len(hparams["node_features"])
        self.encoder = make_mlp(
            num_node_features,
            [hparams["hidden"]] * hparams["nb_layer"],
            layer_norm=True,
            batch_norm=False,
            output_activation=hparams["hidden_activation"],
            hidden_activation=hparams["hidden_activation"],
        )
        self.decoder = make_mlp(
            hparams["hidden"] + num_node_features   ,
            [hparams["hidden"], 1],
            layer_norm=True,
            batch_norm=False,
            output_activation=None,
            hidden_activation=hparams["hidden_activation"],
        )

    # def forward(self, batch):

    #     x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
    #     start, end = batch.edge_index
    #     encoded = self.encoder(x)

    #     summed_encoded_edge_info = (encoded[end] - encoded[start]) / 2
    #     summed_edge_info = (x[end] - x[start]) / 2
    #     summed_info = torch.cat([summed_edge_info, summed_encoded_edge_info], dim=-1)
    #     return self.decoder(summed_info).squeeze(-1)

    def forward(self, senders, receivers):
        encoded_senders = self.encoder(senders)
        encoded_receivers = self.encoder(receivers)

        summed_encoded_edge_info = (encoded_receivers - encoded_senders) / 2
        summed_edge_info = (receivers - senders) / 2
        summed_info = torch.cat([summed_edge_info, summed_encoded_edge_info], dim=-1)
        return self.decoder(summed_info).squeeze(-1)

    def training_step(self, batch, batch_idx):

        batch = self.subsample(batch, self.hparams["ratio"])
        output = self.memory_robust_eval(batch)
        loss = self.loss_function(output, batch)

        # log the metrics
        all_truth = batch.y.bool()
        target_truth = (batch.weights > 0) & all_truth
        self.log_metrics(output, all_truth, target_truth, loss, "train")
        return loss


    def subsample(self, batch, ratio):
        """
        Samples all the true signal edges, and a number of fake edges equal to the number of true signal edges times the ratio.
        Then combines those edges and shuffles them.
        """
        sample_signal_true = torch.where(batch.y.bool() & (batch.weights > 0))[0]
        num_signal_true = sample_signal_true.shape[0]
        sample_negatives = self.get_negatives(batch, num_signal_true, ratio)

        sample_combined = torch.cat([sample_signal_true, sample_negatives])
        sample_combined = sample_combined[torch.randperm(sample_combined.shape[0])]
        batch.edge_index = batch.edge_index[:, sample_combined]
        batch.y = batch.y[sample_combined]
        batch.weights = batch.weights[sample_combined]

        return batch

    def get_negatives(self, batch, num_true, ratio):
        """
        Samples the negatives.
        The number of negatives is equal to the number of true signal edges times the ratio.
        """
        negative_mask = ((batch.y == 0) & (batch.weights != 0)) | (batch.weights < 0)
        negative_sample = torch.where(negative_mask)[0]

        # Sample random set of negatives equal to num_true * ratio
        num_negatives = int(num_true * ratio)
        return negative_sample[torch.randperm(negative_sample.shape[0])][:num_negatives]

    def memory_robust_eval(self, batch):
        """
        A recursive function that splits the batch into smaller batches and evaluates them one by one. If there is a memory error, it splits the batch in half and tries again.
        """
        n = 1
        if hasattr(self, "cached_n"):
            n = self.cached_n

        while n <= 256:
            try:
                output = self.split_batch(batch, n)
                self.cached_n = n
                return output
            except RuntimeError as e:
                if "out of memory" in str(e):
                    n *= 2
                else:
                    raise e

        raise RuntimeError(f"Splitting into 256 parts was not enough for "
                           f"{batch.edge_index.shape[1]} edges")

    def split_batch(self, batch, n):
        if hasattr(self, "cached_n") and n > self.cached_n:
            warnings.warn(f"Splitting {batch.edge_index.shape[1]} edges and {batch.x.shape[0]} "
                          f"nodes to {n} parts.")
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

        outputs = []
        x = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        for edge_index in torch.tensor_split(batch.edge_index, n, dim=1):
            senders, receivers = x[edge_index[0]], x[edge_index[1]]
            outputs.append(self(senders, receivers))

        return torch.cat(outputs)


class EdgesDataset(Dataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(self, input_dir, data_name,
                 num_events, stage, hparams,
                 transform=None, pre_transform=None, pre_filter=None
                 ):
        super().__init__(input_dir, transform, pre_transform, pre_filter)

        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.stage = stage

        self.input_paths = load_datafiles_in_dir(self.input_dir, self.data_name, self.num_events)
        self.input_paths.sort()  # We sort here for reproducibility

        self.batch_size = hparams["batch_size"]
        # calculate the total number of edges in the dataset
        # split them into chunks of batch_size


    def len(self):
        return len(self.input_paths)

    def get(self, idx):

        event_path = self.input_paths[idx]
        event = torch.load(event_path, map_location=torch.device("cpu"))
        self.preprocess_event(event)

        return event

    def has_hparam(self, param_name):
        return (self.hparams is not None
                and param_name in self.hparams
                and self.hparams[param_name] is not None)


    def preprocess_event(self, event):
        """
        Process event before it is used in training and validation loops
        """
        self.scale_features(event)


    def scale_features(self, event):
        """
        Handle feature scaling for the event
        """

        if self.hparams is not None and "node_scales" in self.hparams.keys() and "node_features" in self.hparams.keys():
            assert isinstance(self.hparams["node_scales"], list), "Feature scaling must be a list of ints or floats"
            for i, feature in enumerate(self.hparams["node_features"]):
                assert feature in event.keys, f"Feature {feature} not found in event"
                event[feature] = event[feature] / self.hparams["node_scales"][i]
