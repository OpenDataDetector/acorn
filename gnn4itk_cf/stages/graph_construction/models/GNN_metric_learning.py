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

# 3rd party imports
from ..graph_construction_stage import GraphConstructionStage
import torch.nn.functional as F

from pytorch_lightning import LightningModule
from torch_geometric.data import DataLoader, Dataset
import torch
from torch_geometric.nn import aggr, knn_graph, radius_graph
from torch_scatter import scatter_add
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import cuml
import cudf
import numpy as np
import cupy as cp

import logging

# Local imports
from .utils import make_mlp, build_edges, graph_intersection
from .metric_learning import GraphDataset
from ..utils import build_signal_edges  # handle_weighting
from gnn4itk_cf.utils import (
    load_datafiles_in_dir,
    handle_hard_node_cuts,
    handle_weighting,
)


class GNNMetricLearning(GraphConstructionStage, LightningModule):
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different embedding training regimes
        """

        # Construct the MLP architecture
        in_channels = len(hparams["node_features"])

        self.node_encoder = make_mlp(
            in_channels,
            hparams["emb_hidden"],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            hidden_activation=hparams["hidden_activation"],
            output_activation=hparams["output_activation"],
        )
        hidden_dim = [hparams["emb_hidden"][-1]] + [hparams["hidden"][-1]] * hparams["n_graph_iters"]

        # The node network computes new node features
        if not hparams["node_net_recurrent"]:
            self.node_networks = nn.ModuleList(
                [
                    make_mlp(
                        (len(hparams["aggregation"]) + 1) * hidden_dim[i],
                        hparams["hidden"],
                        layer_norm=hparams["layernorm"],
                        batch_norm=hparams["batchnorm"],
                        hidden_activation=hparams["hidden_activation"],
                        output_activation=hparams["output_activation"],
                    )
                    for i in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.node_network = make_mlp(
                (len(hparams["aggregation"]) + 1) * hidden_dim[0],
                hparams["hidden"],
                layer_norm=hparams["layernorm"],
                batch_norm=hparams["batchnorm"],
                output_activation=hparams["output_activation"],
                hidden_activation=hparams["hidden_activation"],
            )

        self.aggregation = aggr.MultiAggregation(
            hparams["aggregation"], mode="cat"
        )

        # self.clusterer = cuml.cluster.hdbscan.HDBSCAN(min_cluster_size=3, allow_single_cluster=True, cluster_selection_epsilon=0)

        self.dataset_class = GraphDataset
        self.use_pyg = True
        self.save_hyperparameters(hparams)

    def forward(self, batch, **kwargs):
        x = torch.stack(
            [batch[feature] for feature in self.hparams["node_features"]], dim=-1
        ).float()

        x = self.node_encoder(x)
        if self.hparams["embedding_norm"]:
            x = F.normalize(x)

        # Loop over iterations of edge and node networks
        for i in range(self.hparams["n_graph_iters"]):
            # KNN
            edge_index = knn_graph(x, k=self.hparams["knn_train"], cosine=False, loop=False)

            # AGG
            start, end = edge_index
            # agg = scatter_add((x[start] - x[end]) / torch.sum((x[start] - x[end])**2, dim=1), end, dim=0, dim_size=x.shape[0])
            # agg = scatter_add(x[start] - x[end], end, dim=0, dim_size=x.shape[0])
            agg = self.aggregation(x[start] - x[end], end, dim=0, dim_size=x.shape[0])
            x = torch.cat([x, agg], dim=1)

            # MLP
            if not self.hparams["node_net_recurrent"]:
                x = self.node_networks[i](x)
            else:
                x = self.node_network(x)
            if self.hparams["embedding_norm"]:
                x = F.normalize(x)

        return x

    def setup(self, stage="fit"):
        self.load_data(self.hparams["input_dir"], stage)

    def load_data(self, input_dir, stage):
        for data_name, data_num in zip(
            ["trainset", "valset", "testset"], self.hparams["data_split"]
        ):
            if data_num > 0:
                dataset = self.dataset_class(
                    input_dir,
                    data_name,
                    data_num,
                    stage,
                    self.hparams,
                )
                setattr(self, data_name, dataset)

        print(
            f"Loaded {len(self.trainset) if self.trainset else 0} training events,"
            f" {len(self.valset) if self.valset else 0} validation events and {len(self.testset) if self.testset else 0} testing"
            " events"
        )

    def train_dataloader(self):
        if self.trainset is None:
            return None
        num_workers = (
            16
            if (
                "num_workers" not in self.hparams or self.hparams["num_workers"] is None
            )
            else self.hparams["num_workers"][0]
        )
        return DataLoader(self.trainset, batch_size=1, num_workers=num_workers)

    def val_dataloader(self):
        if self.valset is None:
            return None
        num_workers = (
            16
            if (
                "num_workers" not in self.hparams or self.hparams["num_workers"] is None
            )
            else self.hparams["num_workers"][1]
        )
        return DataLoader(self.valset, batch_size=1, num_workers=num_workers)

    def test_dataloader(self):
        if self.testset is None:
            return None
        num_workers = (
            16
            if (
                "num_workers" not in self.hparams or self.hparams["num_workers"] is None
            )
            else self.hparams["num_workers"][2]
        )
        return DataLoader(self.testset, batch_size=1, num_workers=num_workers)

    def predict_dataloader(self):
        dataloaders = []
        for i, (data_name, data_num) in enumerate(
            zip(["trainset", "valset", "testset"], self.hparams["data_split"])
        ):
            if data_num > 0:
                dataset = getattr(self, data_name)
                num_workers = (
                    16
                    if (
                        "num_workers" not in self.hparams
                        or self.hparams["num_workers"] is None
                    )
                    else self.hparams["num_workers"][i]
                )
                dataloaders.append(
                    DataLoader(dataset, batch_size=1, num_workers=num_workers)
                )
        return dataloaders

    def configure_optimizers(self):
        optimizer = [
            torch.optim.AdamW(
                self.parameters(),
                lr=(self.hparams["lr"]),
                betas=(0.9, 0.999),
                eps=1e-08,
                amsgrad=True,
            )
        ]
        scheduler = [
            {
                "scheduler": torch.optim.lr_scheduler.StepLR(
                    optimizer[0],
                    step_size=self.hparams["patience"],
                    gamma=self.hparams["factor"],
                ),
                "interval": "epoch",
                "frequency": 1,
            }
        ]
        return optimizer, scheduler

    def signal_loss(self, batch):
        return self.hinge_loss(batch, batch.track_edges, y=torch.ones(batch.track_edges.shape[1], device=self.device))

    def knn_loss(self, batch, k):
        knn_edges = knn_graph(batch.embedding, k=k, cosine=False, loop=False)
        y = self.get_target(batch, knn_edges)
        tp = torch.sum(y == 1)
        return self.hinge_loss(batch, knn_edges, y=y), tp, len(y)

    def random_loss(self, batch):
        random_edges = torch.randint(0, batch.embedding.shape[0], (2, self.hparams["randomisation"]), device=self.device)
        return self.hinge_loss(batch, random_edges)

    def loss_function(self, batch, signal_edges, knn_edges, random_edges):
        signal_loss = self.hinge_loss(batch, signal_edges, y=torch.ones(signal_edges.shape[1], device=self.device))
        knn_loss = self.hinge_loss(batch, knn_edges)
        random_loss = self.hinge_loss(batch, random_edges)
        return signal_loss + knn_loss + random_loss

    def hinge_loss(
        self, batch, edges, y=None,
    ):
        if y is None:
            y = self.get_target(batch, edges)

        d = self.get_distances(batch, edges)

        return torch.nn.functional.hinge_embedding_loss(
            d,
            y,
            margin=self.hparams["margin"] ** 2,
            reduction="mean",
        )

    def get_target(self, batch, edges):
        y = torch.ones(edges.shape[1], device=self.device) * (-1)
        y[(batch.hit_particle_id[edges[0]] == batch.hit_particle_id[edges[1]]) & (batch.hit_particle_id[edges[0]] != 0)] = 1
        return y

    def get_distances(self, batch, edges):
        reference = batch.embedding[edges[1]]
        neighbors = batch.embedding[edges[0]]

        try:  # This can be resource intensive, so we chunk it if it fails
            d = torch.sum((reference - neighbors) ** 2, dim=-1)
        except RuntimeError:
            d = [
                torch.sum((ref - nei) ** 2, dim=-1)
                for ref, nei in zip(reference.chunk(10), neighbors.chunk(10))
            ]
            d = torch.cat(d)

        return d

    def training_step(self, batch, batch_idx):

        batch.embedding = self(batch)

        signal_loss = self.signal_loss(batch)
        knn_loss, tp, n_edges = self.knn_loss(batch, self.hparams["knn_loss"])
        random_loss = self.random_loss(batch)
        loss = signal_loss + knn_loss + random_loss
        eff = tp / batch.track_edges.shape[1]
        pur = tp / n_edges
        f1 = 2 * (eff * pur) / (eff + pur)

        # self.log("train_loss", loss, batch_size=1)
        self.log_dict(
            {
                "train_loss": loss,
                "train_signal_loss": signal_loss,
                "train_knn_loss": knn_loss,
                "train_random_loss": random_loss,
                # "lr": current_lr,
                # "train_eff": eff,
                # "train_pur": pur,
                # "train_f1": f1,
            },
            batch_size=1,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        """
        Step to evaluate the model's performance
        """
        batch.embedding = self(batch)

        signal_loss = self.signal_loss(batch)
        knn_loss, _tp, _n_edges = self.knn_loss(batch, self.hparams["knn_loss"])
        _knn_loss, tp, n_edges = self.knn_loss(batch, self.hparams["knn_val"])
        random_loss = self.random_loss(batch)
        loss = signal_loss + knn_loss + random_loss
        eff = tp / batch.track_edges.shape[1]
        pur = tp / n_edges
        f1 = 2 * (eff * pur) / (eff + pur)

        # tpr, fr, dr = self.eval_tracks(batch)

        # current_lr = self.optimizers().param_groups[0]["lr"]

        # self.log("train_loss", loss, batch_size=1)
        self.log_dict(
            {
                "val_loss": loss,
                "val_signal_loss": signal_loss,
                "val_knn_loss": knn_loss,
                "val_random_loss": random_loss,
                # "lr": current_lr,
                "val_eff": eff,
                "val_pur": pur,
                "val_f1": f1,
                # "tpr": tpr,
                # "fr": fr,
                # "dr": dr
            },
            batch_size=1,
        )

        return loss

    def cluster(self, batch, return_type="cupy"):
        embedding = batch.embedding
        clusterer = cuml.cluster.hdbscan.HDBSCAN(min_cluster_size=3, allow_single_cluster=True, cluster_selection_epsilon=0)
        predict_labels = clusterer.fit_predict(embedding)
        # predict_labels = self.clusterer.fit_predict(embedding)
        if return_type == "torch":
            predict_labels = cp.as_tensor(predict_labels, device=self.device)
        if return_type == "numpy":
            predict_labels = cp.asnumpy(predict_labels)
        return predict_labels

    def eval_tracks(self, batch):
        predict_labels = self.cluster(batch)

        handle = cuml.Handle()
        handle

        particle_ids = batch.particle_id
        nhits = batch.nhits
        n_particles = len(particle_ids[nhits >= 3].unique())

        hit_particle_id = cp.array(batch.hit_particle_id)
        hits = cudf.DataFrame()
        hits["particle_id"] = hit_particle_id
        hits["track_id"] = predict_labels

        # n_particles = len(hits[hits.particle_id != 0].drop_duplicates(subset="particle_id"))

        track_length = hits.track_id.value_counts(sort=False).reset_index().rename(columns={"index": "track_id", "track_id": "track_length"})
        n_tracks = len(track_length[track_length >= 3])
        tracks = hits.groupby(by=["track_id", "particle_id"]).size().reset_index().rename(columns={0: "n_shared"})
        tracks = tracks.merge(track_length, on=["track_id"], how="left")
        tracks = tracks[(tracks.n_shared / tracks.track_length > 0.5) & (tracks.track_length >= 3) & (tracks.particle_id != 0)]
        n_matched_tracks = len(tracks)
        tracks = tracks.drop_duplicates(subset="particle_id")
        tp = len(tracks)
        fake = n_tracks - n_matched_tracks
        duplicate = n_matched_tracks - tp
        return tp / n_particles, fake / n_tracks, duplicate / n_tracks

    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_idx,
        optimizer_closure=None,
        on_tpu=False,
        using_native_amp=False,
        using_lbfgs=False,
    ):
        """
        Use this to manually enforce warm-up. In the future, this may become built-into PyLightning
        """
        logging.info(f"Optimizer step for batch {batch_idx}")
        # warm up lr
        if (self.hparams["warmup"] is not None) and (
            self.trainer.current_epoch < self.hparams["warmup"]
        ):
            lr_scale = min(
                1.0, float(self.trainer.current_epoch + 1) / self.hparams["warmup"]
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()

        logging.info(f"Optimizer step done for batch {batch_idx}")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        This function handles the prediction of each graph. It is called in the `infer.py` script.
        It can be overwritted in your custom stage, but it should implement three simple steps:
        1. Run an embedding model on the input graph
        2. Build graph and save as batch.edge_index
        3. Run the truth calculation and save as batch.y and batch.truth_map
        """
        if len(batch) == 0:
            return

        batch.embedding = self(batch)
        batch.labels = self.cluster(batch, return_type="torch")

        data_name = ["trainset", "valset", "testset"][dataloader_idx]
        dataset = getattr(self, data_name)
        dataset.unscale_features(batch)

        self.save_graph(batch, data_name)

    def save_graph(self, event, data_name):
        event.config.append(self.hparams)
        os.makedirs(os.path.join(self.hparams["stage_dir"], data_name), exist_ok=True)
        torch.save(
            event.cpu(),
            os.path.join(
                self.hparams["stage_dir"], data_name, f"event{event.event_id}.pyg"
            ),
        )

    @classmethod
    def evaluate(cls, config, *args):
        """
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """

        # Load data from testset directory
        graph_constructor = cls(config) #.to(device)
        graph_constructor.use_csv = False
        graph_constructor.setup(stage="test")

        all_plots = config["plots"]

        # TODO: Handle the list of plots properly
        for plot_function, plot_config in all_plots.items():
            if hasattr(eval_utils, plot_function):
                getattr(eval_utils, plot_function)(
                    graph_constructor, plot_config, config
                )
            else:
                print(f"Plot {plot_function} not implemented")
