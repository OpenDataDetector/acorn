#!/usr/bin/env python
"""Scan the knn parameters in graph construction.

This script calculates the efficiency and purity of the knn graph construction
for targeted particles. 
"""

from typing import List

import numpy as np
import torch
import tqdm
from pathlib import Path

from acorn.stages.graph_construction.models.metric_learning import (
    GraphDataset,
    MetricLearning,
)
from acorn.stages.graph_construction.models.utils import build_edges, graph_intersection

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def process_one_event(model, event, knn_num, knn_radius: float = 0.1):
    """Process one event and return the true positive edges, total true edges, and total predicted edges."""

    target_tracks = {
        "pt": [1000, np.inf],
        "nhits": [3.0, np.inf],
        "primary": True,
        "pdgId": ["not_in", [11, -11]],
    }
    model.apply_target_conditions(event, target_tracks)

    input_data = (
        torch.stack([event[feature] for feature in model.hparams.node_features], dim=1)
        .float()
        .to(device)
    )
    with torch.no_grad():
        embedding = model(input_data)

    pred_edges = build_edges(
        query=embedding,
        database=embedding,
        indices=None,
        r_max=knn_radius,
        k_max=knn_num,
        backend="FRNN",
    )

    true_edges = event.track_edges.to(device)
    pred_edges, truth = graph_intersection(
        pred_edges,
        true_edges,
        return_y_pred=True,
        return_truth_to_pred=False,
        unique_pred=False,
    )
    tot_truth = true_edges.shape[1].item()
    tot_pred = pred_edges.shape[1].item()
    true_pos = truth.sum().item()
    return true_pos, tot_truth, tot_pred


def scan_one_knn(model, dataset, n_neighbor, num_evts, num_workers):
    results = []
    for idx in tqdm.tqdm(range(num_evts)):
        results.append(process_one_event(model, dataset[idx], n_neighbor))

    results = np.array(results).sum(axis=0)
    efficiency = results[0] / results[1]
    purity = results[0] / results[2]
    return efficiency, purity


def scan_knn(
    ckpt_path: str, n_neighbors: List[int], num_workers: int = 10, num_evts: int = 10
):
    """Scan the knn parameters in graph construction.

    Args:
        config_name (str): The name of the configuration file.
        n_neighbors (int): The number of neighbors to consider.
        num_workers (int): The number of jobs to run in parallel.
    """
    print(f"Loading the model from {ckpt_path}")
    model = MetricLearning.load_from_checkpoint(ckpt_path)
    model.eval()

    config = model.hparams

    # Load the configuration file.
    dataset = GraphDataset(
        config.stage_dir, "valset", num_events=num_evts, stage="predict", hparams=config
    )

    if num_evts == -1:
        num_evts = len(dataset)
    else:
        num_evts = min(num_evts, len(dataset))

    perf_list = []
    for n_neighbor in n_neighbors:
        print(f"Scanning for {n_neighbor} neighbors")
        efficiency, purity = scan_one_knn(
            model, dataset, n_neighbor, num_evts, num_workers
        )
        print(f"Efficiency: {efficiency:.2f}, Purity: {purity:.2f}")
        perf_list.append((n_neighbor, efficiency, purity))

    perf_list = np.array(perf_list)
    np.save("perf_list.npy", perf_list)


if __name__ == "__main__":
    workdir = Path(
        "/pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v1/artifacts"
    )
    ckpt_path = "best-26046884-f1=0.036644-epoch=22.ckpt"
    num_workers = 10
    num_evts = 10
    scan_knn(
        workdir / ckpt_path, [100, 200, 400, 600, 800, 1000], num_workers, num_evts
    )
