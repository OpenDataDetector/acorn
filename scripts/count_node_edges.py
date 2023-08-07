#!/usr/bin/env python
"""
This script loops over events after preprocessing (saved in torch.Data)
and counts spacepoints (i.e. nodes) and edges in each event and plots
a scatter distribution of nodes and edges.
"""

import os
import torch
import math
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="ticks")
import numpy as np

def load_datafiles_in_dir(input_dir: str,
                          data_name: str = "", data_num: int = 0):

    if data_name != "":
        input_dir = os.path.join(input_dir, data_name)

    all_files = [str(path) for path in Path(input_dir).rglob("*.pyg")]
    data_files = all_files if data_num == 0 else all_files[: data_num]

    assert len(data_files) > 0, f"No data files found in {input_dir}"
    if data_num is not None:
        assert len(data_files) == data_num, f"Number of data files found ({len(data_files)}) is less than the number requested ({data_num})"

    return data_files

def ratio_error(a, b, in_percentage=False):
    ratio = a / b
    if in_percentage:
        ratio *= 100
    error = ratio * math.sqrt((a + b) / (a * b))
    return ratio, error

def plot_graph_size(n_nodes: np.ndarray, n_edges: np.ndarray,
                    efficiency: float, purity: float,   # both in percentage
                    stage_name: str, outname: str,
                    is_directed: bool, score_cut: float = -1):
    direct_name = "directed" if is_directed else "undirected"
    mean_nodes = int(np.mean(n_nodes))
    mean_edges = int(np.mean(n_edges))

    _, ax = plt.subplots(1, 1, figsize=(6, 4), constrained_layout=True)
    joint_kws = dict(gridsize=50)
    pp = sns.jointplot(x=n_nodes, y=n_edges, kind='hex', color='#4CB391', joint_kws=joint_kws)
    pp.set_axis_labels('number of nodes', 'number of edges')

    text_loc_x = np.min(n_nodes) * 1.05
    text_loc_y = np.max(n_edges) * 0.95
    text_delta_y = np.max(n_edges) * 0.05
    text_line_counter = 0

    def add_text(text):
        nonlocal text_line_counter
        pp.ax_joint.text(text_loc_x, text_loc_y - text_delta_y * text_line_counter,
                         text, fontsize=14)
        text_line_counter += 1

    add_text(f"{stage_name}, {direct_name} edges")
    add_text("{:,} nodes per event".format(mean_nodes))
    add_text("{:,} edges per event".format(mean_edges))
    add_text("Edge eff: {0:.2f}%".format(efficiency))
    add_text("Edge purity: {0:.2f}%".format(purity))
    if score_cut > 0:
        add_text(f"Score cut: {score_cut:.2f}")
        outname = f"{outname}_{score_cut:.2f}"

    pp.savefig(f"{outname}_{stage_name}_{direct_name}.pdf")
    pp.savefig(f"{outname}_{stage_name}_{direct_name}.png")


def get_graph_size(input_dir: str, outname: str,
                   max_evts: int = -1,
                   score_cut: float = -1,
                   edge_name: str = "edge_index",
                   score_name: str = "scores",
                   stage_name: str = "Filtering",
                   undirected: bool = False,
                   **kwargs):
    all_files = list(Path(input_dir).rglob("*.pyg"))
    all_files.sort()
    num_files = len(all_files)

    print("Total {} files and {} used".format(num_files, args.max_evts))
    if max_evts > 0 and max_evts < num_files:
        all_files = all_files[:args.max_evts]

    n_nodes = []
    n_edges, n_edges_after = [], []
    n_true_edges, n_true_edges_after = [], []
    n_positive_edges, n_positive_edges_after = [], []

    for idx, filename in enumerate(all_files):
        dd = torch.load(filename, map_location='cpu')
        edges, true_label, nodes = dd[edge_name], dd['y'], dd['x']

        if undirected:
            edges = torch.cat([edges, edges.flip(0)], dim=1)
            edges, _ = torch.unique(edges, dim=1, return_inverse=True)
            true_label = torch.cat([true_label, true_label], dim=0)

        n_nodes.append(nodes.shape[0])
        n_edges.append(edges.shape[1])

        n_true_edges.append(true_label.sum())
        positive_edges = edges[:, true_label]
        n_positive_edges.append(positive_edges.shape[1])
        if not hasattr(dd, score_name):
            if idx == 0:
                print(f"Warning: {score_name} not found in {filename}")

        if score_cut >= 0 and hasattr(dd, score_name):
            passed_cut = dd[score_name] >= score_cut
            n_edges_after.append(edges[:, passed_cut].shape[1])
            n_true_edges_after.append(true_label[passed_cut].sum())
            n_positive_edges_after.append(edges[:, passed_cut & true_label].shape[1])

    n_nodes = np.array(n_nodes, dtype=np.int32)
    n_edges = np.array(n_edges, dtype=np.int32)
    n_true_edges = np.array(n_true_edges, dtype=np.int32)
    n_positive_edges = np.array(n_positive_edges, dtype=np.int32)

    if score_cut < 0:
        n_edges_after = n_edges
        n_true_edges_after = n_true_edges
        n_positive_edges_after = n_positive_edges
    else:
        n_edges_after = np.array(n_edges_after, dtype=np.int32)
        n_true_edges_after = np.array(n_true_edges_after, dtype=np.int32)
        n_positive_edges_after = np.array(n_positive_edges_after, dtype=np.int32)

    mean_edges = int(np.mean(n_edges))
    mean_edges_after = int(np.mean(n_edges_after))
    tot_edges = np.sum(n_edges)
    tot_edges_after_cut = np.sum(n_edges_after)
    tot_positive_edges = np.sum(n_positive_edges)
    tot_positive_edges_after = np.sum(n_positive_edges_after)
    tot_true_edges = np.sum(n_true_edges)

    print(f"On average, {mean_edges:,d} edges per event, "
          f"and {mean_edges_after:,d} "
          f"pass the score cut of {score_cut}. The efficiency is "
          "{0:.2f} +/- {1:.2f}%".format(*ratio_error(tot_edges_after_cut, tot_edges, True)))

    efficiency = tot_positive_edges / tot_true_edges * 100
    purity = tot_positive_edges / tot_edges * 100
    plot_graph_size(n_nodes, n_edges, efficiency, purity, stage_name, outname, not undirected)
    if score_cut >= 0:
        efficiency = tot_positive_edges_after / tot_true_edges * 100
        purity = tot_positive_edges_after / tot_edges_after_cut * 100
        plot_graph_size(n_nodes, n_edges_after, efficiency, purity, stage_name, outname, not undirected, score_cut)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Count number of nodes and edges at different stages, using training folder")
    add_arg = parser.add_argument
    add_arg("input_dir", help='input directory')
    add_arg("outname", help='output name')
    add_arg("--stage-name", help="which stage",
            choices=['build', 'embedding', 'filtering', 'custom', "GNN"], default='custom')
    add_arg("--max-evts", help='maximum number of events', default=-1, type=int)
    add_arg("--score-cut", help="score cut", default=-1, type=float)
    add_arg("--undirected", help="undirected graph", action='store_true')
    args = parser.parse_args()

    get_graph_size(**args.__dict__)
