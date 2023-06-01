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
    direct_name = "directed" if not undirected else "undirected"

    print("Total {} files and {} used".format(num_files, args.max_evts))
    if max_evts > 0 and max_evts < num_files:
        all_files = all_files[:args.max_evts]

    num_evts = len(all_files)
    n_nodes = []
    n_edges = []
    n_tot_truth_edges = 0
    n_tot_edges = 0

    tot_edges = 0
    tot_edges_after_cut = 0
    tot_truth = 0

    for filename in all_files:
        dd = torch.load(filename, map_location='cpu')
        edges, true_label, nodes = dd[edge_name], dd['y'], dd['x']

        if undirected:
            edges = torch.cat([edges, edges.flip(0)], dim=1)
            edges, _ = torch.unique(edges, dim=1, return_inverse=True)

        tot_edges += edges.shape[1]
        tot_truth += true_label.sum()

        if score_cut >= 0 and hasattr(dd, score_name):
            passed_cut = dd[score_name] >= score_cut
            edges = edges[:, passed_cut]
            true_label = true_label[passed_cut]


        num_edges_after = dd[edge_name].shape[1]
        tot_edges_after_cut += num_edges_after

        n_nodes.append(nodes.shape[0])
        n_edges.append(num_edges_after)

        if stage_name != 'build':
            n_tot_truth_edges += dd['y'].sum()

    print(f"On average, {int(tot_edges/num_evts):,d} edges per event, "
          f"and {int(tot_edges_after_cut/num_evts):,} "
          f"pass the score cut of {score_cut}. The efficiency is "
          "{0:.2f} +/- {1:.2f}%".format(*ratio_error(tot_edges_after_cut, tot_edges, True)))

    n_nodes = np.array(n_nodes)
    n_edges = np.array(n_edges)
    n_tot_edges = np.sum(n_edges)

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

    add_text("edge purity: {0:.2f}$\pm${1:.2f} %".format(
        *ratio_error(n_tot_truth_edges, n_tot_edges, True)))
    add_text(f"{stage_name}, {direct_name} edges")
    add_text("{:,} nodes per event".format(int(np.mean(n_nodes))))
    add_text("{:,} edges per event".format(int(np.mean(n_edges))))

    if score_cut > 0:
        add_text("Full edge eff: {0:.2f}$\pm${1:.2f} ".format(*ratio_error(n_tot_truth_edges, tot_truth))
                 + f" with score > {score_cut:.2f}")


    pp.savefig(f"{outname}_{stage_name}_{direct_name}.pdf")
    pp.savefig(f"{outname}_{stage_name}_{direct_name}.png")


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
