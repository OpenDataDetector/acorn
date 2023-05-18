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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Count number of nodes and edges at different stages, using training folder")
    add_arg = parser.add_argument
    add_arg("input_dir", help='input directory')
    add_arg("outname", help='output name')
    add_arg("--action", help="which stage",
            choices=['build', 'embedding', 'filtering', 'custom', "GNN"], default='custom')
    add_arg("--datatype", default='train',
            choices=['train', 'val', 'test'], help='which dataset')
    add_arg("--edge-name", default='edge_index',
            choices=['e_radius', 'edge_index', 'layerless_true_edges'],
            help='name of edge matrix in input')
    add_arg("--max-evts", help='maximum number of events', default=-1, type=int)
    add_arg("--score-cut", help="score cut", default=-1, type=float)
    args = parser.parse_args()

    datatype = args.datatype
    input_dir = args.input_dir
    edge_name = args.edge_name
    all_files = list(Path(input_dir).rglob("*.pyg"))
    all_files.sort()
    num_files = len(all_files)
    score_cut = args.score_cut
    print("Total {} files and {} used".format(num_files, args.max_evts))
    if args.max_evts > 0 and args.max_evts < num_files:
        all_files = all_files[:args.max_evts]

    n_nodes = []
    n_edges = []
    n_tot_truth_edges = 0
    n_tot_edges = 0
    score_name = "scores"

    tot_edges = 0
    tot_edges_after_cut = 0
    tot_truth = 0

    tot_signal_truth = 0
    tot_signal_truth_after_cut = 0
    for filename in all_files:
        dd = torch.load(filename, map_location='cpu')

        # select true target tracks
        # passing_tracks = (dd["pt"] >= 1000) & (dd["nhits"] >= 3) & (dd["primary"] is True)



        tot_edges += dd[edge_name].shape[1]
        tot_truth += dd['y'].sum()

        # tot_signal_truth += dd['y'][passing_tracks].sum()
        if score_cut >= 0 and hasattr(dd, score_name):
            passed_cut = dd[score_name] >= score_cut
            dd[edge_name] = dd[edge_name][:, passed_cut]
            dd['y'] = dd['y'][passed_cut]


        num_edges_after = dd[edge_name].shape[1]
        tot_edges_after_cut += num_edges_after

        # tot_signal_truth_after_cut += dd[passing_tracks]['y'].sum()

        n_nodes.append(dd['x'].shape[0])
        n_edges.append(num_edges_after)
        # print(filename, num_edges_after)

        if args.action != 'build':
            n_tot_truth_edges += dd['y'].sum()

    print(f"Total {int(tot_edges/num_files):,d} edges has {int(tot_edges_after_cut/num_files):,} left only",
          "{0:.2f} +/- {1:.2f}%".format(*ratio_error(tot_edges_after_cut, tot_edges, True)))

    # crash_idx = 113
    # print(f"Number of edges: {n_edges[crash_idx]:,} for event {crash_idx+1}", all_files[crash_idx])
    n_nodes = np.array(n_nodes)
    n_edges = np.array(n_edges)
    n_tot_edges = np.sum(n_edges)

    _, ax = plt.subplots(1, 1, figsize=(6, 4), constrained_layout=True)
    joint_kws = dict(gridsize=50)
    pp = sns.jointplot(x=n_nodes, y=n_edges, kind='hex', color='#4CB391', joint_kws=joint_kws)
    pp.set_axis_labels('number of nodes', 'number of edges')
    if args.action != "build":
        pp.ax_joint.text(np.min(n_nodes) * 1.05, np.max(n_edges) * 0.95,
                         "edge purity: {0:.2f}$\pm${1:.2f} %".format(*ratio_error(n_tot_truth_edges, n_tot_edges, True)), fontsize=14)
        pp.ax_joint.text(np.min(n_nodes) * 1.05, np.max(n_edges) * 0.90,
                         "{} {}".format(args.action, datatype), fontsize=14)
        if score_cut > 0:
            pp.ax_joint.text(np.min(n_nodes) * 1.05, np.max(n_edges) * 0.85,
                             "Full edge eff: {0:.2f}$\pm${1:.2f} ".format(*ratio_error(n_tot_truth_edges, tot_truth))
                             + f" with score > {score_cut:.2f}", fontsize=14)

            # pp.ax_joint.text(
            #     np.min(n_nodes) * 1.05, np.max(n_edges) * 0.80,
            #     "Signal edge eff: {0:.2f}$\pm${1:.2f} ".format(*ratio_error(tot_signal_truth_after_cut, tot_signal_truth))
            #     + f" with score > {score_cut:.2f}", fontsize=14)

    pp.savefig("{}_{}_{}.pdf".format(args.outname, args.action, datatype))
