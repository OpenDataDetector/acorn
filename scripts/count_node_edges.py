#!/usr/bin/env python
"""
This script loops over events after preprocessing (saved in torch.Data)
and counts spacepoints (i.e. nodes) and edges in each event and plots
a scatter distribution of nodes and edges.
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import tqdm

sns.set_theme(style="ticks")


def get_graph_size(filename, edge_name: str = "edge_index", score_cut: float = -1):
    dd = torch.load(filename, map_location="cpu")
    edges = dd[edge_name]
    reduced_num_of_edges = num_org_edges = edges.shape[1]
    reduced_num_of_nodes = num_org_nodes = dd["x"].shape[0]

    if "scores" in dd.keys() and score_cut > 0:
        edges = edges[:, dd["scores"] >= score_cut]
        reduced_num_of_edges = edges.shape[1]
        reduced_num_of_nodes = np.unique(edges).shape[0]

    return num_org_nodes, num_org_edges, reduced_num_of_nodes, reduced_num_of_edges


def plot_node_vs_edges(nodes, edges, stage_name, datatype, postfix: str = "all"):
    _, ax = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
    pp = sns.jointplot(x=nodes, y=edges, kind="hex", color="#4CB391")
    pp.set_axis_labels("number of nodes", "number of edges")
    text_x = np.min(nodes) + (np.max(nodes) - np.min(nodes)) * 0.01
    text_y = np.max(edges) * 0.90
    pp.ax_joint.text(text_x, text_y, f"{stage_name} {datatype}", fontsize=12)
    pp.ax_joint.text(
        text_x,
        text_y * 0.94,
        f"Mean nodes: {int(nodes.mean()):,}, Mean edges: {int(edges.mean()):,}",
        fontsize=12,
    )
    out_fig_name = f"{stage_name}-{datatype}-n_vs_e-{postfix}.pdf"
    pp.savefig(out_fig_name)
    print(f"saved {out_fig_name}")
    plt.cla()


def main(
    input_dir,
    edge_name: str = "edge_index",
    max_evts: int = -1,
    num_workers: int = 1,
    score_cut: float = -1,
):
    input_dir = Path(input_dir)
    all_files = list(input_dir.glob("*.pyg"))
    tot_files = len(all_files)
    if max_evts > 0 and max_evts < len(all_files):
        all_files = all_files[:max_evts]

    print(f"Total {tot_files} files and {len(all_files)} used")
    print(f"Using {num_workers} workers to process the files.")
    print(f"Applying score cut {score_cut} to get edges.")

    datatype = input_dir.stem
    stage_name = input_dir.parent.name

    n_nodes = []
    n_edges = []
    n_reduced_nodes = []
    n_reduced_edges = []

    # multiprocessing and tqdm
    with Pool(num_workers) as p:
        get_graph_size_partial = partial(
            get_graph_size, edge_name=edge_name, score_cut=score_cut
        )
        for n_node, n_edge, n_reduced_node, n_reduced_edge in tqdm.tqdm(
            p.imap_unordered(get_graph_size_partial, all_files), total=len(all_files)
        ):
            n_nodes.append(n_node)
            n_edges.append(n_edge)
            n_reduced_nodes.append(n_reduced_node)
            n_reduced_edges.append(n_reduced_edge)

    n_nodes = np.array(n_nodes)
    n_edges = np.array(n_edges)
    plot_node_vs_edges(n_nodes, n_edges, stage_name, datatype, "all")

    # reduced
    if score_cut > 0:
        n_reduced_nodes = np.array(n_reduced_nodes)
        n_reduced_edges = np.array(n_reduced_edges)
        plot_node_vs_edges(
            n_reduced_nodes, n_reduced_edges, stage_name, datatype, "reduced"
        )


if __name__ == "__main__":
    import fire

    fire.Fire(main)
