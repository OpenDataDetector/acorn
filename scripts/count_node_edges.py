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
    if "scores" in dd.keys() and score_cut > 0:
        edges = dd["edge_index"][:, dd["scores"] > score_cut].shape[1]
    else:
        edges = dd[edge_name].shape[1]
    return dd["x"].shape[0], edges


def main(
    input_dir,
    outname: str = "eVn",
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

    # multiprocessing and tqdm
    with Pool(num_workers) as p:
        get_graph_size_partial = partial(
            get_graph_size, edge_name=edge_name, score_cut=score_cut
        )
        for n_node, n_edge in tqdm.tqdm(
            p.imap_unordered(get_graph_size_partial, all_files), total=len(all_files)
        ):
            n_nodes.append(n_node)
            n_edges.append(n_edge)

    n_nodes = np.array(n_nodes)
    n_edges = np.array(n_edges)

    _, ax = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
    pp = sns.jointplot(x=n_nodes, y=n_edges, kind="hex", color="#4CB391")
    pp.set_axis_labels("number of nodes", "number of edges")
    pp.savefig("{}_{}_{}.pdf".format(outname, stage_name, datatype))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
