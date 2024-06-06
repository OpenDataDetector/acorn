#!/usr/bin/env python
"""
This script loops over events after preprocessing (saved in torch.Data)
and counts spacepoints (i.e. nodes) and edges in each event and plots
a scatter distribution of nodes and edges.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

sns.set_theme(style="ticks")


def main(
    input_dir, outname: str = "eVn", edge_name: str = "edge_index", max_evts: int = -1
):
    input_dir = Path(input_dir)
    all_files = input_dir.glob("*.pyg")

    if max_evts > 0 and max_evts < len(all_files):
        all_files = all_files[:max_evts]

    print("Total {} files and {} used".format(len(all_files), max_evts))

    datatype = input_dir.stem
    stage_name = input_dir.parent.name

    n_nodes = []
    n_edges = []

    for filename in all_files:
        dd = torch.load(filename, map_location="cpu")
        n_nodes.append(dd["x"].shape[0])
        n_edges.append(dd[edge_name].shape[1])

    n_nodes = np.array(n_nodes)
    n_edges = np.array(n_edges)

    _, ax = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
    pp = sns.jointplot(x=n_nodes, y=n_edges, kind="hex", color="#4CB391")
    pp.set_axis_labels("number of nodes", "number of edges")
    pp.savefig("{}_{}_{}.pdf".format(outname, stage_name, datatype))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
