#!/usr/bin/env python

import torch
import pandas as pd
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from functools import partial
from pathlib import Path
import os

def load_reconstruction_df(graph):
    """Load the reconstructed tracks from a pyg file to a dataframe."""
    if hasattr(graph, "hit_id"):
        hit_id = graph.hit_id
    else:
        hit_id = torch.arange(graph.num_nodes)

    return pd.DataFrame(
        {"hit_id": hit_id, "track_id": graph.labels}
    )

def dump_trks_one_evt(pyg_file : str, output_dir: str):
    """Open one pyg file with reco tracks and dumpt it in an ascii file"""

    g = torch.load(pyg_file, map_location=torch.device("cpu"))

    # Make a dataframe from pyg graph
    d = load_reconstruction_df(g)

    # Keep only hit_id associtated to a tracks (label >= 0, not -1)
    d = d[ d.track_id>=0 ]

    # Make a dataframe of list of hits (one row = one list of hits, ie one track)
    trks = d.groupby('track_id')['hit_id'].apply(list)

    txt_file = os.path.basename(pyg_file).replace('.pyg','_reco_trks.txt')

    with open(f"{output_dir}/{txt_file}",'w') as f:
        f.write("\n".join(str(t).replace(',','').replace('[','').replace(']','')  for t in trks.values))


def dump_trks_all_evts(input_dir : list, output_dir : str, max_workers : int):

    graph_files = [str(path) for path in Path(input_dir).rglob("*.pyg")]

    if max_workers != 1:
            process_map(
                partial(dump_trks_one_evt, output_dir=output_dir),
                graph_files,
                max_workers=max_workers,
                chunksize=1,
                desc="Dumping tracks in ascii files",
            )
    else:
        for pyg_file in tqdm(graph_files, desc="Dumping tracks in ascii files"):
            dump_trks_one_evt(pyg_file, output_dir=output_dir)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Dump reconstructed tracks in ascii files')

    parser.add_argument('-i','--input_dir', help='graphs input directory', required=True)
    parser.add_argument('-o','--output_dir', help='ascii files output directory', required=True)
    parser.add_argument('-n','--num-workers', help='number of workers', default=1, type=int)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    dump_trks_all_evts( args.input_dir, args.output_dir, args.num_workers )

