#!/usr/bin/env python
from typing import Optional

import torch
from utils import plot_metrics

def edge_perf(filename: str, score_name: str,
              truth_name: str = "y",
              outname: Optional[str] = None
              ):
    dd = torch.load(filename, map_location='cpu')
    score, truth = dd[score_name], dd[truth_name]
    plot_metrics(score, truth, outname=outname)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("Evaluate Edge Performance")
    add_arg = parser.add_argument
    add_arg("filename", help="File name to evaluate")
    add_arg("-s", "--score-name", help="score name to evaluate", default="scores")
    add_arg("-o", "--outname", help="Output file name", default=None)

    args = parser.parse_args()
    edge_perf(**vars(args))
