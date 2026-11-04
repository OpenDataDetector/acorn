"""Render Acorn's saved efficiency arrays as standalone publication plots."""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from atlasify import atlasify
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--events", required=True, type=int)
    parser.add_argument("--eta-trim-bins", type=int, default=0)
    parser.add_argument("--brand", default="ATLAS")
    parser.add_argument("--label", default="Internal")
    parser.add_argument("--dataset", default=r"ColliderML $t\bar{t}$, pileup 200")
    parser.add_argument(
        "--title", default="New module map: prompt-track edge efficiency"
    )
    args = parser.parse_args()
    if args.eta_trim_bins < 0:
        parser.error("--eta-trim-bins must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    pdf_path = args.output_dir / f"{args.prefix}_performance_{stamp}.pdf"
    with PdfPages(pdf_path) as pdf:
        for variable, xlabel in [
            ("pt", r"$p_T$ [GeV]"),
            ("eta", r"Source-hit $\eta$"),
        ]:
            stem = f"{args.prefix}_graph_construction_edgewise_efficiency_{variable}"
            with np.load(args.input_dir / f"{stem}.npz") as data:
                hist, bins, err = data["hist"], data["bins"], data["err"]
            centers = (bins[:-1] + bins[1:]) / 2
            half_widths = np.diff(bins) / 2
            populated = np.isfinite(hist) & np.isfinite(err).all(axis=0)
            populated &= ~((hist == 0) & (err[1] == 1))
            xlim = (bins[0], bins[-1])
            if variable == "eta" and args.eta_trim_bins:
                indices = np.flatnonzero(populated)
                trim = args.eta_trim_bins
                if len(indices) <= 2 * trim:
                    raise ValueError("Trimming would remove every populated eta bin")
                populated[indices[:trim]] = False
                populated[indices[-trim:]] = False
                kept = np.flatnonzero(populated)
                xlim = (bins[kept[0]], bins[kept[-1] + 1])
            lower_limit = min(
                0.95, np.floor(100 * (hist[populated] - err[0, populated]).min()) / 100
            )
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            ax.errorbar(
                centers[populated],
                hist[populated],
                xerr=half_widths[populated],
                yerr=err[:, populated],
                fmt="none",
                color="black",
            )
            ax.set(
                title=args.title,
                xlabel=xlabel,
                ylabel="Edge efficiency",
                xlim=xlim,
                ylim=(lower_limit, 1 + max(0.015, 0.25 * (1 - lower_limit))),
            )
            if variable == "pt":
                ax.set_xscale("log")
            atlasify(
                args.label,
                brand=args.brand,
                subtext=f"{args.dataset}, {args.events:,} test events",
                axes=ax,
                font_size=13,
                label_font_size=11,
                sub_font_size=9,
                enlarge=1,
            )
            fig.canvas.draw()
            fig.set_layout_engine("none")
            fig.savefig(args.output_dir / f"{stem}.png", dpi=180)
            if variable == "eta" and args.eta_trim_bins:
                fig.savefig(args.output_dir / f"{args.prefix}_eta_trimmed_{stamp}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
    print(pdf_path)


if __name__ == "__main__":
    main()
