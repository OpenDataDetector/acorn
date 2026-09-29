"""Standalone fixed-native-cut trade-off and kinematic figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from atlasify import atlasify
from matplotlib.lines import Line2D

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

LABELS = {
    "d0": r"Circle $d_0$",
    "curvature": "Circle curvature",
    "delta_curvature": "Doublet curvature difference",
    "z_residual": "Longitudinal residual",
    "joint": "All four cuts",
}
MARKERS = {"minmax": "o", "rms4": "s", "rms3": "^", "rms2": "D"}
VARIANT_LABELS = {
    "minmax": "Observed min/max",
    "rms4": r"Mean $\pm4\sigma$",
    "rms3": r"Mean $\pm3\sigma$",
    "rms2": r"Mean $\pm2\sigma$",
}


def save(fig, output, name):
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=160)
    plt.close(fig)


def plot(summary, output):
    output.mkdir(exist_ok=True, parents=True)
    metrics = summary["metrics"]
    dataset = f"ColliderML, {summary['events']:,} test events"
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, method in enumerate(LABELS):
        for variant, marker in MARKERS.items():
            result = metrics[f"{variant}/{method}"]
            x = 100 * (1 - result["target_retention"]["value"])
            y = 100 * result["graph_reduction"]["value"]
            xbounds = 100 * (
                1 - np.array(result["target_retention"]["interval95"])[::-1]
            )
            ybounds = 100 * np.array(result["graph_reduction"]["interval95"])
            ax.errorbar(
                x,
                y,
                xerr=np.maximum(0, [[x - xbounds[0]], [xbounds[1] - x]]),
                yerr=np.maximum(0, [[y - ybounds[0]], [ybounds[1] - y]]),
                fmt=marker,
                color=f"C{i}",
                capsize=2,
                markersize=6,
            )
    ax.axvline(0.1, color="0.6", linestyle="--", linewidth=1)
    ax.set_xlabel("Target-edge loss relative to baseline [%]")
    ax.set_ylabel("Graph-edge reduction [%]")
    ax.set_title("Native cuts capped at min/max (2,000 training events)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    handles = [
        Line2D([], [], color=f"C{i}", marker="o", linestyle="none", label=label)
        for i, label in enumerate(LABELS.values())
    ]
    legend = ax.legend(handles=handles, loc="lower right")
    ax.add_artist(legend)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color="0.25",
                marker=marker,
                linestyle="none",
                label=VARIANT_LABELS[variant],
            )
            for variant, marker in MARKERS.items()
        ]
        + [Line2D([], [], color="0.6", linestyle="--", label="99.9% retention")],
        loc="upper right",
        title=r"$\sigma$: standard deviation",
    )
    atlasify(
        "Internal",
        subtext=dataset,
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    save(fig, output, "tradeoff")

    axes = {
        "pt": (np.array([1, 2, 5, 10, 100]), r"Particle $p_T$ [GeV]"),
        "eta": (np.array([-3, -2, -1, 0, 1, 2, 3]), r"Particle $\eta$"),
        "d0": (np.array([-2, -1, -0.5, 0, 0.5, 1, 2]), r"Particle $d_0$ [mm]"),
        "z0": (np.array([-150, -100, -50, 0, 50, 100, 150]), r"Particle $z_0$ [mm]"),
    }
    for variable, (edges, label) in axes.items():
        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        centres = (edges[:-1] + edges[1:]) / 2
        for i, variant in enumerate(MARKERS):
            entries = metrics[f"{variant}/joint"]["bins"][variable][: len(centres)]
            values = 100 * np.array([entry["retention"]["value"] for entry in entries])
            intervals = 100 * np.array(
                [entry["retention"]["interval95"] for entry in entries]
            )
            ax.errorbar(
                centres,
                values,
                xerr=np.diff(edges) / 2,
                yerr=np.maximum(
                    0, np.stack((values - intervals[:, 0], intervals[:, 1] - values))
                ),
                fmt="none",
                color=f"C{i}",
                label=VARIANT_LABELS[variant],
            )
        ax.set_xlabel(label)
        ax.set_ylabel("Target-edge retention [%]")
        ax.set_title("Joint cuts capped at min/max (2,000 training events)")
        ax.set_xlim(edges[0], edges[-1])
        if variable == "pt":
            ax.set_xscale("log")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            title=r"$\sigma$: standard deviation",
        )
        atlasify(
            "Internal",
            subtext=dataset,
            axes=ax,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
        )
        save(fig, output, f"joint_{variable}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
