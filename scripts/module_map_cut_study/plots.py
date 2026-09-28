"""Standalone report figures; no slide deck is generated."""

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


def tradeoffs(result, output):
    data = result["metrics"]
    definitions = [
        (
            "classifiers",
            [
                ("geometry", "Geometry only"),
                ("linear", "Linear: existing cuts"),
                ("existing", "Neural network: existing cuts"),
                ("augmented", "Neural network: existing + physics"),
            ],
        ),
        (
            "cuts",
            [
                ("doublet_dr_window", r"$\Delta r$ window"),
                ("doublet_joint", "Joint doublet cuts"),
                ("triplet_d0_window", r"Triplet $d_0$ window"),
                ("triplet_joint", "Joint triplet cuts"),
                ("new_joint", "All new cuts"),
            ],
        ),
    ]
    for filename, methods in definitions:
        fig, ax = plt.subplots(figsize=(8, 6))
        seed_markers = {}
        for colour, (prefix, label) in enumerate(methods):
            names = [
                name
                for name in data
                if name == prefix or name.rsplit("_", 1)[0] == prefix
            ]
            for index, name in enumerate(names):
                marker = ["o", "s", "^"][index % 3]
                if filename == "classifiers":
                    seed_markers[name.rsplit("_", 1)[1]] = marker
                points = data[name]
                retention_key = (
                    "scoped_target_retention"
                    if result["config"]["scope"] == "pixel"
                    else "target_retention"
                )
                x = np.array([100 * (1 - p[retention_key]["value"]) for p in points])
                y = np.array([100 * p["graph_reduction"]["value"] for p in points])
                x_bounds = np.array(
                    [
                        [100 * (1 - v) for v in p[retention_key]["interval95"][::-1]]
                        for p in points
                    ]
                ).T
                y_bounds = np.array(
                    [
                        [100 * v for v in p["graph_reduction"]["interval95"]]
                        for p in points
                    ]
                ).T
                ax.errorbar(
                    x,
                    y,
                    xerr=np.maximum(0, np.stack((x - x_bounds[0], x_bounds[1] - x))),
                    yerr=np.maximum(0, np.stack((y - y_bounds[0], y_bounds[1] - y))),
                    fmt=marker,
                    color=f"C{colour}",
                    label=label if index == 0 else None,
                    markersize=4,
                    alpha=0.75,
                )
        ax.set(
            xlabel="Target-edge loss relative to baseline [%]",
            ylabel="Full graph edge reduction [%]",
            title=f"Extra cuts: {result['config']['scope']} scope",
        )
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        handles, labels = ax.get_legend_handles_labels()
        for seed, marker in sorted(seed_markers.items()):
            handles.append(
                Line2D([], [], marker=marker, color="grey", linestyle="none")
            )
            labels.append(f"Seed {seed}")
        ax.legend(handles, labels, loc="lower right")
        atlasify(
            "Internal",
            subtext=f"ColliderML, {result['events']} test events",
            axes=ax,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
        )
        ax.set_ylim(top=min(100, ax.get_ylim()[1]))
        fig.tight_layout()
        fig.savefig(Path(output) / f"{filename}.png", dpi=160)
        fig.savefig(Path(output) / f"{filename}.svg")
        plt.close(fig)
