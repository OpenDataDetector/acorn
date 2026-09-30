"""Plot complete-map comparisons with absolute truth-edge efficiency."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from atlasify import atlasify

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
    "old_rms4": "Current 4 RMS",
    "minmax": "New min/max",
    "rms2": "New 2 RMS",
    "rms3": "New 3 RMS",
    "rms4": "New 4 RMS",
}
COLORS = {"old_rms4": "0.2", "minmax": "C0", "rms2": "C1", "rms3": "C2", "rms4": "C3"}
GROUPS = {
    "old_new": ["old_rms4", "rms4"],
    "new_variants": ["minmax", "rms2", "rms3", "rms4"],
}


def stamp(ax, summary):
    atlasify(
        "Internal",
        subtext=f"ColliderML, {summary['events']:,} validation events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )


def efficiency(ax, summary, models, variable):
    for model in models:
        profile = summary["models"][model]["profiles"][variable]
        edges = np.array(profile["edges"])
        centre = (edges[1:] + edges[:-1]) / 2
        values = 100 * np.array(
            [
                r["value"] if r["value"] is not None else np.nan
                for r in profile["efficiency"]
            ]
        )
        intervals = 100 * np.array(
            [r["interval95"] for r in profile["efficiency"]], dtype=float
        )
        ax.errorbar(
            centre,
            values,
            xerr=np.diff(edges) / 2,
            yerr=np.maximum(
                0, np.stack((values - intervals[:, 0], intervals[:, 1] - values))
            ),
            fmt="none",
            color=COLORS[model],
            label=LABELS[model],
        )
    ax.set_xlabel(r"Particle $\eta$" if variable == "eta" else r"Particle $p_T$ [GeV]")
    ax.set_ylabel("Truth-edge efficiency [%]")
    ax.set_xlim(edges[0], edges[-1])
    if variable == "pt":
        ax.set_xscale("log")
    ax.legend(loc="lower right")
    stamp(ax, summary)


def graph_distribution(ax, summary, models):
    edges = np.array(summary["graph_histogram_edges"]) / 1e6
    for model in models:
        ax.stairs(
            summary["models"][model]["graph_histogram"],
            edges,
            color=COLORS[model],
            label=LABELS[model],
            linewidth=1.5,
        )
    ax.set_xlabel(r"Graph edges [$10^6$]")
    ax.set_ylabel("Events")
    ax.legend(loc="upper right")
    stamp(ax, summary)


def tradeoff(ax, summary):
    for model, result in summary["models"].items():
        x = result["edge_efficiency"]["value"] * 100
        y = result["mean_edges"]["value"] / 1e6
        xi = np.array(result["edge_efficiency"]["interval95"]) * 100
        yi = np.array(result["mean_edges"]["interval95"]) / 1e6
        ax.errorbar(
            x,
            y,
            xerr=np.maximum(0, [[x - xi[0]], [xi[1] - x]]),
            yerr=np.maximum(0, [[y - yi[0]], [yi[1] - y]]),
            fmt="o",
            color=COLORS[model],
            label=LABELS[model],
            capsize=3,
        )
    ax.set_xlabel("Truth-edge efficiency [%]")
    ax.set_ylabel(r"Mean graph edges [$10^6$]")
    ax.legend(loc="lower right")
    stamp(ax, summary)


def standalone(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    for group, models in GROUPS.items():
        for variable in ("eta", "pt", "size"):
            fig, ax = plt.subplots(figsize=(8.5, 5.8))
            if variable == "size":
                graph_distribution(ax, summary, models)
            else:
                efficiency(ax, summary, models, variable)
            ax.set_title("80,000 training events; joint existing and new cuts")
            fig.tight_layout()
            for extension in ("png", "svg"):
                fig.savefig(output / f"{group}_{variable}.{extension}", dpi=160)
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    tradeoff(ax, summary)
    ax.set_title("80,000 training events; joint existing and new cuts")
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(output / f"tradeoff.{extension}", dpi=160)
    plt.close(fig)
