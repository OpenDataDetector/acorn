"""Publish serial native-MMG timing plots beside the module-map study."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atlasify import atlasify
import numpy as np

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
MODES = [
    ("selected_disabled", "New cuts disabled", "#777777", "s"),
    ("selected_compute", "Compute only", "#E69F00", "^"),
    ("selected_enforce", "Enforce cuts", "#0072B2", "o"),
]


def save(fig, output, name, stamp):
    for suffix in ("pdf", "png", "svg"):
        path = output / f"{name}_{stamp}.{suffix}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        shutil.copyfile(path, output / f"{name}_latest.{suffix}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("agent_doc/mmg_native_20261001"))
    p.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "slides/colliderml_gnn/mm_study_100ev",
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((a.run / "latency_summary.json").read_text())
    cases = summary["cases"]
    raw = json.loads((a.run / "latency/selected_enforce.json").read_text())
    hits = np.array([r["hits"] for r in raw["events"]]) / 1000
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    axes[1].sharey(axes[0])
    fig.suptitle("H100 NVL, MIG 3g.47gb")
    for ax, metric, title in zip(
        axes,
        ("triplet_kernel_ms", "triplet_stage_ms", "wall_ms"),
        ("Triplet kernel", "Triplet stage", "Graph construction"),
    ):
        for name, label, color, marker in MODES:
            ax.scatter(
                hits,
                cases[name][metric]["per_event_medians"],
                label=label,
                color=color,
                marker=marker,
                s=24,
                rasterized=True,
            )
        ax.set(
            title=title + "\nSelected 99.6% map",
            xlabel=r"Input hits [$10^3$]",
            ylabel="Time [ms]",
            ylim=(0, None),
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right")
        atlasify(
            "Internal",
            subtext="ColliderML, 20 events",
            axes=ax,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
            enlarge=1.5,
        )
    # atlasify enlarges each shared axis; apply the common range once.
    axes[0].set_ylim(
        0,
        1.5
        * max(
            max(cases[n]["triplet_stage_ms"]["per_event_medians"]) for n, *_ in MODES
        ),
    )
    save(fig, a.output, "module_map_native_triplet_latency", stamp)
    names = ["original_baseline", "installed_original", "installed_selected"]
    labels = [
        "Original map\nPrevious backend",
        "Original map\nNative backend",
        "Selected 99.6%\nNative backend",
    ]
    colors = ["#222222", "#777777", "#0072B2"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    values = [cases[n]["wall_ms"]["median"] for n in names]
    ax.bar(labels, values, color=colors)
    ax.set(
        title="Graph construction\nH100 NVL, MIG 3g.47gb",
        ylabel="Median event time [ms]",
        ylim=(0, None),
    )
    atlasify(
        "Internal",
        subtext="ColliderML, 20 events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
        enlarge=1.5,
    )
    save(fig, a.output, "module_map_native_total_latency", stamp)
    shutil.copyfile(
        a.run / "latency_summary.json",
        a.output / "module_map_native_latency_latest.json",
    )
    shutil.copyfile(
        a.run / "validation_audit.json",
        a.output / "module_map_native_validation_latest.json",
    )
    print(a.output)


if __name__ == "__main__":
    main()
