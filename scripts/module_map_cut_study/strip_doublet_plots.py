"""Aggregate and plot the pre-triplet strip-cluster diagnostic."""

import argparse
import csv
import json
from pathlib import Path

from atlasify import atlasify
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .strip_doublets import NAMES, RANGES, REGIONS
from .strip_doublet_study import DEFAULT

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
LABELS = [
    r"$z_0$ [mm]",
    r"$\Delta\phi$ [rad]",
    r"$\Delta\phi/\Delta r$ [rad/mm]",
    r"$\Delta\eta$ [1]",
    r"$\Delta r$ [mm]",
    r"$\Delta z$ [mm]",
    r"$\Delta z/\Delta r$ [1]",
    r"$\bar{r}\Delta\phi/\Delta r$ [1]",
]
CUTS = [r"$z_0$", r"$\Delta\phi$", r"$\Delta\phi/\Delta r$", r"$\Delta\eta$"]
COLORS = ["#0072B2", "#D55E00"]


def aggregate(output=DEFAULT, limit=100):
    config = json.loads((output / "config.json").read_text())
    ids = config["ids"][:limit]
    summed = None
    counts = []
    for eid in ids:
        with np.load(output / "events" / f"{eid}.npz") as data:
            if summed is None:
                summed = {k: data[k].copy() for k in data.files}
            else:
                for k in summed:
                    summed[k] += data[k]
            counts.append(data["counts"])
    summed["event_counts"] = np.stack(counts)
    return config, summed


def stamp(ax, count, outside=False):
    atlasify(
        "Internal",
        subtext=f"ColliderML, {count} validation events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
        outside=outside,
        enlarge=1.3,
    )


def rejection(counts, conditional=True):
    result = np.full(counts.shape[:-1] + (4,), np.nan)
    for v in range(4):
        if conditional:
            denominator = counts[..., 15] + counts[..., 15 ^ (1 << v)]
            numerator = counts[..., 15 ^ (1 << v)]
        else:
            denominator = counts.sum(axis=-1)
            numerator = counts[..., [j for j in range(16) if not j & (1 << v)]].sum(
                axis=-1
            )
        np.divide(
            numerator * 100, denominator, out=result[..., v], where=denominator > 0
        )
    return result


def profiles(ax, config, data, region, variable, count, models=(0, 1), yscale="log"):
    edges = np.linspace(*RANGES[variable], config["bins"] + 1)
    for m in models:
        name = ["Original", "Cleaned"][m]
        for target, style in [(False, "-"), (True, "--")]:
            hist = data["hist"][m, 0, region, :, variable]
            h = hist[2] if target else hist.sum(axis=0)
            label = f"{name}: " + ("target truth" if target else "all doublets")
            flow = h[[0, -2, -1]].sum() / max(h.sum(), 1) * 100
            if flow >= 0.1:
                label += f" ({flow:.1f}% outside)"
            ax.stairs(
                h[1:-2] / max(h.sum(), 1) / np.diff(edges),
                edges,
                color=COLORS[m] if len(models) > 1 else COLORS[int(target)],
                linestyle=style,
                label=label,
            )
    ax.set(xlabel=LABELS[variable], ylabel="Probability density", title=REGIONS[region])
    ax.set_yscale(yscale)
    ax.legend(loc="upper right", fontsize=8)
    stamp(ax, count)
    low, high = ax.get_ylim()
    ax.set_ylim(low if yscale == "log" else 0, high * (20 if yscale == "log" else 1.2))


def joint(ax, config, data, model, region, count):
    h = data["joint"][model, region].sum(axis=0)
    total = h.sum()
    h = h[1:-2, 1:-2] / max(total, 1)
    outside = 100 * (1 - h.sum())
    mesh = ax.pcolormesh(
        np.linspace(*RANGES[3], config["bins"] + 1),
        np.linspace(*RANGES[1], config["bins"] + 1),
        np.ma.masked_less_equal(h.T, 0),
        cmap="viridis",
        norm=LogNorm(vmin=1e-6, vmax=0.1),
        rasterized=True,
    )
    ax.figure.colorbar(mesh, ax=ax, label="Fraction of accepted doublets / bin")
    title = REGIONS[region]
    if outside >= 0.1:
        title += f" ({outside:.1f}% outside view)"
    ax.set(xlabel=LABELS[3], ylabel=LABELS[1], title=title)
    stamp(ax, count, outside=True)
    ax.set_ylim(*RANGES[1])
    ax.set_title(title, y=1.23, fontsize=10)


def rejection_panel(ax, data, model, count, conditional=True, target=False):
    c = data["counts"][model, :9]
    c = c[:, 2] if target else c[:, 0]
    values = rejection(c, conditional)
    mesh = ax.imshow(
        values, aspect="auto", vmin=0, vmax=0.12 if target else 100, cmap="viridis"
    )
    ax.figure.colorbar(mesh, ax=ax, label="Rejected doublets [%]")
    ax.set_xticks(range(4), CUTS)
    ax.set_yticks(range(9), REGIONS[:9])
    ax.set_title(["Original 4 RMS", "Cleaned selected map"][model])
    for row in range(9):
        for col in range(4):
            value = values[row, col]
            ax.text(
                col,
                row,
                f"{value:.3f}" if target else f"{value:.2f}",
                ha="center",
                va="center",
                color="black" if value > (0.06 if target else 50) else "white",
                fontsize=9,
            )
    stamp(ax, count, outside=True)
    ax.set_ylim(8.5, -0.5)
    ax.set_title(["Original 4 RMS", "Cleaned selected map"][model], y=1.13)


def matched_truth(ax, config, data, region, variable, count, yscale="log"):
    edges = np.linspace(*RANGES[variable], config["bins"] + 1)
    for k, label in enumerate(["Reconstructed strip centre", "True simulated hit"]):
        h = data["truth_hist"][0, 0, k, region, variable]
        flow = h[[0, -2, -1]].sum() / max(h.sum(), 1) * 100
        if flow >= 0.1:
            label += f" ({flow:.1f}% outside)"
        ax.stairs(
            h[1:-2] / max(h.sum(), 1) / np.diff(edges),
            edges,
            label=label,
            color=COLORS[k],
        )
    ax.set(xlabel=LABELS[variable], ylabel="Probability density", title=REGIONS[region])
    ax.set_yscale(yscale)
    ax.legend(loc="upper right", fontsize=8)
    stamp(ax, count)
    if yscale == "linear":
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)


def residuals(ax, data, variable, count, yscale="log"):
    regions = [1, 4, 7, 8]
    moment = data["truth_moments"][0, 0, regions, variable]
    rms = np.sqrt(moment[:, 5] / moment[:, 0])
    ax.bar(range(4), rms, color=COLORS[0])
    ax.set_xticks(range(4), [REGIONS[g] for g in regions], rotation=15)
    ax.set(
        xlabel="",
        ylabel="RMS(reconstructed - true) " + LABELS[variable].split(" ")[-1],
        title=LABELS[variable].split(" [")[0],
    )
    ax.set_yscale(yscale)
    stamp(ax, count)
    if yscale == "linear":
        ax.set_ylim(bottom=0)


def write_report(output, config, data, limit):
    report = output / ("report" if limit == 100 else f"preview_{limit}")
    report.mkdir(exist_ok=True)
    np.savez_compressed(report / "histograms.npz", **data)
    rows = []
    for m in range(2):
        for g in range(10):
            for label, name in enumerate(["Non-truth", "Other truth", "Target truth"]):
                counts = data["counts"][m, g, label]
                for v in range(4):
                    rows.append(
                        [
                            config["map_names"][m],
                            REGIONS[g],
                            name,
                            NAMES[v],
                            int(counts.sum()),
                            int(counts[15]),
                            float(rejection(counts)[v]),
                            float(rejection(counts, False)[v]),
                        ]
                    )
    with (report / "cut_rejection.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "map",
                "region",
                "population",
                "cut",
                "candidates",
                "survivors",
                "conditional_rejection_percent",
                "standalone_rejection_percent",
            ]
        )
        writer.writerows(rows)
    with (report / "layer_pair_rejection.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "map",
                "source_volume",
                "source_layer",
                "dest_volume",
                "dest_layer",
                "population",
                "cut",
                "candidates",
                "survivors",
                "conditional_rejection_percent",
            ]
        )
        for m in range(2):
            for g, key in enumerate(config["layer_keys"]):
                for label in range(3):
                    counts = data["layers"][m, g, label]
                    for v in range(4):
                        writer.writerow(
                            [
                                config["map_names"][m],
                                *key,
                                label,
                                NAMES[v],
                                counts.sum(),
                                counts[15],
                                rejection(counts)[v],
                            ]
                        )
    summary = dict(
        events=limit,
        maps=config["map_names"],
        mean_candidates=data["counts"].sum(axis=(1, 2, 3)).tolist(),
        mean_survivors=(data["counts"][..., 15].sum(axis=(1, 2)) / limit).tolist(),
        nontruth_conditional_rejection_percent=rejection(
            data["counts"][:, :, 0]
        ).tolist(),
        target_conditional_rejection_percent=rejection(
            data["counts"][:, :, 2]
        ).tolist(),
        truth_moments=data["truth_moments"].tolist(),
    )
    summary["mean_candidates"] = [x / limit for x in summary["mean_candidates"]]
    (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Strip clusters and the module-map doublet stage",
        "",
        f"{limit} validation events, identical for both maps. Exact directed hit-pair",
        "enumeration within the stored module-pair topology; no triplet selection.",
        "Native double-precision formulas, inclusive windows and 1e-12 radial guard.",
        "Both maps have the same 257,152 module pairs. All candidate pairs are counted;",
        "there is no sampling of combinatorial doublets.",
        "",
        "## Populations and interpretation",
        "",
        "Truth means exact membership in the directed Acorn track_edges, not merely",
        "a shared particle ID. Non-truth includes all other candidate pairs.",
        "Target truth uses the existing study selection: primary non-electrons,",
        "pT >= 1 GeV, nhits >= 3, radius in [0,260] mm, |d0| <= 2 mm,",
        "|z0| <= 150 mm and |eta| <= 3.",
        "",
        "Standalone rejection uses all topology-supported candidates. Conditional",
        "rejection uses candidates passing the other three cuts. The four conditional",
        "percentages are not additive; correlated cuts can have little incremental",
        "rejection despite substantial standalone rejection.",
        "",
        "Plots separate same-volume pairs. Mixed-volume pairs remain in the data.",
        "Layer-pair rejection counts are in layer_pair_rejection.csv; aggregated",
        "distributions mix module/layer geometry and do not isolate measurement",
        "resolution. Matched reconstructed/true-coordinate plots use the same",
        "topology-supported truth pairs before cuts and directly expose measurement",
        "effects. They include all truth particles, not only the target subset.",
        "Short strips are 0.5 mm segments in this dataset; long strips are 108 mm",
        "in the barrel and 156 mm in the endcaps.",
        "",
        "## Doublets per event",
        "",
        "| Map | Candidates | After all four doublet cuts |",
        "|---|---:|---:|",
    ]
    for m in range(2):
        lines.append(
            f"| {config['map_names'][m]} | {summary['mean_candidates'][m]:,.0f} | "
            f"{summary['mean_survivors'][m]:,.0f} |"
        )
    lines += [
        "",
        "These are intermediate doublets, not final graph edges.",
        "",
        "## Conditional non-truth rejection",
        "",
        "| Map | Region | z0 [%] | dphi [%] | phiSlope [%] | deta [%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in range(2):
        for g in [1, 7, 6, 8]:
            vals = rejection(data["counts"][m, g, 0])
            lines.append(
                "| "
                + config["map_names"][m]
                + " | "
                + REGIONS[g]
                + " | "
                + " | ".join(f"{v:.3f}" for v in vals)
                + " |"
            )
    lines += [
        "",
        "## Coordinate measurement residuals",
        "",
        "RMS(reconstructed minus true) on the same truth pairs, before cuts.",
        "",
        "| Region | deta [1] | dphi [rad] | dr [mm] | dz [mm] |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in [1, 4, 7, 6, 8]:
        moment = data["truth_moments"][0, 0, g]
        vals = [np.sqrt(moment[v, 5] / moment[v, 0]) for v in [3, 1, 4, 5]]
        lines.append(
            "| " + REGIONS[g] + " | " + " | ".join(f"{v:.6g}" for v in vals) + " |"
        )
    lines += [
        "",
        "## Validation and files",
        "",
        "Per-event vectorized truth-edge evaluation reproduces the streaming",
        "truth/target counts, both before and after cuts. Every histogram",
        "includes underflow, overflow and non-finite bins; totals agree with",
        "the cut masks. Layer totals reproduce regional totals. The two pilot",
        "events additionally retain every saved native final-graph edge in",
        "the corresponding doublet acceptance (native_graph_containment.json).",
        "This is not a bitwise CUDA doublet-stage comparison; CPU/CUDA rounding",
        "can differ at exact extrema. No epsilon expansion was used.",
        "",
        "histograms.npz contains all masks, event-level counts, layer counts,",
        "distributions and reconstructed/true moments. Histogram bin layout:",
        "underflow, 120 regular bins, overflow, non-finite. Flow fractions are",
        "included in normalization and labelled when >=0.1% on plotted curves.",
        "config.json in the parent directory freezes map hashes and event IDs.",
        "These previously studied validation events are a diagnostic sample,",
        "not an untouched test set. No end-to-end timing or track-efficiency",
        "claim follows from this doublet study.",
        "",
    ]
    (report / "RESULTS.md").write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    config, data = aggregate(args.output, args.limit)
    print(write_report(args.output, config, data, args.limit))


if __name__ == "__main__":
    main()
