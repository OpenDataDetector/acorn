"""Paired summaries, ablation attribution and plots for a module-map search."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atlasify import atlasify


def aggregate(folder):
    rows = sorted(
        [json.loads(p.read_text()) for p in (folder / "events").glob("*.json")],
        key=lambda r: r["event"],
    )
    names = list(rows[0]["methods"])
    total = np.array([r["methods"]["u4"]["target_total"] for r in rows])
    edges = np.array([[r["methods"][n]["edges"] for n in names] for r in rows])
    truth = np.array([[r["methods"][n]["target_kept"] for n in names] for r in rows])
    draws = np.random.default_rng(731).integers(len(rows), size=(2000, len(rows)))
    boot_e = edges[draws].sum(axis=1)
    boot_t = truth[draws].sum(axis=1)
    boot_total = total[draws].sum(axis=1)
    result = {}
    for j, name in enumerate(names):
        result[name] = dict(
            efficiency=100 * float(truth[:, j].sum() / total.sum()),
            mean_edges=float(edges[:, j].mean()),
            comparisons={},
        )
        for reference in ("u4", "u4_newmask10", "old_rms4"):
            k = names.index(reference)
            result[name]["comparisons"][reference] = dict(
                efficiency_change_pp=100
                * float((truth[:, j] - truth[:, k]).sum() / total.sum()),
                efficiency_change_ci95=np.quantile(
                    100 * (boot_t[:, j] - boot_t[:, k]) / boot_total, [0.025, 0.975]
                ).tolist(),
                edge_reduction_percent=100
                * float(1 - edges[:, j].sum() / edges[:, k].sum()),
                edge_reduction_ci95=np.quantile(
                    100 * (1 - boot_e[:, j] / boot_e[:, k]), [0.025, 0.975]
                ).tolist(),
            )
    return rows, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    a = p.parse_args()
    rows, result = aggregate(a.folder)
    (a.folder / "paired_summary.json").write_text(
        json.dumps(
            dict(events=len(rows), ids=[r["event"] for r in rows], methods=result),
            indent=2,
        )
    )
    reference = result["old_rms4"]
    threshold = result["u4_newmask10"]["efficiency"] - 0.01
    candidates = sorted(
        [n for n, r in result.items() if r["efficiency"] >= threshold],
        key=lambda n: result[n]["mean_edges"],
    )
    lines = [
        "# Exploratory module-map search",
        "",
        f"{len(rows)} common validation events. This is a tuning comparison; bootstrap intervals describe event variation for each fixed configuration, not the effect of selecting the best configuration from this search. A selected map must be confirmed on additional events.",
        "",
        f'Reference throughout: original old-cuts-only unpooled 4RMS map, {reference["efficiency"]:.6f}% efficiency, {reference["mean_edges"]:,.0f} edges/event.',
        "",
        "## Lowest observed edge count at each efficiency threshold",
        "",
        "Discrete tested configurations; no interpolation. The same map may serve multiple thresholds.",
        "",
        "| Required efficiency [%] | Method | Observed efficiency [%] | Mean edges | Edge reduction vs original map [%] |",
        "|---|---|---:|---:|---:|",
    ]
    for target in (
        99.0,
        99.1,
        99.2,
        99.3,
        99.4,
        99.5,
        99.6,
        99.65,
        99.67,
        99.7,
        99.75,
        99.8,
    ):
        eligible = [(n, r) for n, r in result.items() if r["efficiency"] >= target]
        if eligible:
            name, r = min(eligible, key=lambda item: item[1]["mean_edges"])
            reduction = r["comparisons"]["old_rms4"]["edge_reduction_percent"]
            lines.append(
                f"| {target:.2f} | {name} | {r['efficiency']:.6f} | {r['mean_edges']:,.0f} | {reduction:+.2f} |"
            )
    lines += [
        "",
        "## Lowest edge counts within 0.01 percentage points of the selective-new-cut reference efficiency",
        "",
        "| Method | Efficiency [%] | Mean edges | Δ efficiency [pp], paired 95% CI | Edge reduction [%], paired 95% CI |",
        "|---|---:|---:|---|---|",
    ]
    for name in candidates[:15]:
        r = result[name]
        c = r["comparisons"]["old_rms4"]
        lo, hi = c["efficiency_change_ci95"]
        el, eh = c["edge_reduction_ci95"]
        lines.append(
            f"| {name} | {r['efficiency']:.6f} | {r['mean_edges']:,.0f} | {c['efficiency_change_pp']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {c['edge_reduction_percent']:+.2f} [{el:+.2f}, {eh:+.2f}] |"
        )
    lines += [
        "",
        "## Old-cut mechanism ablation",
        "",
        "All new cuts held at their original 4RMS values. Only the ten old cuts change. These are joint graph-union effects; the two mechanisms need not add linearly.",
        "",
        "| Old-cut estimator | Efficiency [%] | Mean edges | Δ target efficiency vs unpooled [pp] | Δ edges/event |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (
        "u4",
        "u4_swap_local_moments_pooled_extrema_old",
        "u4_swap_pooled_moments_local_extrema_old",
        "u4_swap_c4_old",
    ):
        if name not in result:
            continue
        r = result[name]
        lines.append(
            f"| {name} | {r['efficiency']:.6f} | {r['mean_edges']:,.0f} | {r['comparisons']['u4']['efficiency_change_pp']:+.6f} | {r['mean_edges']-result['u4']['mean_edges']:+,.0f} |"
        )
    lines += [
        "",
        "## Per-cut removal of extrema clipping",
        "",
        "Every other cut stays at unpooled 4RMS. Reported changes are net full graph-union changes, not sums of accepted triplets.",
        "",
        "| Cut | Δ efficiency [pp] | Δ edges/event |",
        "|---|---:|---:|",
    ]
    for name, r in result.items():
        if name.startswith("u4_unclip_"):
            lines.append(
                f"| {name.removeprefix('u4_unclip_')} | {r['comparisons']['u4']['efficiency_change_pp']:+.6f} | {r['mean_edges']-result['u4']['mean_edges']:+,.0f} |"
            )
    (a.folder / "REPORT.md").write_text("\n".join(lines) + "\n")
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
    fig, ax = plt.subplots(figsize=(10, 6))
    families = {}
    for name, r in result.items():
        kind = (
            "Growth-capped pooling"
            if "cap" in name
            else "RMS grid"
            if name.startswith("grid")
            else "Ablations / pooling"
        )
        families.setdefault(kind, []).append(r)
    for label, points in families.items():
        ax.scatter(
            [r["mean_edges"] / 1e6 for r in points],
            [r["efficiency"] for r in points],
            s=18,
            alpha=0.6,
            label=label,
        )
    for name, label, marker in [
        ("u4", "All four new cuts, 4RMS", "*"),
        ("u4_newmask10", "Curvature + longitudinal, 4RMS", "D"),
        ("old_rms4", "Current map", "s"),
        ("uminmax", "New min/max", "^"),
    ]:
        r = result[name]
        ax.scatter(
            r["mean_edges"] / 1e6,
            r["efficiency"],
            s=90,
            marker=marker,
            edgecolor="black",
            label=label,
            zorder=5,
        )
    ax.set_xlabel(r"Mean graph edges [$10^6$]")
    ax.set_ylabel("Target-edge efficiency [%]")
    ax.set_ylim(98.9, 99.95)
    atlasify(
        "Internal",
        subtext=f"ODD · {len(rows)} validation events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    ax.set_ylim(98.9, 100.0)
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(a.folder / "tradeoff.png", dpi=160)
    plt.close(fig)
    print(
        "Events",
        len(rows),
        "best qualifying configurations:",
        [(n, result[n]["efficiency"], result[n]["mean_edges"]) for n in candidates[:5]],
    )


if __name__ == "__main__":
    main()
