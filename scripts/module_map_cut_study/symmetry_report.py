"""Summarize the complete ODD symmetry study and render comparison figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from atlasify import atlasify
from scipy.stats import beta

from .spatial_cuts import R_EDGES, Z_EDGES, retention_ratio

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
    "old_rms4": "Current 4RMS",
    "baseline": "Unpooled new 4RMS",
    "rotation": "Rotation: existing",
    "rotation_expanded": "Rotation: expanded",
    "reflection": "z-flip family: existing",
    "reflection_expanded": "z-flip family: expanded",
    "combined": "Combined: existing",
    "combined_expanded": "Combined: expanded",
}


def aggregate(rows):
    methods = list(rows[0]["methods"])
    result = {}
    rng = np.random.default_rng(42)
    draws = rng.integers(len(rows), size=(1000, len(rows)))
    baseline_edges = np.array([r["methods"]["baseline"]["edges"] for r in rows])
    baseline_kept = np.array([r["methods"]["baseline"]["target_kept"] for r in rows])
    for method in methods:
        data = [r["methods"][method] for r in rows]
        edges = np.array([r["edges"] for r in data])
        kept = np.array([r["target_kept"] for r in data])
        total = np.array([r["target_total"] for r in data])
        difference = (
            100
            * (kept[draws].sum(axis=1) - baseline_kept[draws].sum(axis=1))
            / total[draws].sum(axis=1)
        )
        ratio = edges[draws].sum(axis=1) / baseline_edges[draws].sum(axis=1)
        profiles = {}
        for variable in ("eta", "pt"):
            profiles[variable] = {
                "edges": data[0]["efficiency_profiles"][variable]["edges"]
            }
            for field in ("total", "kept"):
                profiles[variable][field] = np.sum(
                    [r["efficiency_profiles"][variable][field] for r in data], axis=0
                ).tolist()
        regional = {}
        for name in ("pixel", "shortstrip", "longstrip", "barrel", "endcap"):
            regions = [r["bins"][name] for r in data]
            regional[name] = {
                field: int(sum(r[field][0] for r in regions))
                for field in ("total", "kept")
            }
            regional[name]["edges"] = sum(r["graph_kept"] for r in regions)
        result[method] = dict(
            edges=edges.tolist(),
            mean_edges=float(edges.mean()),
            graph_ratio=float(edges.sum() / baseline_edges.sum()),
            graph_ratio_ci95=np.quantile(ratio, [0.025, 0.975]).tolist(),
            target_kept=int(kept.sum()),
            target_total=int(total.sum()),
            efficiency=100 * float(kept.sum() / total.sum()),
            efficiency_change_pp=100
            * float((kept.sum() - baseline_kept.sum()) / total.sum()),
            efficiency_change_ci95=np.quantile(difference, [0.025, 0.975]).tolist(),
            profiles=profiles,
            regions=regional,
        )
    effects = {}
    for mode in ("rotation", "reflection", "combined"):
        if mode not in result:
            continue
        before = [r["methods"][mode] for r in rows]
        after = [r["methods"][mode + "_expanded"] for r in rows]
        added_edges = np.array([a["edges"] - b["edges"] for a, b in zip(after, before)])
        added_truth = np.array(
            [a["target_kept"] - b["target_kept"] for a, b in zip(after, before)]
        )
        total = np.array([b["target_total"] for b in before])
        intervals = 100 * added_truth[draws].sum(axis=1) / total[draws].sum(axis=1)
        effects[mode] = dict(
            efficiency_gain_pp=100 * float(added_truth.sum() / total.sum()),
            efficiency_gain_ci95=np.quantile(intervals, [0.025, 0.975]).tolist(),
            mean_added_edges=float(added_edges.mean()),
            mean_added_target_edges=float(added_truth.mean()),
        )
    return dict(events=len(rows), methods=result, topology_effects=effects)


def stamp(ax, events, outside=False):
    atlasify(
        "Internal",
        subtext=f"ColliderML, {events:,} validation events",
        axes=ax,
        outside=outside,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
        **({"enlarge": 1.3} if outside else {}),
    )


def plots(run, summary, spatial):
    out = run / "figures"
    out.mkdir(exist_ok=True)
    for mode in ("rotation", "reflection", "combined"):
        methods = ["old_rms4", "baseline", mode, mode + "_expanded"]
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        for ax, variable in zip(axes[:2], ("eta", "pt")):
            for method, color in zip(methods, ("0.65", "black", "C0", "C3")):
                data = summary["methods"][method]["profiles"][variable]
                edges, total, kept = [
                    np.array(data[k]) for k in ("edges", "total", "kept")
                ]
                value = np.divide(
                    kept,
                    total,
                    out=np.full_like(kept, np.nan, dtype=float),
                    where=total > 0,
                )
                lower = np.where(kept > 0, beta.ppf(0.025, kept, total - kept + 1), 0)
                upper = np.where(
                    kept < total, beta.ppf(0.975, kept + 1, total - kept), 1
                )
                ax.errorbar(
                    (edges[:-1] + edges[1:]) / 2,
                    100 * value,
                    xerr=np.diff(edges) / 2,
                    yerr=100 * np.maximum(0, np.stack((value - lower, upper - value))),
                    fmt="none",
                    color=color,
                    label=LABELS[method],
                )
            ax.set_xlabel(
                r"Particle $\eta$" if variable == "eta" else r"Particle $p_T$ [GeV]"
            )
            ax.set_ylabel("Target-edge efficiency [%]")
            ax.set_xlim(edges[0], edges[-1])
            if variable == "pt":
                ax.set_xscale("log")
            stamp(ax, summary["events"])
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        profile_limits = [ax.get_ylim() for ax in axes[:2]]
        axes[1].sharey(axes[0])
        axes[0].set_ylim(
            min(bounds[0] for bounds in profile_limits),
            max(bounds[1] for bounds in profile_limits),
        )
        edge_values = np.concatenate([summary["methods"][m]["edges"] for m in methods])
        boundaries = np.linspace(edge_values.min() * 0.95, edge_values.max() * 1.05, 41)
        for method, color in zip(methods, ("0.65", "black", "C0", "C3")):
            axes[2].stairs(
                np.histogram(summary["methods"][method]["edges"], boundaries)[0],
                boundaries / 1e6,
                color=color,
                label=LABELS[method],
            )
        axes[2].set_xlabel(r"Graph edges [$10^6$]")
        axes[2].set_ylabel("Events")
        stamp(axes[2], summary["events"])
        if axes[2].get_legend() is not None:
            axes[2].get_legend().remove()
        handles, labels = axes[2].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4)
        fig.subplots_adjust(bottom=0.22, wspace=0.3)
        fig.savefig(out / f"{mode}_comparison.png", dpi=160)
        plt.close(fig)
    methods = spatial["methods"].tolist()
    baseline = methods.index("baseline")
    for mode in ("rotation", "reflection", "combined"):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
        for row, name in enumerate((mode, mode + "_expanded")):
            index = methods.index(name)
            for col, observable in enumerate(("target", "graph")):
                ax = axes[row, col]
                numerator, denominator = (
                    spatial[observable][index],
                    spatial[observable][baseline],
                )
                if observable == "target":
                    values = retention_ratio(numerator, denominator, minimum=1)
                    values.mask |= spatial["target_total"] < 100
                    norm = TwoSlopeNorm(vmin=0.98, vcenter=1, vmax=1.02)
                    label = r"$\epsilon_{\mathrm{sym}}/\epsilon_{\mathrm{unpooled}}$"
                else:
                    values = retention_ratio(numerator, denominator, minimum=100)
                    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=3)
                    label = r"$N_{\mathrm{sym}}/N_{\mathrm{unpooled}}$"
                cmap = plt.get_cmap("RdBu_r").copy()
                cmap.set_bad("0.93")
                artist = ax.pcolormesh(
                    Z_EDGES, R_EDGES, values, cmap=cmap, norm=norm, rasterized=True
                )
                fig.colorbar(artist, ax=ax, label=label, extend="both")
                ax.set_title(LABELS[name], pad=45)
                ax.set_xlabel("z [mm]")
                ax.set_ylabel("r [mm]")
                stamp(ax, summary["events"], outside=True)
        axes[0, 0].set_xlim(-3200, 3200)
        axes[0, 0].set_ylim(0, 1150)
        fig.subplots_adjust(top=0.87, hspace=0.65, wspace=0.32)
        fig.savefig(out / f"{mode}_spatial_ratios.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def report(run, summary, maps, audit):
    baseline = summary["methods"]["baseline"]
    current = summary["methods"]["old_rms4"]
    rotation = summary["methods"]["rotation"]
    combined = summary["methods"]["combined"]
    expansion = summary["topology_effects"]["combined"]
    lines = [
        "# ODD module-map symmetry study",
        "",
        "80,000 training events; 1,000 independent validation events; 4RMS windows clipped to training extrema. All existing cuts and all four new cuts are included. No retraining.",
        "",
        "## Interpretation",
        "",
        f"Pooling increases statistical support and recovers target-edge efficiency, but the evaluated 4RMS operating points produce larger graphs. Combined pooling on existing connections changes efficiency from {baseline['efficiency']:.5f}% to {combined['efficiency']:.5f}% while increasing graph size by {100*(combined['graph_ratio']-1):.1f}%. Compared with the current map, its efficiency is {combined['efficiency']-current['efficiency']:+.5f} percentage points different and its graph is {100*(combined['mean_edges']/current['mean_edges']-1):+.1f}% different. It is therefore not an improvement over the current map on these two aggregate metrics at this operating point.",
        "",
        f"Rotation pooling on existing connections is the more promising tested compromise: {rotation['efficiency']:.5f}% efficiency with {rotation['mean_edges']:,.0f} edges/event, or {100*(1-rotation['mean_edges']/current['mean_edges']):.1f}% fewer edges than the current map at {current['efficiency']-rotation['efficiency']:.5f} percentage points lower efficiency. The eta and pT profiles cross the current-map profiles, so the aggregate number does not describe a uniform loss. This does not yet establish an improvement at matched efficiency.",
        "",
        f"Missing-connection expansion contributes little beyond pooling existing connections. For combined pooling it adds {expansion['mean_added_target_edges']:.3f} target edges/event ({expansion['efficiency_gain_pp']:.6f} percentage points) at a cost of {expansion['mean_added_edges']:,.0f} graph edges/event. This result covers only additions with exactly transferable cuts; broader additions blocked by diff_dydx remain untested.",
        "",
        "The next useful comparison would vary window settings using the saved pooled moments and compare graph size at matched achieved efficiency, starting with rotation pooling on existing connections. No retraining is needed for that comparison, but it has not been run here. Pooling changes both moments and sampled extrema; this study does not separately attribute widening to those two effects or to each individual cut. Full distribution agreement and detector-response symmetry also remain open beyond the geometry and moment checks below.",
        "",
        "## Graph results",
        "",
        "Changes are relative to the unpooled new 4RMS map. Efficiency changes are percentage points; graph ratios above one mean larger graphs.",
        "",
        "| Map | Target efficiency [%] | Change [pp] | Mean edges | Edge ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, data in summary["methods"].items():
        lines.append(
            f"| {LABELS[method]} | {data['efficiency']:.6f} | {data['efficiency_change_pp']:+.6f} | {data['mean_edges']:,.0f} | {data['graph_ratio']:.4f} |"
        )
    lines += [
        "",
        "Paired event-bootstrap 95% intervals (1,000 resamples, seed 42) are in summary.json. Profile bars show marginal binomial Clopper-Pearson 95% intervals; they do not model correlations between edges from the same event.",
        "",
        "### Isolated effect of adding connections",
        "",
        "Each expanded map uses exactly the same cut windows as its existing-connection counterpart; only permitted topology changes.",
        "",
        "| Family | Additional efficiency [pp, 95% CI] | Additional target edges/event | Additional graph edges/event |",
        "|---|---:|---:|---:|",
    ]
    for mode, effect in summary["topology_effects"].items():
        ci = effect["efficiency_gain_ci95"]
        lines.append(
            f"| {mode} | {effect['efficiency_gain_pp']:.6f} [{ci[0]:.6f}, {ci[1]:.6f}] | {effect['mean_added_target_edges']:.3f} | {effect['mean_added_edges']:,.0f} |"
        )
    lines += [
        "",
        "## Geometry and topology",
        "",
        f"The input has {maps['original_triplets']:,} module triplets. The evaluated candidate union has {maps['candidate_triplets']:,}. Reflection excludes {maps['reflection_plane_excluded']:,} triplets whose three module centres all lie at z=0 because their reflection orientation is ambiguous.",
        "",
        "| Transformation family | Missing triplets identified | Eligible for expansion |",
        "|---|---:|---:|",
    ]
    for mode in ("rotation", "reflection"):
        lines.append(
            f"| {mode} | {maps['missing'][mode]:,} | {maps['eligible'][mode]:,} |"
        )
    lines += [
        "",
        "Missing counts are unique within each family, not additive between families. Only additions with an exactly transferable global diff_dydx cut enter evaluated maps. Broader rotations retain that cut's separately pooled half-turn statistics. Reflection classes include compositions of valid reflected transformations; these compositions can themselves be rotations.",
        "",
        "Geometry matching requires a common rigid transformation of all modules in a connection, compatible sensor corners, local readout axes and technology. Accepted transforms are unchanged when matching tolerances are varied tenfold. Sensor-centre agreement alone is insufficient.",
        "Canonical z orientation uses the first module centre with |z| > 0.001 mm; smaller values are treated as nominal zero for this orientation decision only. Hit coordinates and training statistics are not rounded. Pair preselection windows enclose both legs of the triplet windows, as in the unpooled reference construction.",
        "",
        "## Statistical support",
        "",
        "Counts below are occurrence counts, not independent events. Gains do not imply an equivalent increase in independently simulated events.",
        "",
        "| Family | Median count gain, new cuts | Existing rows gaining support | Median count gain, diff_dydx |",
        "|---|---:|---:|---:|",
    ]
    for mode in ("rotation", "reflection", "combined"):
        diag = maps["diagnostics"][mode]
        lines.append(
            f"| {mode} | {diag['circle_d0']['count_gain_quantiles'][2]:.2f} | {diag['circle_d0']['pooled_rows']:,} | {diag['diff_dydx']['count_gain_quantiles'][2]:.2f} |"
        )
    lines += [
        "",
        "All four new features share these counts in this training sample. Signed d0, circle curvature and beamspot-doublet curvature difference are invariant under the tested rotations/reflections; longitudinal residual changes sign under z reflection. Reflected extrema are swapped and negated. Each feature has its own denominator, and each original source row contributes once per symmetry class.",
        "",
        "### Cut-window changes under combined pooling",
        "",
        "Width ratios below exclude originally zero-width/non-finite windows. Mean shifts are descriptive, not significance tests; they are expressed in pooled RMS units for original connections with at least 100 observations.",
        "",
        "| Cut | Median width ratio | Median absolute mean shift/RMS | 99th percentile mean shift/RMS |",
        "|---|---:|---:|---:|",
    ]
    distributions = json.loads((run / "distribution_diagnostics.json").read_text())
    for name, diagnostic in maps["diagnostics"]["combined"].items():
        shift = distributions["combined"][name]["mean_shift_in_pooled_rms_n_ge_100"]
        lines.append(
            f"| {name} | {diagnostic['width_ratio_quantiles'][2]:.3f} | {shift[0]:.4f} | {shift[2]:.4f} |"
        )
    lines += [
        "",
        "## Detector-region results",
        "",
        "| Region | Map | Efficiency [%] | Mean graph edges |",
        "|---|---|---:|---:|",
    ]
    for region in ("pixel", "shortstrip", "longstrip", "barrel", "endcap"):
        for method in ("baseline", "combined", "combined_expanded"):
            row = summary["methods"][method]["regions"][region]
            lines.append(
                f"| {region} | {LABELS[method]} | {100*row['kept']/row['total']:.5f} | {row['edges']/summary['events']:,.0f} |"
            )
    lines += [
        "",
        "These regions overlap and do not exhaust mixed-region edges. Per-feature, per-region statistics gains are in pooling_audit.json.",
        "",
        "## Plots",
        "",
    ]
    for mode in ("rotation", "reflection", "combined"):
        lines += [
            f"### {mode.capitalize()}",
            "",
            f"![Efficiency and graph size](figures/{mode}_comparison.png)",
            "",
            f"![Spatial ratios](figures/{mode}_spatial_ratios.png)",
            "",
        ]
    lines += [
        "## Validation and limitations",
        "",
        "- Unpooled graph edges, target counts and accepted triplet counts matched the previous study on all 1,000 events.",
        "- On the first event, every variant matched a separate graph build exactly, including edge identities.",
        "- Pooled moments were independently checked for 40 sampled rows per feature per family; exported bounds were checked against saved arrays.",
        "- ROOT module identifiers use native ULong_t. Occurence=0 in inference-only ROOT files is a schema placeholder, not a training count. Actual feature-wise statistics are in statistics/*.npz, indexed by topology.npz. Do not feed the inference-only ROOT files into a mean/RMS converter.",
        "- r–z coordinates use cylindrical edge midpoints. Efficiency ratios use common target-truth denominators; bins with fewer than 100 target edges or no retained reference target edges are masked. Edge ratios mask fewer than 100 reference graph edges.",
        "- Geometry/readout equivalence does not prove full simulation symmetry. The available digitization configuration has side-dependent reported covariance values; field/material/beamspot equivalence is not established from the map. Validation measures the actual consequence of pooling.",
        "- Aggregate moments cannot establish equality of full distributions or reproduce arbitrary rotations of global slope differences. No result here establishes downstream tracking performance or production-kernel timing.",
        "- This is a fixed-4RMS comparison, not a comparison at fixed achieved efficiency. Pooling changes the operating point; a claim of improved graph size at matched efficiency would require a separate window-setting comparison.",
        "",
        "## Reproduction",
        "",
        "See scripts/module_map_cut_study/README.md for the geometry, pooling, native-export, evaluation and report commands. Exact input hashes are in geometry.json, maps.json and evaluation/config.json. Original maps are preserved.",
    ]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    maps = json.loads((run / "maps.json").read_text())
    original = Path(maps["original"])
    ids = json.loads((original / "comparison.json").read_text())["ids"]
    rows = [
        json.loads((run / "evaluation/events" / f"{i}.json").read_text()) for i in ids
    ]
    assert len(rows) == 1000 and [r["event"] for r in rows] == ids
    assert rows[0]["direct_checked"]
    summary = aggregate(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    totals = {}
    for event in ids:
        with np.load(run / "evaluation/events" / f"{event}.npz") as data:
            for name in ("graph", "target", "target_total"):
                totals[name] = totals.get(name, 0) + data[name]
    methods = list(rows[0]["methods"])
    for i, method in enumerate(methods):
        assert totals["graph"][i].sum() == sum(summary["methods"][method]["edges"])
        assert totals["target"][i].sum() == summary["methods"][method]["target_kept"]
        assert (
            totals["target_total"].sum() == summary["methods"][method]["target_total"]
        )
    np.savez_compressed(run / "spatial.npz", methods=np.array(methods), **totals)
    audit = json.loads((run / "pooling_audit.json").read_text())
    with np.load(run / "spatial.npz") as spatial:
        plots(run, summary, spatial)
    report(run, summary, maps, audit)
    print(run / "REPORT.md")


if __name__ == "__main__":
    main()
