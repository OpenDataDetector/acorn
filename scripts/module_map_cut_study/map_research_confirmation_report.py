"""Report frozen-map confirmation with paired event-bootstrap regional checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from .map_research_report import aggregate
from .manifest import sha256


def regional(rows, method, reference, weights):
    result = {}
    for variable in ("eta", "pt"):
        data = [r["methods"][method]["efficiency_profiles"][variable] for r in rows]
        base = [r["methods"][reference]["efficiency_profiles"][variable] for r in rows]
        total = np.array([x["total"] for x in data])
        np.testing.assert_array_equal(total, np.array([x["total"] for x in base]))
        for a, b in zip(data, base):
            np.testing.assert_array_equal(a["edges"], b["edges"])
        difference = np.array([x["kept"] for x in data]) - np.array(
            [x["kept"] for x in base]
        )
        den = total.sum(axis=0)
        delta = np.divide(
            100 * difference.sum(axis=0),
            den,
            out=np.full(len(den), np.nan),
            where=den > 0,
        )
        boot_den = weights @ total
        boot = np.divide(
            100 * (weights @ difference),
            boot_den,
            out=np.full_like(boot_den, np.nan, dtype=float),
            where=boot_den > 0,
        )
        intervals = np.nanquantile(boot, [0.025, 0.975], axis=0)
        eligible = np.flatnonzero(den >= 1000)
        worst = int(eligible[np.argmin(delta[eligible])]) if len(eligible) else None
        result[variable] = dict(
            edges=data[0]["edges"],
            total=den.tolist(),
            efficiency_change_pp=delta.tolist(),
            ci95=intervals.T.tolist(),
            finite_bootstrap_replicates=np.isfinite(boot).sum(axis=0).tolist(),
            worst_populated_bin=worst,
            profile_target_coverage=float(
                den.sum() / sum(r["methods"][method]["target_total"] for r in rows)
            ),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    a = p.parse_args()
    assert (a.folder / "complete.json").exists()
    cfg = json.loads((a.run / "study.json").read_text())
    rows, stats = aggregate(a.folder)
    assert sorted(r["event"] for r in rows) == sorted(cfg["ids"])
    assert not set(cfg["ids"]) & set(
        json.loads((a.run / "selection.json").read_text())["tuning_ids"]
    )
    n = len(rows)
    weights = np.random.default_rng(9482).multinomial(n, np.full(n, 1 / n), size=2000)
    profiles = {
        name: regional(rows, name, "old_rms4", weights)
        for name in cfg["selected_methods"]
    }
    result = dict(
        events=n,
        ids=cfg["ids"],
        selected_methods=cfg["selected_methods"],
        methods=stats,
        profiles_vs_original=profiles,
        selection_sha256=sha256(a.run / "selection.json"),
        code_sha256=sha256(Path(__file__)),
        interpretation="Fixed recipes selected on separate tuning events. Paired event-bootstrap percentile 95% intervals; regional intervals are pointwise and not multiplicity-adjusted.",
    )
    (a.folder / "confirmation_summary.json").write_text(json.dumps(result, indent=2))
    primary = json.loads((a.run / "selection.json").read_text())["primary_method"]
    comparison = stats[primary]["comparisons"]["u4_newmask10"]
    efficiency_low, efficiency_high = comparison["efficiency_change_ci95"]
    edges_low, edges_high = comparison["edge_reduction_ci95"]
    lines = [
        "# Disjoint validation confirmation",
        "",
        f"{n} frozen validation events, disjoint from the 100-event tuning sample. New recipes were selected before their outcomes on these events were evaluated; historical reference maps have earlier results. This is not the untouched test set.",
        "",
        "Reference: original old-cuts-only unpooled 4RMS map. Efficiency is target-edge efficiency, not reconstructed-track efficiency.",
        "u4_newmask0 is the old-cuts-only map rebuilt from the new training statistics; u4_newmask10 adds curvature and z_residual at 4RMS. u3/u35/u4 apply all fourteen cuts at 3/3.5/4RMS.",
        "",
        f"Frozen primary choice: `{primary}`. Against the predeclared selective-new-cut comparator `u4_newmask10`, edge reduction is {comparison['edge_reduction_percent']:.4f}% (paired 95% CI {edges_low:.4f} to {edges_high:.4f}%), and efficiency change is {comparison['efficiency_change_pp']:+.6f} percentage points (95% CI {efficiency_low:+.6f} to {efficiency_high:+.6f}).",
        "",
        "| Method | Efficiency [%] | Mean edges/event | Edge reduction [%], 95% CI | Efficiency change [pp], 95% CI |",
        "|---|---:|---:|---|---|",
    ]
    names = list(
        dict.fromkeys(
            [
                "old_rms4",
                "u3",
                "u35",
                "u4",
                "u4_newmask0",
                "u4_newmask10",
                *cfg["selected_methods"],
            ]
        )
    )
    for name in names:
        r = stats[name]
        c = r["comparisons"]["old_rms4"]
        lo, hi = c["efficiency_change_ci95"]
        el, eh = c["edge_reduction_ci95"]
        lines.append(
            f"| {name} | {r['efficiency']:.6f} | {r['mean_edges']:,.0f} | {c['edge_reduction_percent']:+.2f} [{el:+.2f}, {eh:+.2f}] | {c['efficiency_change_pp']:+.6f} [{lo:+.6f}, {hi:+.6f}] |"
        )
    lines += [
        "",
        "## Regional checks",
        "",
        "The following are the worst observed bins with at least 1,000 target edges. They are descriptive checks, selected after examining the bins; intervals are pointwise, not simultaneous. Full profiles and their coverage are in confirmation_summary.json. The pT profiles cover 1–100 GeV.",
        "",
        "| Method | Variable | Bin | Efficiency change [pp], 95% CI |",
        "|---|---|---|---|",
    ]
    for name, variables in profiles.items():
        for variable, r in variables.items():
            k = r["worst_populated_bin"]
            if k is not None:
                lo, hi = r["ci95"][k]
                lines.append(
                    f"| {name} | {variable} | {r['edges'][k]:.3g}–{r['edges'][k+1]:.3g} | {r['efficiency_change_pp'][k]:+.5f} [{lo:+.5f}, {hi:+.5f}] |"
                )
    lines += [
        "",
        "Graph sizes include the four-new-cut triplet filter after the native ten-cut GPU graph builder. No GNN throughput or track-reconstruction gain is inferred from these measurements.",
        "",
    ]
    (a.folder / "CONFIRMATION.md").write_text("\n".join(lines))
    print("Confirmed-event report:", a.folder / "CONFIRMATION.md")


if __name__ == "__main__":
    main()
