"""Audit and publish the fixed100 legacy-only native scan."""
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from atlasify import atlasify

from .old_only_scan import RUN
from .map_research_tradeoff import collect
from .manifest import sha256

DEST = Path("/eos/user/b/bhuth/slides/colliderml_gnn/mm_study_100ev")


def main():
    cfg = json.loads((RUN / "study.json").read_text())
    assert len(cfg["ids"]) == 100
    history = collect()
    prior = {p["name"]: p for p in history["points"]}
    baseline = prior["old_rms4"]
    results = {}
    events = {i: dict(event=i, methods={}) for i in cfg["ids"]}
    for name, assignment in cfg["methods"].items():
        data = json.loads((RUN / "results" / (name + ".json")).read_text())
        assert [r["event"] for r in data["events"]] == cfg["ids"] == history["ids"]
        for suffix, key in [
            (".triplets.root", "map_sha256"),
            (".doublets.root", "doublets_sha256"),
        ]:
            assert data[key] == sha256(RUN / "maps" / (name + suffix))
        values = np.array(
            [
                [r[k] for k in ("edges", "target_kept", "target_total")]
                for r in data["events"]
            ]
        )
        np.testing.assert_array_equal(
            values[:, 2], np.array(baseline["event_counts"])[:, 2]
        )
        results[name] = dict(
            name=name,
            mean_edges=float(values[:, 0].mean()),
            efficiency=100 * float(values[:, 1].sum() / values[:, 2].sum()),
            event_counts=values.tolist(),
            recipe=[cfg["option_names"][i] if i >= 0 else "off" for i in assignment],
        )
        for r in data["events"]:
            events[r["event"]]["methods"][name] = {
                k: v for k, v in r.items() if k != "event"
            }
    parity = {}
    for new, old in [
        ("old_u4", "u4_newmask0"),
        ("old_u3", "lowgrid_u3_doff_goff"),
        ("old_u35", "lowgrid_u35_doff_goff"),
    ]:
        np.testing.assert_array_equal(
            results[new]["event_counts"], prior[old]["event_counts"]
        )
        parity[new] = dict(reference=old, exact_events=100)
    for p in results.values():
        p["edge_reduction_percent"] = 100 * (
            1 - p["mean_edges"] / baseline["mean_edges"]
        )
        p["efficiency_change_pp"] = p["efficiency"] - baseline["efficiency"]
        p["pareto"] = not any(
            q["mean_edges"] <= p["mean_edges"]
            and q["efficiency"] >= p["efficiency"]
            and (q["mean_edges"] < p["mean_edges"] or q["efficiency"] > p["efficiency"])
            for q in results.values()
        )
    # All fourteen features must actually be active in the comparator recipes.
    fourteen = [
        p for p in history["points"] if p["recipe"] and "off" not in p["recipe"]
    ]
    thresholds = [99.0, 99.2, 99.4, 99.6, baseline["efficiency"]]
    selections = []
    rng = np.random.default_rng(20261001)
    samples = rng.integers(0, 100, size=(5000, 100))
    base = np.array(baseline["event_counts"])
    for threshold in thresholds:
        p = min(
            (p for p in results.values() if p["efficiency"] >= threshold),
            key=lambda p: p["mean_edges"],
        )
        q = min(
            (p for p in fourteen if p["efficiency"] >= threshold),
            key=lambda p: p["mean_edges"],
        )
        values = np.array(p["event_counts"])
        b, v = base[samples].sum(axis=1), values[samples].sum(axis=1)
        ci_edges = np.percentile(100 * (1 - v[:, 0] / b[:, 0]), [2.5, 97.5]).tolist()
        ci_eff = np.percentile(
            100 * (v[:, 1] / v[:, 2] - b[:, 1] / b[:, 2]), [2.5, 97.5]
        ).tolist()
        selections.append(
            dict(
                threshold=threshold,
                method=p["name"],
                efficiency=p["efficiency"],
                mean_edges=p["mean_edges"],
                edge_reduction_percent=p["edge_reduction_percent"],
                efficiency_change_pp=p["efficiency_change_pp"],
                edge_reduction_ci95=ci_edges,
                efficiency_change_ci95_pp=ci_eff,
                fourteen_method=q["name"],
                fourteen_efficiency=q["efficiency"],
                fourteen_mean_edges=q["mean_edges"],
                extra_edges_vs_fourteen_percent=100
                * (p["mean_edges"] / q["mean_edges"] - 1),
            )
        )
    summary = dict(
        events=100,
        ids=cfg["ids"],
        reference=baseline,
        points=list(results.values()),
        selections=selections,
        native_parity=parity,
        caveat="Tuning sample; event bootstrap intervals do not account for selection.",
        code_sha256=sha256(Path(__file__)),
    )
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))
    (RUN / "events").mkdir(exist_ok=True)
    for i, r in events.items():
        (RUN / "events" / f"{i}.json").write_text(json.dumps(r))
    with (RUN / "points.csv").open("w") as f:
        keys = [
            "name",
            "efficiency",
            "mean_edges",
            "edge_reduction_percent",
            "efficiency_change_pp",
            "pareto",
        ]
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: p[k] for k in keys} for p in results.values())
    report = [
        "# Legacy ten-cut module-map study",
        "",
        "Fixed 100-event tuning sample, unchanged baseline PyMMG, original triplet topology. "
        "Every exported ROOT map omits all four new-cut branches. Efficiency is aggregate selected truth-edge recall; graph size counts the final union of supported edges.",
        "",
        f"Original production map: {baseline['efficiency']:.6f}% efficiency, {baseline['mean_edges']:,.0f} edges/event.",
        "",
        "| Minimum efficiency [%] | Legacy recipe | Measured efficiency [%] | Edges/event | Reduction vs original [%] | Best fourteen-cut edges/event |",
        "|---|---|---|---|---|---|",
    ]
    for p in selections:
        report.append(
            f"| {p['threshold']:.6f} | {p['method']} | {p['efficiency']:.6f} | {p['mean_edges']:,.0f} | {p['edge_reduction_percent']:.2f} | {p['fourteen_mean_edges']:,.0f} |"
        )
    report += [
        "",
        "These are the best tested points meeting each threshold, not interpolated comparisons at identical efficiency. "
        "All-fourteen comparators use the same events and denominator. The minimum-efficiency thresholds are selection criteria, not guarantees on new data.",
        "",
        "## Parameters and provenance",
        "",
        "`u`, `r`, `f`, `c` denote local, rotation, reflection, and combined pooling. "
        "`25`, `35`, `425`, `45` denote RMS multipliers 2.5, 3.5, 4.25, 4.5. "
        "RMS is the standard deviation about the mean; windows are clipped to observed extrema. "
        "`cap05/1/15/2/4` use combined 4RMS, limiting outward widening from local 4RMS to 0.5/1/1.5/2/4 local standard deviations while retaining tightening. "
        "`pmle` intersects combined 4RMS windows with local extrema. "
        "`dphiuN` restores both delta-phi windows to local N RMS. All ten legacy cuts remain enabled.",
        "",
        "The rebuilt local 4RMS map and original production map are distinct training artifacts. "
        "Native local 3, 3.5, and 4RMS results match the earlier reconstructed-acceptance study exactly for all 100 events.",
        "",
        "Target population: primary non-electron particles, pT >= 1 GeV, >= 3 hits, production radius 0–260 mm, |d0| <= 2 mm, |z0| <= 150 mm, |eta| <= 3. "
        "No track reconstruction or downstream GNN latency is measured.",
        "",
        "Selected legacy ROOT pairs and YAML descriptions are in `old_only_maps/`. "
        "The YAML records frozen per-cut bound options; regeneration uses `old_only_scan prepare` and the source refinement arrays. "
        "The scan does not need changes to Acorn or MMG inference.",
        "",
        "Uncertainties in `old_only_summary.json` use paired event bootstrap (5000 resamples). "
        "They describe sample fluctuations and do not correct for selecting recipes on this same sample. Confirm frozen winners on independent events before deployment.",
    ]
    (RUN / "REPORT.md").write_text("\n".join(report) + "\n")
    plot(summary, fourteen)
    DEST.mkdir(exist_ok=True, parents=True)
    for src, dst in [
        ("REPORT.md", "OLD_ONLY_REPORT.md"),
        ("summary.json", "old_only_summary.json"),
        ("points.csv", "old_only_points.csv"),
    ]:
        shutil.copyfile(RUN / src, DEST / dst)
    target = DEST / "old_only_maps"
    target.mkdir(exist_ok=True)
    for name in sorted({p["method"] for p in selections} | {"old_u4"}):
        for suffix in [".triplets.root", ".doublets.root", ".yaml"]:
            src, dst = RUN / "maps" / (name + suffix), target / (name + suffix)
            shutil.copyfile(src, dst)
            assert sha256(src) == sha256(dst)
    print(json.dumps(selections, indent=2))


def plot(summary, fourteen):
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
    for suffix, ylim in [("", (99, 100)), ("_zoom", (99.58, 99.9))]:
        fig, ax = plt.subplots(figsize=(10, 6.5))
        frontier = [
            p
            for p in fourteen
            if not any(
                q["mean_edges"] <= p["mean_edges"]
                and q["efficiency"] >= p["efficiency"]
                and (
                    q["mean_edges"] < p["mean_edges"]
                    or q["efficiency"] > p["efficiency"]
                )
                for q in fourteen
            )
        ]
        ax.scatter(
            [p["mean_edges"] / 1e6 for p in frontier],
            [p["efficiency"] for p in frontier],
            c="#999999",
            marker="x",
            label="Fourteen-cut best observed trade-offs",
        )
        groups = [
            ("Local RMS", "#0072B2", "o", lambda n: n.startswith("old_u")),
            ("Rotation pooling", "#E69F00", "s", lambda n: n.startswith("old_r")),
            ("Reflection pooling", "#009E73", "^", lambda n: n.startswith("old_f")),
            (
                "Combined / capped pooling",
                "#D55E00",
                "D",
                lambda n: n.startswith(("old_c", "old_p")),
            ),
        ]
        for label, color, marker, predicate in groups:
            points = [p for p in summary["points"] if predicate(p["name"])]
            ax.scatter(
                [p["mean_edges"] / 1e6 for p in points],
                [p["efficiency"] for p in points],
                c=color,
                marker=marker,
                s=35,
                alpha=0.75,
                label="Ten cuts: " + label,
            )
        points = [p for p in summary["points"] if p["pareto"]]
        ax.scatter(
            [p["mean_edges"] / 1e6 for p in points],
            [p["efficiency"] for p in points],
            facecolors="none",
            edgecolors="black",
            s=90,
            label="Ten-cut best observed trade-offs",
        )
        b = summary["reference"]
        ax.scatter(
            [b["mean_edges"] / 1e6],
            [b["efficiency"]],
            c="black",
            marker="*",
            s=180,
            label="Original production: ten cuts, local 4RMS",
            zorder=5,
        )
        ax.set_xlabel(r"Mean graph edges [$10^6$]")
        ax.set_ylabel("Target-edge efficiency [%]")
        ax.set_ylim(*ylim)
        ax.set_xlim(0.9, 3.7)
        atlasify(
            "Internal",
            subtext="ColliderML / ODD · 100 fixed validation events",
            axes=ax,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
        )
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.16)
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        for ext in ["pdf", "png", "svg"]:
            name = f"module_map_old_only_{stamp}{suffix}.{ext}"
            fig.savefig(RUN / name, dpi=180)
            shutil.copyfile(RUN / name, DEST / name)
            shutil.copyfile(
                RUN / name, DEST / f"module_map_old_only_latest{suffix}.{ext}"
            )
        plt.close(fig)


if __name__ == "__main__":
    main()
