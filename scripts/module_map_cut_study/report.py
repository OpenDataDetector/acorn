"""Generate an event-bootstrap report from completed, independently calibrated tests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluate import bootstrap_ratio
from .manifest import sha256


def bin_labels(name, values):
    if "boundaries" not in values:
        return [name]
    units = {"pt": " GeV", "d0": " mm", "z0": " mm"}.get(name, "")
    edges = values["boundaries"]
    return [f"[{low}, {high}){units}" for low, high in zip(edges[:-1], edges[1:])]


def summarize(events, name, point):
    rows = [event["methods"][name][point] for event in events]
    fields = {
        key: np.array([row[key] for row in rows])
        for key in rows[0]
        if key not in ("bins", "triplet_kept")
    }
    output = {}
    for label, numerator, denominator in [
        (
            "graph_reduction",
            fields["baseline_edges"] - fields["edges"],
            fields["baseline_edges"],
        ),
        (
            "scoped_graph_reduction",
            fields["scoped_baseline_edges"] - fields["scoped_edges"],
            fields["scoped_baseline_edges"],
        ),
        ("target_retention", fields["target_kept"], fields["target_baseline"]),
        (
            "scoped_target_retention",
            fields["scoped_target_kept"],
            fields["scoped_target_baseline"],
        ),
        ("target_efficiency", fields["target_kept"], fields["target_total"]),
        (
            "baseline_target_efficiency",
            fields["target_baseline"],
            fields["target_total"],
        ),
        ("true_retention", fields["true_kept"], fields["true_baseline"]),
        ("true_efficiency", fields["true_kept"], fields["true_total"]),
        ("baseline_true_efficiency", fields["true_baseline"], fields["true_total"]),
        (
            "fake_reduction",
            fields["fake_baseline"] - fields["fake_kept"],
            fields["fake_baseline"],
        ),
        (
            "component_preservation",
            fields["largest_component_preserved"],
            fields["target_particles"],
        ),
        ("connected3_fraction", fields["connected3"], fields["target_particles"]),
        (
            "baseline_connected3_fraction",
            fields["baseline_connected3"],
            fields["target_particles"],
        ),
    ]:
        output[label] = bootstrap_ratio(numerator, denominator)
    output["counts"] = {key: int(values.sum()) for key, values in fields.items()}
    output["bins"] = {}
    for variable in rows[0]["bins"]:
        data = {
            key: np.array([row["bins"][variable][key] for row in rows])
            for key in ("kept", "baseline", "total")
        }
        output["bins"][variable] = [
            dict(
                label=label,
                retention=bootstrap_ratio(data["kept"][:, i], data["baseline"][:, i]),
                efficiency=bootstrap_ratio(data["kept"][:, i], data["total"][:, i]),
                baseline=int(data["baseline"][:, i].sum()),
                kept=int(data["kept"][:, i].sum()),
                total=int(data["total"][:, i].sum()),
            )
            for i, label in enumerate(bin_labels(variable, rows[0]["bins"][variable]))
        ]
        if "graph_baseline" in rows[0]["bins"][variable]:
            region = output["bins"][variable][0]
            region["graph_counts"] = {}
            for kind in ("graph", "fake"):
                baseline = np.array(
                    [row["bins"][variable][kind + "_baseline"] for row in rows]
                )
                kept = np.array([row["bins"][variable][kind + "_kept"] for row in rows])
                region[kind + "_reduction"] = bootstrap_ratio(baseline - kept, baseline)
                region["graph_counts"].update(
                    {
                        kind + "_baseline": int(baseline.sum()),
                        kind + "_kept": int(kept.sum()),
                    }
                )
    triplet_base = np.array([event["triplet_counts"] for event in events])
    triplet_kept = np.array([row["triplet_kept"] for row in rows])
    output["triplets"] = {
        label: bootstrap_ratio(triplet_kept[:, i], triplet_base[:, i])
        for i, label in enumerate(
            ("fake_retention", "target_retention", "other_true_retention")
        )
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config = json.loads((args.evaluation / "evaluation.json").read_text())
    if config["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("report manifest mismatch")
    events = [
        json.loads((args.evaluation / "test" / f"event{i}.json").read_text())
        for i in manifest["splits"]["test"]
    ]
    summary = {
        name: [summarize(events, name, k) for k in range(len(config["retentions"]))]
        for name in events[0]["methods"]
    }
    result = dict(
        config=config,
        events=len(events),
        metrics=summary,
        invalid_physics=np.sum([e["invalid_physics"] for e in events], axis=0).tolist(),
        triplet_fallback=np.sum(
            [e["triplet_fallback"] for e in events], axis=0
        ).tolist(),
        doublet_fallback=np.sum(
            [e["doublet_fallback"] for e in events], axis=0
        ).tolist(),
        evaluation_seconds=sum(e["processing_seconds"] for e in events),
        target_support={
            name: sum(event[name] for event in events)
            for name in (
                "scoped_target_edges",
                "target_edges_without_target_triplet",
                "unprotected_target_edges_without_target_triplet",
            )
        },
    )
    (args.evaluation / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.evaluation / "METHODOLOGY.md").write_text(
        Path(__file__).with_name("README.md").read_text()
    )
    table = []
    retention_key = (
        "scoped_target_retention" if config["scope"] == "pixel" else "target_retention"
    )
    for name, points in summary.items():
        for nominal, point in zip(config["retentions"], points):
            row = dict(
                scope=config["scope"],
                method=name,
                nominal_retention_percent=100 * nominal,
            )
            for label, key in (
                ("measured_retention", retention_key),
                ("graph_reduction", "graph_reduction"),
                ("scoped_graph_reduction", "scoped_graph_reduction"),
                ("target_efficiency", "target_efficiency"),
                ("all_truth_retention", "true_retention"),
                ("component_preservation", "component_preservation"),
            ):
                metric = point[key]
                for suffix, value in zip(
                    ("percent", "lower95_percent", "upper95_percent"),
                    [metric["value"]] + metric["interval95"],
                ):
                    row[f"{label}_{suffix}"] = None if value is None else 100 * value
            table.append(row)
    with (args.evaluation / "all_methods.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    from .plots import tradeoffs

    tradeoffs(result, args.evaluation)
    lines = [
        "# Frozen-map extra-cut study",
        "",
        f"Scope: {config['scope']}. Test events: {len(events)}. The existing 80k meanrms4 map is frozen.",
        "",
        "Thresholds were fixed using 200 separate calibration events. Percentages below are measured test results;",
        "nominal retention is a calibration target, not a guarantee on test events.",
        "",
        "![Classifier comparisons](classifiers.png)",
        "",
        "![Extra-cut comparisons](cuts.png)",
        "",
        "Markers show separate seeds for classifiers; error bars show 95% event-bootstrap intervals.",
        "[All methods and all four operating points, including one-sided cuts](all_methods.csv).",
        "",
        "## Primary comparison at 99.9% nominal retention",
        "",
        "| Method | Nominal retention | Actual target retention | Graph reduction (95% event bootstrap) | Target efficiency |",
        "|---|---:|---:|---:|---:|",
    ]
    primary = {
        "geometry_42",
        "linear_42",
        "existing_42",
        "augmented_42",
        "doublet_dr_window",
        "doublet_joint",
        "triplet_d0_window",
        "triplet_curvature_window",
        "triplet_delta_curvature_window",
        "triplet_z_residual_window",
        "triplet_joint",
        "new_joint",
    }
    baseline = next(iter(summary.values()))[0]
    counts = baseline["counts"]
    lines[3:3] = [
        f"Training: 2,000 events; model validation: 200; threshold calibration: 200; final test: {len(events)}.",
        "The 2,000 events train only the additional windows/classifiers; the original map retains its 80,000-event training.",
        "Target truth: primary non-electron particles with pT >= 1 GeV, >=3 hits, production radius 0–260 mm, |d0| <= 2 mm, |z0| <= 150 mm and |eta| <= 3. Efficiencies count truth edges, not reconstructed tracks.",
        "[Methodology, feature definitions and remaining questions](METHODOLOGY.md).",
        "",
        f"Baseline: {counts['baseline_edges']:,} graph edges, {counts['target_baseline']:,}/{counts['target_total']:,} target truth edges "
        f"({100*baseline['baseline_target_efficiency']['value']:.4f}%), and "
        f"{counts['true_baseline']:,}/{counts['true_total']:,} all-truth edges "
        f"({100*baseline['baseline_true_efficiency']['value']:.4f}%).",
        "Graph reduction always uses the complete graph denominator. Actual retention uses pixel target edges in pixel scope, all target edges in full scope.",
        "",
    ]
    for name, points in summary.items():
        if name not in primary:
            continue
        for retention, point in zip(config["retentions"][1:2], points[1:2]):
            reduction = point["graph_reduction"]
            low, high = reduction["interval95"]
            retention_key = (
                "scoped_target_retention"
                if config["scope"] == "pixel"
                else "target_retention"
            )
            lines.append(
                f"| {name} | {100*retention:.3f}% | {100*point[retention_key]['value']:.4f}% | "
                f"{100*reduction['value']:.3f}% [{100*low:.3f}, {100*high:.3f}] | "
                f"{100*point['target_efficiency']['value']:.4f}% |"
            )
    lines += [
        "",
        "## Classifier seed variation at 99.9% nominal retention",
        "",
        "| Inputs | Graph reduction range across seeds | Actual target retention range |",
        "|---|---:|---:|",
    ]
    retention_key = (
        "scoped_target_retention" if config["scope"] == "pixel" else "target_retention"
    )
    for family in ("geometry", "linear", "existing", "augmented"):
        points = [
            values[1]
            for name, values in summary.items()
            if name.rsplit("_", 1)[0] == family
        ]
        reductions = [100 * p["graph_reduction"]["value"] for p in points]
        retentions = [100 * p[retention_key]["value"] for p in points]
        lines.append(
            f"| {family} | {min(reductions):.3f}–{max(reductions):.3f}% | {min(retentions):.4f}–{max(retentions):.4f}% |"
        )
    lines += [
        "",
        "## Regional and connectivity checks",
        "",
        "Seed 42, at 99.9% nominal retention. Regional rows count edges whose two hits both belong to the named region; mixed-region edges are excluded from those rows.",
        "",
        "| Method | Pixel retention | Short-strip retention | Long-strip retention | Barrel retention | Endcap retention | Largest target component preserved |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in (
        "doublet_dr_window",
        "triplet_d0_window",
        "existing_42",
        "augmented_42",
    ):
        point = summary[name][1]
        regions = [
            point["bins"][region][0]["retention"]["value"]
            for region in ("pixel", "shortstrip", "longstrip", "barrel", "endcap")
        ]
        cells = ["—" if value is None else f"{100*value:.4f}%" for value in regions]
        cells.append(f"{100*point['component_preservation']['value']:.4f}%")
        lines.append("| " + " | ".join([name] + cells) + " |")
    lines += [
        "",
        "| Method | Pixel edge reduction | Short-strip edge reduction | Long-strip edge reduction | Barrel edge reduction | Endcap edge reduction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in (
        "doublet_dr_window",
        "triplet_d0_window",
        "existing_42",
        "augmented_42",
    ):
        point = summary[name][1]
        values = [
            point["bins"][region][0]["graph_reduction"]["value"]
            for region in ("pixel", "shortstrip", "longstrip", "barrel", "endcap")
        ]
        cells = ["—" if value is None else f"{100*value:.3f}%" for value in values]
        lines.append("| " + " | ".join([name] + cells) + " |")
    lines += [
        "",
        "| Method | All-truth retention | All-truth absolute efficiency | Target edges lost | Target particles with >=3 connected hits (baseline → cut) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (
        "doublet_dr_window",
        "triplet_d0_window",
        "existing_42",
        "augmented_42",
    ):
        point = summary[name][1]
        counts = point["counts"]
        lines.append(
            f"| {name} | {100*point['true_retention']['value']:.4f}% | "
            f"{100*point['true_efficiency']['value']:.4f}% | "
            f"{counts['target_baseline']-counts['target_kept']:,} | "
            f"{100*point['baseline_connected3_fraction']['value']:.4f}% → "
            f"{100*point['connected3_fraction']['value']:.4f}% |"
        )
    lines += [
        "",
        "## Kinematic checks at 99.9% nominal retention",
        "",
        "Seed 42. A global retention target does not impose the same retention in every kinematic bin. These rows count all target truth edges, including edges outside the cut scope in the pixel study. Binwise 95% intervals are in `summary.json`.",
        "",
        "| Truth bin | Baseline target edges | Delta-r window | Triplet d0 window | Existing-input network | Augmented network |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    kinematic_methods = (
        "doublet_dr_window",
        "triplet_d0_window",
        "existing_42",
        "augmented_42",
    )
    for variable in ("d0", "pt"):
        bins = summary["augmented_42"][1]["bins"][variable]
        for index, item in enumerate(bins):
            values = [
                summary[name][1]["bins"][variable][index]["retention"]["value"]
                for name in kinematic_methods
            ]
            cells = ["—" if value is None else f"{100*value:.4f}%" for value in values]
            lines.append(
                "| "
                + " | ".join(
                    [f"{variable} {item['label']}", f"{item['baseline']:,}"] + cells
                )
                + " |"
            )
    lines += [
        "",
        "## Training coverage and numerical validity",
        "",
        "Counts below concern evaluated triplets in scope. Class order is fake / target truth / other truth.",
        "",
        f"Triplets with at least one invalid physics coordinate: {result['invalid_physics']}.",
        "",
        "| Window source | Fake triplets | Target truth triplets | Other truth triplets |",
        "|---|---:|---:|---:|",
    ]
    for level, row in zip(
        ("Module", "Layer fallback", "Volume fallback", "Uncut"),
        result["triplet_fallback"],
    ):
        lines.append(
            "| " + " | ".join([level] + [f"{value:,}" for value in row]) + " |"
        )
    support = result["target_support"]
    lines += [
        "",
        f"Of {support['scoped_target_edges']:,} baseline target edges in scope, "
        f"{support['target_edges_without_target_triplet']:,} have no accepted genuine target triplet. "
        f"{support['unprotected_target_edges_without_target_triplet']:,} also lack an out-of-scope triplet that would protect them from these cuts.",
        "Such edges cannot be preserved solely by keeping positive training triplets. This diagnoses a mismatch between triplet classification and graph-edge retention; it does not imply an unavoidable edge loss.",
    ]
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "- Compare measured efficiency as well as graph reduction; the same nominal target need not give identical test efficiency.",
        "- Compare the existing-input network with the geometry-only and linear controls. Further gains show exploitable structure in the existing inputs, which can include tighter boundaries or correlations; they do not establish that a geometric coordinate is missing.",
        "- Augmented-input gains measure the incremental utility of the four physics coordinates and validity flags, conditional on these models and training statistics. Their individual contributions are not isolated by this combined ablation.",
        "- Existing-input models use map-normalized coordinates and volume/layer context. Augmented gains do not prove mathematical independence from all raw existing variables plus exact module geometry; they can also reflect a more learnable representation.",
        "- These results are measurements for learned cuts, not upper bounds. Sparse groups fall back from module to layer to volume, then remain uncut.",
        "- The classifier minimizes balanced triplet classification loss using a 0.5% fake sample. Hard-negative mining, losses aimed specifically at the high-efficiency tail, and training on the edge-support union remain untested.",
        "- Longer training and larger networks remain untested. Fits reaching the 30-epoch limit need not have converged; these models do not establish a performance ceiling.",
        "- Individual reductions are not additive. Joint methods evaluate simultaneous cuts through the complete triplet-support union.",
        "- Joint window methods share one calibrated width. Adding weak variables can force looser windows and reduce rejection at fixed nominal retention; these are not optimized combinations.",
        "- Strip endpoint corners are descriptors, not a joint feasible-position fit along all three strips. The latter remains unstudied.",
        "- The circle variables assume point measurements and approximately uniform axial field; material and measurement uncertainty are not explicitly fitted.",
        "- Event bootstrap intervals describe this sample. Zero observed losses cannot establish zero population loss, especially at 99.99% retention.",
        "- The intervals resample final-test events only, conditional on fitted models and calibrated thresholds. Training/calibration-split variability is not included.",
        "- This evaluates final graph edges and truth connectivity. GNN quality, reconstructed tracks, and integrated CUDA runtime remain unmeasured.",
        "",
        "Full counts, regional/kinematic efficiencies, other-truth retention, connectivity, seed-specific results, invalid geometry,",
        "fallback coverage and timing are in `summary.json`. Thresholds and per-event results accompany this report.",
        "",
    ]
    (args.evaluation / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
