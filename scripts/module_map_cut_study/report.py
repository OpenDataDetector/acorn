"""Generate an event-bootstrap report from completed, independently calibrated tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import bootstrap_ratio
from .manifest import sha256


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
                retention=bootstrap_ratio(data["kept"][:, i], data["baseline"][:, i]),
                efficiency=bootstrap_ratio(data["kept"][:, i], data["total"][:, i]),
                baseline=int(data["baseline"][:, i].sum()),
                kept=int(data["kept"][:, i].sum()),
                total=int(data["total"][:, i].sum()),
            )
            for i in range(data["kept"].shape[1])
        ]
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
        evaluation_seconds=sum(e["processing_seconds"] for e in events),
    )
    (args.evaluation / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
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
        "## Interpretation and limits",
        "",
        "- Compare measured efficiency as well as graph reduction; the same nominal target need not give identical test efficiency.",
        "- Existing-input MLP gains demonstrate useful joint decision boundaries or correlations. They do not establish that an additional geometric coordinate is missing.",
        "- Augmented-input gains isolate the incremental utility of the four physics coordinates, conditional on these models and training statistics.",
        "- These results are measurements for learned cuts, not upper bounds. Sparse groups fall back from module to layer to volume, then remain uncut.",
        "- Individual reductions are not additive. Joint methods evaluate simultaneous cuts through the complete triplet-support union.",
        "- Strip endpoint corners are descriptors, not a joint feasible-position fit along all three strips. The latter remains unstudied.",
        "- The circle variables assume point measurements and approximately uniform axial field; material and measurement uncertainty are not explicitly fitted.",
        "- Event bootstrap intervals describe this sample. Zero observed losses cannot establish zero population loss, especially at 99.99% retention.",
        "- This evaluates final graph edges and truth connectivity. GNN quality, reconstructed tracks, and integrated CUDA runtime remain unmeasured.",
        "",
        "Full counts, regional/kinematic efficiencies, other-truth retention, connectivity, seed-specific results, invalid geometry,",
        "fallback coverage and timing are in `summary.json`. Thresholds and per-event results accompany this report.",
        "",
    ]
    (args.evaluation / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
