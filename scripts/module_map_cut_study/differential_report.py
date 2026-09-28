"""Tabulate regional rejection and kinematic retention from saved study summaries."""

import argparse
import csv
import json
from pathlib import Path

REGIONS = ["pixel", "shortstrip", "longstrip", "barrel", "endcap"]
KINEMATICS = ["eta", "pt", "d0", "z0"]


def percent(value):
    return "n/a" if value is None else f"{100 * value:.3f}"


def generate(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    scope = summary["config"]["scope"]
    rows = []
    for method, points in summary["metrics"].items():
        for nominal, point in zip(summary["config"]["retentions"], points):
            for variable, bins in point["bins"].items():
                for entry in bins:
                    row = dict(
                        method=method,
                        nominal_retention=nominal,
                        variable=variable,
                        bin=entry["label"],
                        baseline_target_edges=entry["baseline"],
                        kept_target_edges=entry["kept"],
                        lost_target_edges=entry["baseline"] - entry["kept"],
                        total_target_edges=entry["total"],
                    )
                    for metric in (
                        "retention",
                        "efficiency",
                        "graph_reduction",
                        "fake_reduction",
                    ):
                        value = entry.get(metric)
                        row[metric] = value["value"] if value else None
                        for suffix, index in (("low95", 0), ("high95", 1)):
                            row[metric + "_" + suffix] = (
                                value["interval95"][index] if value else None
                            )
                    row.update(entry.get("graph_counts", {}))
                    rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "all_bins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    for index, nominal in enumerate(summary["config"]["retentions"]):
        lines = [
            f"# Differential cut performance: {scope}, nominal retention {100 * nominal:g}%",
            "",
            f"{summary['events']:,} events. Each method uses its own threshold calibrated "
            "at the same global target-edge retention. Thresholds are not recalibrated per bin.",
            "",
            "The operating point is nominal: calibration ties can retain more targets, "
            "and measured test retention can differ. Compare the achieved retention too.",
            "",
            "Target: primary non-electrons, pT >= 1 GeV, >= 3 hits, production radius 0–260 mm, "
            "|d0| <= 2 mm, |z0| <= 150 mm, |eta| <= 3. Retention is relative to the "
            "baseline graph; absolute efficiency is also available in the CSV.",
            "",
            "Region entries require both edge endpoints in that region. Pixel/short-strip/"
            "long-strip omit transition edges; barrel/endcap omit crossing edges. These are "
            "marginal projections, not a joint detector-region x eta x pT study.",
            "",
            "Kinematic bins measure target truth-edge retention. Fake edges have no unique "
            "truth pT or eta, so no fake-edge rejection versus truth kinematics is inferred.",
            "",
            "All percentages below. CSV includes counts and 95% event-bootstrap intervals "
            "for every bin and all operating points. Sparse bins and very small losses need "
            "caution: an empirical bootstrap cannot estimate unobserved rare failures.",
            "",
        ]
        if summary["config"].get("exploratory"):
            lines.extend(
                [
                    "Exploratory architecture benchmark using previously inspected events; "
                    "this is not a fresh independent final test.",
                    "",
                ]
            )
        if scope == "pixel":
            lines.extend(
                [
                    "Only all-pixel triplets are filtered; other triplets protect their edges. "
                    "Calibration targets pixel edges. Strip retention of 100% is by construction, "
                    "not evidence that the cuts are equally good on strips.",
                    "",
                    "The eta/pT/d0/z0 bins below count full-detector target edges, including "
                    "protected strip edges. They are not pixel-only kinematic curves.",
                    "",
                ]
            )
        lines.extend(
            [
                "## Graph reduction by detector region",
                "",
                "| Method | Whole graph | Pixel | Short strip | Long strip | Barrel | Endcap |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, points in summary["metrics"].items():
            p = points[index]
            vals = [p["graph_reduction"]["value"]] + [
                p["bins"][r][0]["graph_reduction"]["value"] for r in REGIONS
            ]
            lines.append(f"| {name} | " + " | ".join(map(percent, vals)) + " |")
        lines.extend(
            [
                "",
                "## Target-edge retention by detector region",
                "",
                "| Method | Whole graph | Pixel | Short strip | Long strip | Barrel | Endcap |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, points in summary["metrics"].items():
            p = points[index]
            vals = [p["target_retention"]["value"]] + [
                p["bins"][r][0]["retention"]["value"] for r in REGIONS
            ]
            lines.append(f"| {name} | " + " | ".join(map(percent, vals)) + " |")
        first = next(iter(summary["metrics"].values()))[index]
        for variable in KINEMATICS:
            entries = first["bins"][variable]
            lines.extend(
                [
                    "",
                    f"## Target-edge retention versus {variable}",
                    "",
                    "| Method | " + " | ".join(e["label"] for e in entries) + " |",
                    "|---|" + "---:|" * len(entries),
                    "| Baseline target edges | "
                    + " | ".join(f"{e['baseline']:,}" for e in entries)
                    + " |",
                ]
            )
            for name, points in summary["metrics"].items():
                vals = [
                    e["retention"]["value"] for e in points[index]["bins"][variable]
                ]
                lines.append(f"| {name} | " + " | ".join(map(percent, vals)) + " |")
        (output / f"retention_{nominal:g}.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate(json.loads(args.summary.read_text()), args.output)


if __name__ == "__main__":
    main()
