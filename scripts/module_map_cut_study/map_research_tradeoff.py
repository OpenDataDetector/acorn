"""Publish a fixed-100-event module-map frontier; accept only complete batches."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import html
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atlasify import atlasify
import numpy as np

ROOT = Path("agent_doc/module_map_research_20261001")
ORIGINAL = Path("agent_doc/module_map_extra_cuts/study_20260928/native_80k_20260929")


def collect():
    ids = json.loads((ORIGINAL / "comparison.json").read_text())["ids"][:100]
    points, included, pending = {}, [], []

    def batch(folder, aliases=None, prefix="", config=None, historical=False):
        paths = [folder / "events" / f"{i}.json" for i in ids]
        if not all(p.exists() for p in paths):
            pending.append(
                dict(folder=str(folder), completed=sum(p.exists() for p in paths))
            )
            return
        if not historical and not (folder / "complete.json").exists():
            pending.append(
                dict(folder=str(folder), completed=100, awaiting_completion=True)
            )
            return
        rows = [json.loads(p.read_text()) for p in paths]
        assert [r["event"] for r in rows] == ids
        choices = config.get("methods", {}) if config else {}
        names = aliases or {n: prefix + n for n in rows[0]["methods"]}
        for original_name, name in names.items():
            values = np.array(
                [
                    [
                        r["methods"][original_name][k]
                        for k in ("edges", "target_kept", "target_total")
                    ]
                    for r in rows
                ],
                dtype=np.int64,
            )
            if name in points:
                assert points[name]["event_counts"] == values.tolist(), (name, folder)
                continue
            recipe = None
            if original_name in choices:
                recipe = [
                    config["option_names"][i] if i >= 0 else "off"
                    for i in choices[original_name]
                ]
            points[name] = dict(
                name=name,
                source=str(folder),
                mean_edges=float(values[:, 0].mean()),
                efficiency=100 * float(values[:, 1].sum() / values[:, 2].sum()),
                event_counts=values.tolist(),
                recipe=recipe,
            )
        included.append(str(folder))

    batch(
        ORIGINAL / "evaluation",
        {
            "old_rms4": "old_rms4",
            "minmax": "uminmax",
            "rms2": "historical_u2",
            "rms3": "historical_u3",
            "rms4": "u4",
        },
        historical=True,
    )
    batch(
        ORIGINAL / "combinations_rms4",
        {str(i): f"u4_newmask{i}" for i in range(16)},
        historical=True,
    )
    for n, folder in [
        (3, Path("agent_doc/odd_symmetry_rms3_recovered_20261001")),
        (4, Path("agent_doc/odd_symmetry_20260930")),
    ]:
        aliases = {
            m: f"{m}{n}"
            for m in (
                "rotation",
                "reflection",
                "combined",
                "rotation_expanded",
                "reflection_expanded",
                "combined_expanded",
            )
        }
        batch(folder / "evaluation", aliases, historical=True)
    for run, folder in [
        (ROOT, ROOT / "sweep100"),
        (ROOT / "refinement", ROOT / "refinement/sweep100"),
        (ROOT / "old_only", ROOT / "old_only"),
    ]:
        cfgpath = run / "study.json"
        if cfgpath.exists():
            batch(folder, config=json.loads(cfgpath.read_text()))
    base = points["old_rms4"]
    for p in points.values():
        p["edge_reduction_percent"] = 100 * (1 - p["mean_edges"] / base["mean_edges"])
        p["efficiency_change_pp"] = p["efficiency"] - base["efficiency"]
        p["pareto"] = not any(
            q["efficiency"] >= p["efficiency"]
            and q["mean_edges"] <= p["mean_edges"]
            and (q["efficiency"] > p["efficiency"] or q["mean_edges"] < p["mean_edges"])
            for q in points.values()
        )
    result = dict(
        ids=ids,
        events=100,
        included=included,
        pending=pending,
        points=list(points.values()),
        reference="old_rms4",
        sample="Fixed tuning validation sample, not independent confirmation",
    )
    decision = ROOT / "selection_decision.json"
    if decision.exists():
        selected = json.loads(decision.read_text())
        assert selected["tuning_ids"] == ids
        result["selected_operating_points"] = selected["selections"]
    return result


def category(name):
    if name == "old_rms4":
        return "Original old cuts, unpooled 4RMS"
    if name.startswith("old_"):
        return "Legacy ten-cut pooling / RMS scan"
    if name.startswith("u4_newmask"):
        return "New-cut subsets, unpooled 4RMS"
    if name.startswith(("rotation", "reflection", "combined")) or name in {
        f"{p}{n}" for p in "rfc" for n in ("2", "25", "3", "35", "4")
    }:
        return "Uniform symmetry pooling"
    if name.startswith("historical_u") or name in (
        "u2",
        "u25",
        "u3",
        "u35",
        "u4",
        "u425",
        "u45",
        "u5",
        "u6",
        "u7",
        "u8",
        "u9",
        "u10",
        "u12",
        "uminmax",
    ):
        return "Uniform unpooled cuts"
    if "cap" in name:
        return "Capped pooling"
    if name.startswith(
        ("grid_", "lowgrid_", "lowpool_", "selective_", "gentle_reference")
    ):
        return "Mixed cut-family rules"
    return "Cut / estimator ablations"


def render(data, output):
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
    styles = {
        "Legacy ten-cut pooling / RMS scan": ("#CC79A7", "v", 40),
        "Uniform unpooled cuts": ("#0072B2", "o", 48),
        "Uniform symmetry pooling": ("#E69F00", "s", 40),
        "New-cut subsets, unpooled 4RMS": ("#009E73", "^", 36),
        "Mixed cut-family rules": ("#56B4E9", "o", 20),
        "Capped pooling": ("#D55E00", "D", 28),
        "Cut / estimator ablations": ("#999999", ".", 22),
        "Original old cuts, unpooled 4RMS": ("black", "*", 180),
    }
    for suffix, lower, upper in [("", 99.0, 100.0), ("_high_efficiency", 99.60, 99.80)]:
        fig, ax = plt.subplots(figsize=(10, 6.5))
        hover_groups = {}
        for group_id, (label, (color, marker, size)) in enumerate(styles.items()):
            group = [
                p
                for p in data["points"]
                if category(p["name"]) == label and lower <= p["efficiency"] <= upper
            ]
            if group:
                artist = ax.scatter(
                    [p["mean_edges"] / 1e6 for p in group],
                    [p["efficiency"] for p in group],
                    c=color,
                    marker=marker,
                    s=size,
                    alpha=0.85,
                    label=label,
                    zorder=5 if marker == "*" else 3,
                )
                gid = f"study_points_{group_id}"
                artist.set_gid(gid)
                hover_groups[gid] = group
        frontier = sorted(
            [
                p
                for p in data["points"]
                if p["pareto"] and lower <= p["efficiency"] <= upper
            ],
            key=lambda p: p["mean_edges"],
        )
        ax.scatter(
            [p["mean_edges"] / 1e6 for p in frontier],
            [p["efficiency"] for p in frontier],
            facecolors="none",
            edgecolors="black",
            s=80,
            linewidth=0.8,
            label="Best observed tradeoff",
            zorder=4,
        )
        if not suffix:
            for p in data["points"]:
                if p["name"] in ("historical_u3", "u4", "uminmax"):
                    ax.annotate(
                        {"historical_u3": "3RMS", "u4": "4RMS", "uminmax": "min/max"}[
                            p["name"]
                        ],
                        (p["mean_edges"] / 1e6, p["efficiency"]),
                        xytext=(6, -13),
                        textcoords="offset points",
                        fontsize=9,
                    )
        ax.set_xlabel(r"Mean graph edges [$10^6$]")
        ax.set_ylabel("Target-edge efficiency [%]")
        ax.set_ylim(lower, upper)
        atlasify(
            "Internal",
            subtext="ODD · 100 fixed validation events",
            axes=ax,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
        )
        ax.set_ylim(lower, upper)
        ax.grid(alpha=0.16)
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            fig.savefig(output / f"efficiency_graph_size{suffix}.{ext}", dpi=180)
        plt.close(fig)
        svg = output / f"efficiency_graph_size{suffix}.svg"
        tree = ET.parse(svg)
        ns = "{http://www.w3.org/2000/svg}"
        for node in tree.iter():
            group = hover_groups.get(node.attrib.get("id"))
            if group is not None:
                uses = list(node.iter(ns + "use"))
                assert len(uses) == len(group)
                for use, point in zip(uses, group):
                    title = ET.SubElement(use, ns + "title")
                    title.text = f"{point['name']}: {point['efficiency']:.6f}%, {point['mean_edges']:,.0f} edges/event; {point['edge_reduction_percent']:+.2f}% edge reduction vs original"
        ET.register_namespace("", ns[1:-1])
        tree.write(svg, encoding="unicode")


def render_selected(data, output):
    if not data.get("selected_operating_points"):
        return
    points = {p["name"]: p for p in data["points"]}
    fig, ax = plt.subplots(figsize=(10, 6.5))
    groups = [
        (
            [p["method"] for p in data["selected_operating_points"]],
            "Selected operating points",
            "#D55E00",
            "o",
            65,
        ),
        (
            ["historical_u3", "u4", "uminmax"],
            "All fourteen cuts, unpooled",
            "#0072B2",
            "^",
            65,
        ),
        (
            ["u4_newmask10"],
            "Old cuts + curvature / longitudinal, 4RMS",
            "#009E73",
            "D",
            75,
        ),
        (["u4_newmask0"], "Rebuilt old cuts only, unpooled 4RMS", "#777777", "s", 65),
        (["old_rms4"], "Original old cuts, unpooled 4RMS", "black", "*", 180),
    ]
    old_summary = ROOT / "old_only/summary.json"
    if old_summary.exists():
        old = json.loads(old_summary.read_text())
        assert old["ids"] == data["ids"]
        names = list(dict.fromkeys(p["method"] for p in old["selections"]))
        if all(n in points for n in names):
            groups.insert(
                1, (names, "Legacy ten-cut selected points", "#CC79A7", "v", 65)
            )
    for names, label, color, marker, size in groups:
        rows = [points[n] for n in names]
        ax.scatter(
            [r["mean_edges"] / 1e6 for r in rows],
            [r["efficiency"] for r in rows],
            c=color,
            marker=marker,
            s=size,
            label=label,
        )
    for name, label in [
        ("historical_u3", "3RMS"),
        ("u4", "4RMS"),
        ("uminmax", "min/max"),
    ]:
        r = points[name]
        ax.annotate(
            label,
            (r["mean_edges"] / 1e6, r["efficiency"]),
            xytext=(7, -14),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel(r"Mean graph edges [$10^6$]")
    ax.set_ylabel("Target-edge efficiency [%]")
    ax.set_ylim(99, 100)
    atlasify(
        "Internal",
        subtext="ODD · 100 fixed validation events",
        axes=ax,
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
    )
    ax.set_ylim(99, 100)
    ax.grid(alpha=0.16)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"efficiency_graph_size_selected.{ext}", dpi=180)
    plt.close(fig)


def publish(destination):
    data = collect()
    data["plot_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(
        json.dumps(
            {k: v for k, v in data.items() if k != "pending"}, sort_keys=True
        ).encode()
    ).hexdigest()
    state = destination / "module_map_tradeoff_latest.json"
    if (
        state.exists()
        and json.loads(state.read_text()).get("fingerprint") == fingerprint
    ):
        return False
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    local = ROOT / "published" / stamp
    local.mkdir(parents=True)
    data.update(
        fingerprint=fingerprint,
        updated_utc=stamp,
        plot_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    render(data, local)
    render_selected(data, local)
    (local / "data.json").write_text(json.dumps(data, indent=2))
    out = io.StringIO()
    writer = csv.DictWriter(
        out,
        fieldnames=[
            "name",
            "efficiency",
            "mean_edges",
            "edge_reduction_percent",
            "efficiency_change_pp",
            "pareto",
            "source",
            "recipe",
        ],
    )
    writer.writeheader()
    for p in data["points"]:
        writer.writerow({k: p[k] for k in writer.fieldnames})
    (local / "points.csv").write_text(out.getvalue())
    (local / "README.txt").write_text(
        "Fixed 100-event tuning sample. Only complete configurations are shown. Efficiency counts selected truth edges, not reconstructed tracks. Reference: original old-cuts-only unpooled 4RMS map. Black outlines mark nondominated tested points; no interpolation. All points, event IDs, recipes and source directories are in the JSON/CSV. Partial runs are excluded.\n"
    )
    svg = (local / "efficiency_graph_size.svg").read_text()
    selected_section = ""
    if data.get("selected_operating_points"):
        selected_rows = "".join(
            f"<tr><td>{p['threshold']:.2f}</td><td>{html.escape(p['method'])}</td><td>{p['efficiency']:.6f}</td><td>{p['mean_edges']:,.0f}</td><td>{p['edge_reduction_percent']:+.2f}</td></tr>"
            for p in data["selected_operating_points"]
        )
        selected_section = f'<h2>Selected operating points</h2><p><a href="module_map_tradeoff_latest_selected.pdf">Selected-point PDF</a> · <a href="module_map_tradeoff_latest_selected.png">PNG</a></p><img style="width:100%" src="module_map_tradeoff_latest_selected.png"><table><thead><tr><th>Nominal threshold [%]</th><th>Configuration</th><th>Measured efficiency [%]</th><th>Edges/event</th><th>Edge reduction [%]</th></tr></thead><tbody>{selected_rows}</tbody></table><h2>Full scan</h2>'
    table = "".join(
        f"<tr><td>{html.escape(p['name'])}</td><td>{p['efficiency']:.6f}</td><td>{p['mean_edges']:,.0f}</td><td>{p['edge_reduction_percent']:+.2f}</td><td>{html.escape(', '.join(p['recipe'] or []))}</td></tr>"
        for p in sorted(data["points"], key=lambda p: p["mean_edges"])
    )
    page = f"""<!doctype html><meta charset="utf-8"><title>Module-map study: 100 events</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:30px auto;padding:0 20px}}svg{{width:100%;height:auto}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:6px;border-bottom:1px solid #ddd;text-align:left}}input{{padding:8px;width:95%}}</style>
<h1>Efficiency versus graph size</h1><p>100 fixed validation events. Updated {stamp} UTC. Tuning results; independent confirmation remains separate. Only complete 100-event configurations enter this plot.</p>
<p>Reference: original old-cuts-only unpooled 4RMS map. Hover over a point in the full scan for its configuration and values. Black outlines identify nondominated tested points.</p>
<p><a href="module_map_tradeoff_latest.pdf">PDF</a> · <a href="module_map_tradeoff_latest.png">PNG</a> · <a href="module_map_tradeoff_latest.svg">SVG</a> · <a href="module_map_tradeoff_latest_points.csv">CSV</a> · <a href="module_map_tradeoff_latest.json">Full data</a> · <a href="module_map_tradeoff_latest_high_efficiency.pdf">High-efficiency zoom</a></p>
{selected_section}{svg}<h2>Configurations</h2><p>Recipe order: z0_12, dphi_12, phiSlope_12, deta_12, z0_23, dphi_23, phiSlope_23, deta_23, diff_dydx, diff_dzdr, circle_d0, curvature, delta_curvature, z_residual. u/r/f/c denote unpooled/rotation/reflection/combined; minmax denotes observed extrema; off disables a cut. For fractional multiplier codes and caps, consult the source study.json listed in the full data.</p>
<input placeholder="Filter configurations" oninput="for(const r of document.querySelectorAll('tbody tr'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())">
<table><thead><tr><th>Configuration</th><th>Efficiency [%]</th><th>Edges/event</th><th>Edge reduction [%]</th><th>Recipe</th></tr></thead><tbody>{table}</tbody></table>"""
    (local / "index.html").write_text(page)
    destination.mkdir(parents=True, exist_ok=True)
    # Publish the fingerprint last, so a failed update is retried in full.
    for path in sorted(local.iterdir(), key=lambda p: p.name == "data.json"):
        target = destination / f"module_map_tradeoff_{stamp}_{path.name}"
        shutil.copyfile(path, target)
        if path.name == "data.json":
            latest = state
        elif path.name == "index.html":
            latest = destination / "index.html"
        elif path.name.startswith("efficiency_graph_size"):
            latest = destination / path.name.replace(
                "efficiency_graph_size", "module_map_tradeoff_latest"
            )
        else:
            latest = destination / f"module_map_tradeoff_latest_{path.name}"
        tmp = latest.with_name(latest.name + f".{os.getpid()}.tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, latest)
    print(
        json.dumps(
            dict(
                updated_utc=stamp,
                points=len(data["points"]),
                destination=str(destination),
                included=data["included"],
                pending=data["pending"],
            )
        ),
        flush=True,
    )
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--destination",
        type=Path,
        default=Path("~/slides/colliderml_gnn/mm_study_100ev").expanduser(),
    )
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    while True:
        publish(a.destination)
        if not a.watch:
            break
        if all(
            (x / "complete.json").exists()
            for x in (ROOT / "sweep100", ROOT / "refinement/sweep100")
        ):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
