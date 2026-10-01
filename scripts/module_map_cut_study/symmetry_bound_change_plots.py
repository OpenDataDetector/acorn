"""Render saved endpoint-change histograms and an offline figure browser."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter
import numpy as np
from atlasify import atlasify

COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#777777")
LABELS = (
    "min/max → min/max",
    "min/max → RMS",
    "RMS → min/max",
    "RMS → RMS",
    "Tie involved",
)
STYLES = ("-", "-", "-", "-", "--")
VIEWS = ("all_rows", "all_occurrences", "count_ge_100_rows", "count_ge_100_occurrences")
VIEW_NAMES = (
    "All connections · equal rows",
    "All connections · original occurrences",
    "Original feature count ≥100 · equal rows",
    "Original feature count ≥100 · original occurrences",
)
MODES = ("rotation", "reflection", "combined")


def unit(feature):
    if feature.startswith("z0") or feature in ("circle_d0", "z_residual"):
        return "mm"
    if feature.startswith("phiSlope"):
        return r"rad mm$^{-1}$"
    if feature.startswith("dphi"):
        return "rad"
    if "curvature" in feature:
        return r"mm$^{-1}$"
    return "1"


def plot(task):
    output, feature, n, mode, view, entry = task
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
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    fig.subplots_adjust(
        top=0.83, bottom=0.08, left=0.085, right=0.975, hspace=0.47, wspace=0.16
    )
    fig.suptitle(
        f"{feature} · {mode} · {n}RMS\n{VIEW_NAMES[VIEWS.index(view)]}",
        y=0.985,
        fontsize=15,
    )
    fig.legend(
        [Line2D([], [], color=c, linestyle=s) for c, s in zip(COLORS, STYLES)],
        LABELS,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        frameon=False,
    )
    for row, scale in enumerate(("physical", "normalized")):
        records = entry["modes"][mode][view][scale]
        nonzero = []
        for side, record in enumerate(records):
            ax = axes[row, side]
            hist = np.asarray(record["hist"]) * (
                100 / record["total"] if record["total"] else 0
            )
            nonzero.extend(hist[hist > 0])
            for values, color, style in zip(hist, COLORS, STYLES):
                ax.stairs(
                    values,
                    entry["edges"][scale],
                    color=color,
                    linestyle=style,
                    linewidth=1.35,
                )
            ax.axvline(0, color="black", linestyle=":", linewidth=0.7)
            ax.set_title(
                ("Lower: unpooled − pooled", "Upper: pooled − unpooled")[side], pad=10
            )
            ax.set_xlabel(
                "Outward displacement ["
                + (unit(feature) if row == 0 else "unpooled RMS")
                + "]"
            )
            ax.set_ylabel(
                (
                    "Original occurrences"
                    if view.endswith("occurrences")
                    else "Connections"
                )
                + " [% / bin]"
                if side == 0
                else ""
            )
            ax.set_xscale("symlog", linthresh=entry["linthresh"][scale])
            ax.set_xlim(entry["edges"][scale][0], entry["edges"][scale][-1])
            ax.grid(alpha=0.15, axis="y")
            atlasify(
                "Internal",
                subtext="ODD · 80,000 training events",
                axes=ax,
                font_size=13,
                label_font_size=11,
                sub_font_size=9,
            )
            first = np.ceil(np.log10(10 * entry["linthresh"][scale]))
            last = np.floor(np.log10(entry["edges"][scale][-1]))
            ticks = (
                (10.0 ** np.unique(np.round(np.linspace(first, last, 3))))
                if first <= last
                else np.array([entry["edges"][scale][-1]])
            )
            ax.set_xticks(np.r_[-ticks[::-1], 0, ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axes[row, 1].sharey(axes[row, 0])
        if nonzero:
            axes[row, 0].set_yscale("log")
            axes[row, 0].set_ylim(max(min(nonzero) * 0.5, 1e-8), max(nonzero) * 15)
        else:
            axes[row, 0].set_ylim(0, 1)
    filename = f"{feature}_{n}_{mode}_{view}.png"
    fig.savefig(Path(output) / "figures" / filename, dpi=120)
    plt.close(fig)
    return filename


def percent(record, key):
    return 100 * record[key] / record["total"] if record["total"] else 0


def report(data, output):
    records = []
    for feature, settings in data["results"].items():
        for n, entry in settings.items():
            for mode, views in entry["modes"].items():
                for view, scales in views.items():
                    for scale, sides in scales.items():
                        for side, r in zip(("lower", "upper"), sides):
                            item = dict(
                                cut=feature,
                                rms=n,
                                pooling=mode,
                                view=view,
                                scale=scale,
                                endpoint=side,
                            )
                            item.update(
                                {
                                    k + "_percent": percent(r, k)
                                    for k in (
                                        "unchanged",
                                        "exact_unchanged",
                                        "widened",
                                        "tightened",
                                        "invalid",
                                        "zero_rms",
                                        "below",
                                        "above",
                                    )
                                }
                            )
                            item["total_weight"] = r["total"]
                            for q, value in zip(
                                data["quantile_probabilities"],
                                r["quantiles"] or [None] * 7,
                            ):
                                item[f"q{q}"] = value
                            records.append(item)
    with (output / "summary.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# Pooled versus unpooled bound changes",
        "",
        "[Browse all figures](index.html). Each figure has lower/upper histograms in physical units and units of the unpooled RMS. Select cut, 3/4RMS, pooling family, population and weighting. Figures are standalone PNG files.",
        "",
        f"Fixed population: {data['rows']:,} original module-triplet connections. No newly inferred connections; no event reconstruction. Actual saved inference bounds are compared, with reconstructed bounds checked against them. Per-feature original counts define weights and the count ≥100 selection; occurrences are neither independent events nor graph-edge weights.",
        "",
        "Positive displacement means widening: lower = unpooled − pooled, upper = pooled − unpooled. Negative displacement means tightening. Activity transitions compare training extrema with mean ± N·RMS; ties use 32 floating-point epsilons of the coordinate scale, consistent with the previous activity audit. The four strict transition types are separate curves; all five transitions involving ties share a grey curve, with the full 3×3 matrix retained below each figure.",
        "",
        "Unchanged endpoints are excluded from curves and reported separately. Unchanged means displacement within 32 epsilons times max(|old bound|, |new bound|, N·unpooled RMS); exact equality is also tabulated. Nonfinite endpoints or missing populations are invalid. Normalized histograms additionally exclude zero unpooled RMS and count these separately.",
        "",
        "Bin contents are percentages of the full selected original population/weight, not normalized to changed entries. Each cut/RMS/scale uses common symmetric-log bins across endpoints, families and views, spanning the 99.5th percentile of absolute changed displacement pooled over the three families and two endpoints (equal rows). The central linear threshold is 0.1 original RMS (or one-fifth of the range if smaller); in physical units it is one-fifth of the median absolute changed displacement. Bin widths are unequal; ordinates show mass per bin, not density. Explicit below/above counts retain all omitted tails. Quantiles use every eligible endpoint including unchanged endpoints and tails, with the selected weights. All histograms pass count/weight conservation including exclusions and tails.",
        "",
        "## Combined pooling: endpoint movement",
        "",
        "Percentages below combine lower and upper endpoints. The last two columns are medians of signed outward displacement / original RMS for lower and upper bounds separately, on the count ≥100 equal-row population. Positive = wider. These are bound changes, not efficiency changes or graph-edge attribution.",
        "",
        "| Cut | N | Widened, all rows [%] | Tightened, all rows [%] | Unchanged, all rows [%] | Invalid, all rows [%] | Widened, count ≥100 [%] | Tightened, count ≥100 [%] | Widened, original occurrences [%] | Median lower / RMS, count ≥100 | Median upper / RMS, count ≥100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (4, 3):
        for feature, settings in data["results"].items():
            views = settings[str(n)]["modes"]["combined"]

            def both(view, key):
                rows = views[view]["physical"]
                total = sum(r["total"] for r in rows)
                return 100 * sum(r[key] for r in rows) / total if total else 0

            medians = [
                r["quantiles"][3] if r["quantiles"] else float("nan")
                for r in views["count_ge_100_rows"]["normalized"]
            ]
            values = [
                both("all_rows", k)
                for k in ("widened", "tightened", "unchanged", "invalid")
            ]
            values += [both("count_ge_100_rows", k) for k in ("widened", "tightened")]
            values += [both("all_occurrences", "widened")]
            lines.append(
                f"| {feature} | {n} | "
                + " | ".join(f"{v:.2f}" for v in values)
                + " | "
                + " | ".join(f"{v:.4f}" for v in medians)
                + " |"
            )
    lines += [
        "",
        "## Limiter transitions on well-populated connections",
        "",
        "Combined 4RMS, original per-feature count ≥100, equal endpoint weighting. Percentages use all selected endpoints. These labels describe active constraints, not convergence or Gaussianity. The final column attributes widened endpoints to their limiter transition, using all displacements including histogram tails.",
        "",
        "| Cut | min/max → min/max [%] | min/max → RMS [%] | RMS → min/max [%] | RMS → RMS [%] | Share of widening from min/max → min/max [%] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for feature, settings in data["results"].items():
        rows = settings["4"]["modes"]["combined"]["count_ge_100_rows"]["physical"]
        total = sum(r["total"] for r in rows)
        matrix = sum(np.asarray(r["transitions"]) for r in rows) * 100 / total
        widened = sum(r["widened"] for r in rows)
        share = (
            100 * sum(r["category_movement"]["widened"][0] for r in rows) / widened
            if widened
            else 0
        )
        values = [*matrix[:2, :2].ravel(), share]
        lines.append(
            "| " + feature + " | " + " | ".join(f"{x:.2f}" for x in values) + " |"
        )
    lines += [
        "",
        "Full endpoint statistics, transition matrices, quantiles and histogram arrays: `changes.json`. Flat endpoint summaries: `summary.csv`. Input SHA256 hashes: `provenance.json`. Plotting code: `scripts/module_map_cut_study/symmetry_bound_change_plots.py`.",
        "",
        "## Limits",
        "",
        "Activity is not a convergence or Gaussianity test. Min/max-to-min/max widening indicates expanded sampled extrema; RMS-to-RMS movement combines shifts in mean and RMS. Changes of limiter require both components to interpret. Very small positive original RMS can produce large normalized displacement; zero RMS is never replaced by an arbitrary denominator. Event-level support attribution and sample-size convergence remain separate studies.",
    ]
    new_cuts = ("circle_d0", "curvature", "delta_curvature", "z_residual")

    def selected(feature, n=4):
        return data["results"][feature][str(n)]["modes"]["combined"][
            "count_ge_100_rows"
        ]

    def movement(feature, key):
        rows = selected(feature)["physical"]
        return 100 * sum(r[key] for r in rows) / sum(r["total"] for r in rows)

    def extrema_share(feature):
        rows = selected(feature)["physical"]
        return (
            100
            * sum(r["category_movement"]["widened"][0] for r in rows)
            / sum(r["widened"] for r in rows)
        )

    widened = [movement(f, "widened") for f in new_cuts]
    tightened = [movement(f, "tightened") for f in new_cuts]
    medians = {
        n: [r["quantiles"][3] for f in new_cuts for r in selected(f, n)["normalized"]]
        for n in (3, 4)
    }
    observations = [
        "## Findings",
        "",
        f"Widening persists on well-populated connections. At combined 4RMS with original feature count ≥100, {min(widened):.1f}–{max(widened):.1f}% of endpoints widen across the four new cuts, while {min(tightened):.1f}–{max(tightened):.1f}% tighten. Pooling is not a uniform expansion.",
        "",
        f"The source of widening differs by cut. On that same population, min/max → min/max accounts for {extrema_share('z0_12'):.1f}% of widened z0_12 endpoints, {extrema_share('curvature'):.1f}% for curvature, {extrema_share('circle_d0'):.1f}% for circle_d0, and {extrema_share('delta_curvature'):.1f}% for delta_curvature. The transition table below separates these mechanisms; expanded extrema alone do not explain every cut.",
        "",
        f"Median signed outward shifts for the four new cuts span {min(medians[4]):.2f}–{max(medians[4]):.2f} original RMS at 4RMS and {min(medians[3]):.2f}–{max(medians[3]):.2f} at 3RMS, considering the lower and upper endpoints separately on the count ≥100 population with positive original RMS. Long tails coexist with these smaller typical changes.",
        "",
        "These observations motivate edge-support attribution for representative extrema-dominated and RMS-dominated changes. They do not establish convergence, Gaussianity, or which bound movements cause the graph-size increase.",
        "",
    ]
    lines[4:4] = observations
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    # Embed only summaries in the browser; the full histograms remain in changes.json.
    browser = {}
    for feature, settings in data["results"].items():
        for n, entry in settings.items():
            for mode, views in entry["modes"].items():
                for view, scales in views.items():
                    browser[f"{feature}_{n}_{mode}_{view}"] = {
                        scale: [
                            {k: v for k, v in r.items() if k != "hist"} for r in rows
                        ]
                        for scale, rows in scales.items()
                    }
    html = """<!doctype html><meta charset="utf-8"><title>Symmetry bound changes</title>
<style>body{font:16px system-ui;margin:24px;max-width:1500px;color:#222}select{font:inherit;margin:6px;padding:6px}img{width:100%;max-width:1300px}table{border-collapse:collapse;margin:16px 0;font-size:14px}td,th{padding:6px 12px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}.tables{display:flex;gap:30px;flex-wrap:wrap}a{color:#075b97}</style>
<h1>Pooled versus unpooled bounds</h1>
<p>Fixed original connections · 80,000 training events · positive displacement = widening. <a href="REPORT.md">Methods and report</a> · <a href="summary.csv">CSV</a> · <a href="changes.json">Histogram data</a></p>
<label>Cut <select id="feature"></select></label><label>RMS <select id="n"><option>4</option><option>3</option></select></label><label>Pooling <select id="mode"><option>combined</option><option>rotation</option><option>reflection</option></select></label><label>View <select id="view"></select></label>
<p>Curves exclude unchanged endpoints. The x axes use symmetric-log scaling with a linear region around zero. Physical and RMS-normalized ranges are shared across pooling families and views. Tails and exclusions are tabulated below; percentages use the full selected population. Occurrence weights and count selections use the original per-feature population.</p>
<a id="download">Open standalone PNG</a><div><img id="figure"></div><div id="account"></div><h2>Endpoint transitions</h2><p>Rows: unpooled limiter. Columns: pooled limiter. Percentages of selected total; invalid cases excluded from these matrices. All five tie-related transitions are grouped in the grey histogram.</p><div class="tables" id="transitions"></div>
<script>const data=DATA;const features=FEATURES;const views=VIEWS;const names=NAMES;
const el=id=>document.getElementById(id);features.forEach(f=>el('feature').add(new Option(f,f)));views.forEach((v,i)=>el('view').add(new Option(names[i],v)));el('feature').value='circle_d0';
function pct(v,total){return total?(100*v/total).toFixed(4):'—'}
function update(){let key=['feature','n','mode','view'].map(x=>el(x).value).join('_');let d=data[key];el('figure').src='figures/'+key+'.png';el('download').href=el('figure').src;
let keys=['unchanged','exact_unchanged','widened','tightened','invalid','zero_rms','below','above'];let t='<table><tr><th>Scale / endpoint</th><th>Total weight</th>'+keys.map(k=>'<th>'+k.replaceAll('_',' ')+' [%]</th>').join('')+'</tr>';
Object.entries(d).forEach(([scale,rows])=>rows.forEach((r,i)=>{t+='<tr><td>'+scale+' / '+['lower','upper'][i]+'</td><td>'+r.total.toLocaleString()+'</td>'+keys.map(k=>'<td>'+pct(r[k],r.total)+'</td>').join('')+'</tr>'}));el('account').innerHTML=t+'</table>';
el('transitions').innerHTML=d.physical.map((r,i)=>'<table><tr><th>'+['Lower','Upper'][i]+'</th><th>min/max</th><th>RMS</th><th>tie</th></tr>'+r.transitions.map((row,j)=>'<tr><th>'+['min/max','RMS','tie'][j]+'</th>'+row.map(x=>'<td>'+pct(x,r.total)+'%</td>').join('')+'</tr>').join('')+'</table>').join('');}
['feature','n','mode','view'].forEach(id=>el(id).onchange=update);update();</script>"""
    html = (
        html.replace("DATA", json.dumps(browser))
        .replace("FEATURES", json.dumps(list(data["results"])))
        .replace("VIEWS", json.dumps(VIEWS))
        .replace("NAMES", json.dumps(VIEW_NAMES))
    )
    (output / "index.html").write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = json.loads((args.output / "changes.json").read_text())
    (args.output / "figures").mkdir(exist_ok=True)
    tasks = [
        (str(args.output), feature, n, mode, view, entry)
        for feature, settings in data["results"].items()
        for n, entry in settings.items()
        for mode in MODES
        for view in VIEWS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(plot, tasks), 1):
            if i % 28 == 0:
                print("Figures", i, "/", len(tasks), flush=True)
    report(data, args.output)
    print("Report complete", flush=True)


if __name__ == "__main__":
    main()
