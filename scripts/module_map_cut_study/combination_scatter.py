"""Cut-combination trade-offs with coloured sectors encoding enabled cuts."""

from atlasify import atlasify
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, Wedge
import numpy as np

ORDER = ["circle_d0", "curvature", "delta_curvature", "z_residual"]
LABELS = [
    "Circle d0",
    "Circle curvature",
    "Curvature difference",
    "Longitudinal residual",
]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]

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


def combination_points(summary):
    if summary["cut_order"] != ORDER or set(summary["subsets"]) != {
        str(i) for i in range(16)
    }:
        raise ValueError("Unexpected cut order or incomplete subsets")
    result = []
    for mask in range(16):
        row = summary["subsets"][str(mask)]
        expected = [name for bit, name in enumerate(ORDER) if mask & (1 << bit)]
        if row["cuts"] != expected:
            raise ValueError(f"Inconsistent cuts for subset {mask}")
        x = 100 * row["efficiency_loss"]["value"]
        y = 100 * row["graph_reduction"]["value"]
        if not np.isfinite([x, y]).all():
            raise ValueError("Non-finite trade-off point")
        result.append((mask, x, y))
    return result


def sector_marker(ax, x, y, mask, size=15):
    drawing = DrawingArea(size, size, 0, 0)
    centre = size / 2
    radius = centre - 1
    bits = [i for i in range(4) if mask & (1 << i)]
    if not bits:
        drawing.add_artist(
            Circle(
                (centre, centre),
                radius,
                facecolor="white",
                edgecolor="#333333",
                linewidth=1,
            )
        )
    else:
        for j, bit in enumerate(bits):
            drawing.add_artist(
                Wedge(
                    (centre, centre),
                    radius,
                    j * 360 / len(bits),
                    (j + 1) * 360 / len(bits),
                    facecolor=COLORS[bit],
                    edgecolor="white",
                    linewidth=0.6,
                )
            )
        drawing.add_artist(
            Circle(
                (centre, centre),
                radius,
                facecolor="none",
                edgecolor="#333333",
                linewidth=0.8,
            )
        )
    artist = AnnotationBbox(
        drawing,
        (x, y),
        frameon=False,
        pad=0,
        box_alignment=(0.5, 0.5),
        annotation_clip=True,
    )
    ax.add_artist(artist)


def combination_scatter(axes, summary):
    points = combination_points(summary)
    limits = [(-0.012, 0.31, -2, 42), (0.243, 0.296, 34.4, 39.1)]
    for panel, (ax, bounds) in enumerate(zip(axes, limits)):
        x0, x1, y0, y1 = bounds
        for mask, x, y in points:
            if x0 <= x <= x1 and y0 <= y <= y1:
                sector_marker(ax, x, y, mask, size=15 if panel else 13)
        ax.set(
            xlabel="Target-edge efficiency loss [percentage points]",
            ylabel="Graph-size reduction [%]",
            title="All 16 combinations"
            if panel == 0
            else "High-reduction combinations",
        )
        ax.grid(alpha=0.2)
        atlasify(
            "Preliminary",
            brand="ColliderML",
            subtext=f"{summary['events']:,} validation events",
            axes=ax,
            outside=True,
            enlarge=1.3,
            font_size=13,
            label_font_size=11,
            sub_font_size=9,
        )
        ax.set(xlim=(x0, x1), ylim=(y0, y1))
        ax.set_title(
            "All 16 combinations" if panel == 0 else "High-reduction combinations",
            y=1.17,
        )
    axes[0].plot(
        [0.243, 0.296, 0.296, 0.243, 0.243],
        [34.4, 34.4, 39.1, 39.1, 34.4],
        color=".45",
        linestyle="--",
        linewidth=0.8,
    )
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=9,
            markerfacecolor=color,
            markeredgecolor=".2",
            label=label,
        )
        for color, label in zip(COLORS, LABELS)
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=9,
            markerfacecolor="white",
            markeredgecolor=".2",
            label="Existing cuts only (reference)",
        )
    )
    axes[0].figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
