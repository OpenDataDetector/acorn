"""Spatial target-edge efficiency using saved edge-midpoint histograms."""

import numpy as np


def efficiency_values(data, method, minimum=100):
    methods = list(data["methods"])
    kept = data["target"][methods.index(method)]
    total = data["target_total"]
    mask = (total < minimum) | (total == 0)
    ratio = np.divide(kept, total, out=np.zeros_like(kept, dtype=float), where=~mask)
    return np.ma.array(ratio, mask=mask)


def efficiency_ratio(data, method, reference, minimum=100):
    methods = list(data["methods"])
    kept = data["target"][methods.index(method)]
    reference_kept = data["target"][methods.index(reference)]
    mask = (data["target_total"] < minimum) | (reference_kept == 0)
    # The common target-truth denominator cancels in the efficiency ratio.
    values = np.divide(
        kept, reference_kept, out=np.zeros_like(kept, dtype=float), where=~mask
    )
    return np.ma.array(values, mask=mask)


def ratio_heatmap(ax, data, events=1000):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from .spatial_plots import setup

    values = efficiency_ratio(data, "15", "old_rms4")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(".88")
    mesh = ax.pcolormesh(
        data["z_edges"],
        data["r_edges"],
        values,
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=0.95, vcenter=1, vmax=1.05),
        shading="flat",
        rasterized=True,
    )
    setup(ax, data, "Target-edge efficiency ratio\nNew 4 RMS / current 4 RMS", events)
    ax.figure.colorbar(
        mesh,
        ax=ax,
        pad=0.02,
        extend="both",
        label=r"$\epsilon_{\mathrm{new}}/\epsilon_{\mathrm{current}}$",
    )
    return values


def heatmap(ax, data, method, events=1000):
    import matplotlib.pyplot as plt
    from .spatial_plots import setup

    values = efficiency_values(data, method)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(".88")
    mesh = ax.pcolormesh(
        data["z_edges"],
        data["r_edges"],
        100 * values,
        cmap=cmap,
        vmin=90,
        vmax=100,
        shading="flat",
        rasterized=True,
    )
    label = (
        "Old/current 4 RMS" if method == "old_rms4" else "New 4 RMS: all four new cuts"
    )
    setup(ax, data, label + "\nTarget truth edges at edge midpoints", events)
    ax.figure.colorbar(
        mesh, ax=ax, pad=0.02, extend="min", label="Absolute target-edge efficiency [%]"
    )
    return values
