"""Spatial target-edge efficiency using saved edge-midpoint histograms."""

import numpy as np


def efficiency_values(data, method, minimum=100):
    methods = list(data["methods"])
    kept = data["target"][methods.index(method)]
    total = data["target_total"]
    mask = (total < minimum) | (total == 0)
    ratio = np.divide(kept, total, out=np.zeros_like(kept, dtype=float), where=~mask)
    return np.ma.array(ratio, mask=mask)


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
