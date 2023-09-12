from pathlib import Path

import sys
from collections import namedtuple

import yaml
import pytest

import pandas as pd
import numpy as np

from gnn4itk_cf.stages.tools.geometric_graph_constraint import (
    _compute_z_intersect,
    _compute_closest_xy_distance,
)

import torch

import matplotlib.pyplot as plt


def test_z_intersect():
    # z = m*r + z_intersect

    n_samples = 10
    z_intersects = np.linspace(-100, 100, n_samples, dtype=float)
    m = np.random.uniform(-10, 10, n_samples).astype(float)

    print(z_intersects)
    print(m)

    rmin = -1
    rmax = 20

    z = lambda r, m, t: m * r + t

    # for i in range(n_samples):
    #     args = (m[i], z_intersects[i])
    #     plt.plot([rmin, rmax], [z(rmin, *args), z(rmax, *args)])
    #
    # plt.vlines(0, [-200], [200], color='black')
    # plt.show()

    zs, rs = np.zeros(2 * n_samples, dtype=float), np.zeros(2 * n_samples, dtype=float)
    edge_index = np.zeros((2, n_samples), dtype=np.int64)

    for i in range(n_samples):
        args = (m[i], z_intersects[i])

        a, b = 2 * i, 2 * i + 2
        rs[a:b] = np.random.uniform(5, 20, 2)
        zs[a:b] = z(rs[a:b], *args)
        edge_index[0, i] = a
        edge_index[1, i] = a + 1

    Event = namedtuple("Event", ["r", "z", "edge_index"])
    event = Event(
        r=torch.Tensor(rs),
        z=torch.Tensor(zs),
        edge_index=torch.Tensor(edge_index).to(torch.long),
    )

    computed_intersects = _compute_z_intersect(event).numpy()

    assert all((computed_intersects - z_intersects) < 1.0e-4)
