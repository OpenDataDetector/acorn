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
        
        # Swap each second edge to check if this works reliable
        if i%2 == 0:
            edge_index[1, i], edge_index[0, i] = edge_index[0, i], edge_index[1, i]

    Event = namedtuple("Event", ["r", "z", "edge_index"])
    event = Event(
        r=torch.Tensor(rs),
        z=torch.Tensor(zs),
        edge_index=torch.Tensor(edge_index).to(torch.long),
    )

    computed_intersects = _compute_z_intersect(event).numpy()

    assert all((computed_intersects - z_intersects) < 1.0e-4)
    
    
def test_xy_approach():
    n_samples = 10
    
    rs = np.random.uniform(10,100, n_samples)
    
    angles = np.random.uniform(0,2*np.pi, n_samples)
    
    xs, ys = np.zeros(2 * n_samples, dtype=float), np.zeros(2 * n_samples, dtype=float)
    edge_index = np.zeros((2, n_samples), dtype=np.int64)
    
    for i, (r, ang) in enumerate(zip(rs, angles)):
        pos = np.array([r*np.cos(ang), r*np.sin(ang)])
        direction = np.array([r*np.sin(ang), -r*np.cos(ang)])
        
        t1 = np.random.uniform(-100, 100, 1)
        t2 = t1 + 5
        
        p1 = pos + t1*direction
        p2 = pos + t2*direction
        
        a, b = 2*i, 2*i+2
        xs[a:b] = [ p1[0], p2[0] ]
        ys[a:b] = [ p1[1], p2[1] ]
        edge_index[0, i] = a
        edge_index[1, i] = a + 1
        
        # Swap each second edge to check if this works reliable
        if i%2 == 0:
            edge_index[1, i], edge_index[0, i] = edge_index[0, i], edge_index[1, i]
        
    Event = namedtuple("Event", ["x", "y", "edge_index"])
    event = Event(
        x=torch.Tensor(xs),
        y=torch.Tensor(ys),
        edge_index=torch.Tensor(edge_index).to(torch.long),
    )

    computed_dist = _compute_closest_xy_distance(event).numpy()

    assert all((computed_dist - rs) < 1.0e-3)
        
