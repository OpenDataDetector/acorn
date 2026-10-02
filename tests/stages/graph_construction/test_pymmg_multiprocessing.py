import logging
import os
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch_geometric.data import Data

from acorn.stages.graph_construction.graph_construction_stage import EventDataset
from acorn.stages.graph_construction.models.py_module_map import PyModuleMap
from acorn.stages.graph_construction.models.pymmg_graph_builder import PyMMGGraphBuilder
from acorn.utils.loading_utils import load_datafiles_in_dir, load_pyg, save_pyg


class CPUBuilder:
    """Replace GPU graph construction while exercising real loading and saving."""

    def __init__(self, hparams):
        self.hparams = hparams
        self.log = logging.getLogger(__name__)
        self.event_prefix = "sample_"
        self.module_map = hparams["module_map"]
        self.processed = 0

    def load_module_map(self):
        pass

    def build_graph(self, graph):
        if self.hparams.get("fail"):
            raise RuntimeError("graph construction failed")
        self.processed += 1
        graph.worker_pid = os.getpid()
        graph.worker_count = self.processed
        graph.edge_index = graph.track_edges.clone()
        return graph


class CPUPyModuleMap(CPUBuilder, PyModuleMap):
    pass


class CPUPyMMGGraphBuilder(CPUBuilder, PyMMGGraphBuilder):
    pass


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("ACORN_SAVE_PYG_UNCOMPRESSED", raising=False)
    input_dir = tmp_path / "input" / "trainset"
    input_dir.mkdir(parents=True)
    for event_id in range(6):
        save_pyg(
            Data(
                event_id=event_id,
                hit_id=torch.arange(3),
                x=torch.tensor([0.0, 2.0, 4.0]),
                track_edges=torch.tensor([[0, 1], [1, 2]]),
            ),
            str(input_dir / f"sample_event{event_id}.pyg"),
        )
    return {
        "input_dir": str(input_dir.parent),
        "stage_dir": str(tmp_path / "output"),
        "event_prefix": "sample",
        "module_map": {"method": "minmax"},
        "variable_with_prefix": True,
        "add_variable_name_prefix_in_pyg": True,
        "hard_cuts": {"hit_x": [1, 5]},
        "node_features": ["hit_x"],
        "node_scales": [2],
        "subdir_size": 2,
    }


@pytest.mark.parametrize("builder_class", [CPUPyModuleMap, CPUPyMMGGraphBuilder])
@pytest.mark.parametrize("max_workers", [1, 2])
def test_preprocessing_worker_reuse_and_existing_outputs(
    inputs, builder_class, max_workers
):
    inputs["max_workers"] = max_workers
    dataset = EventDataset(inputs["input_dir"], "trainset", hparams=inputs)
    builder_class(inputs).build_graphs(dataset, "trainset")
    paths = load_datafiles_in_dir(inputs["stage_dir"], "trainset")
    assert len(paths) == 6
    counts = defaultdict(list)
    for path in paths:
        graph = load_pyg(path)
        assert torch.equal(graph.hit_x, torch.tensor([1.0, 2.0]))
        assert torch.equal(graph.hit_id, torch.tensor([1, 2]))
        assert torch.equal(graph.edge_index, torch.tensor([[0], [1]]))
        counts[graph.worker_pid].append(graph.worker_count)
        prefix = "sample_module_map_minmax_" if builder_class == CPUPyModuleMap else ""
        assert os.path.basename(path) == f"{prefix}event{graph.event_id}.pyg"
    assert max(map(len, counts.values())) > 1
    for sequence in counts.values():
        assert sorted(sequence) == list(range(1, len(sequence) + 1))
    if max_workers > 1:
        assert os.getpid() not in counts

    # An existing output must be skipped before graph construction.
    inputs["fail"] = True
    builder_class(inputs).build_graphs(dataset, "trainset")


@pytest.mark.parametrize("builder_class", [CPUPyModuleMap, CPUPyMMGGraphBuilder])
@pytest.mark.parametrize("max_workers", [1, 2])
def test_graph_failures_propagate(inputs, builder_class, max_workers):
    inputs.update(max_workers=max_workers, fail=True)
    dataset = EventDataset(inputs["input_dir"], "trainset", hparams=inputs)
    with pytest.raises(RuntimeError, match="graph construction failed"):
        builder_class(inputs).build_graphs(dataset, "trainset")


@pytest.mark.parametrize("builder_class", [CPUPyModuleMap, CPUPyMMGGraphBuilder])
def test_empty_dataset_and_missing_graph(inputs, builder_class):
    inputs["max_workers"] = 2
    builder_class(inputs).build_graphs([], "trainset")
    inputs["max_workers"] = 1
    builder_class(inputs).build_graphs([None], "trainset")


def test_native_builder_is_initialized_lazily_and_reused(tmp_path, monkeypatch):
    from acorn.stages.graph_construction.models import pymmg_graph_builder as module

    pattern = str(tmp_path / "map")
    for suffix in ["doublets", "triplets"]:
        (tmp_path / f"map.{suffix}.root").touch()
    edges = torch.tensor([[0], [1]])
    native = Mock()
    native.return_value.build_edge_index.return_value = edges
    monkeypatch.setitem(sys.modules, "pymmg", SimpleNamespace(GraphBuilder=native))
    monkeypatch.setattr(module, "configure_mmg_device", lambda hparams: 0)
    monkeypatch.setattr(module, "device", torch.device("cpu"))
    monkeypatch.setattr(
        module.utils,
        "graph_intersection",
        lambda *args, **kwargs: (torch.ones(1), torch.zeros(1)),
    )
    builder = PyMMGGraphBuilder({"module_map_pattern_path": pattern})
    native.assert_not_called()
    for _ in range(2):
        graph = Data(
            hit_id=torch.arange(2),
            hit_module_id=torch.arange(2),
            hit_x=torch.zeros(2),
            hit_y=torch.zeros(2),
            hit_z=torch.zeros(2),
            track_edges=edges,
        )
        assert torch.equal(builder.build_graph(graph).edge_index, edges)
    native.assert_called_once()
