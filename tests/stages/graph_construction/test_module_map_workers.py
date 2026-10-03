import importlib
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from acorn.utils.loading_utils import load_pyg, save_pyg


@pytest.mark.parametrize(
    "module_name,class_name,filename",
    [
        ("py_module_map", "PyModuleMap", "module_map_minmax_event123.pyg"),
        ("pymmg_graph_builder", "PyMMGGraphBuilder", "event123.pyg"),
    ],
)
def test_worker_saves_and_skips_sharded_output(
    tmp_path, module_name, class_name, filename
):
    module = importlib.import_module(
        f"acorn.stages.graph_construction.models.{module_name}"
    )
    builder = getattr(module, class_name).__new__(getattr(module, class_name))
    builder.hparams = {"subdir_size": 100, "variable_with_prefix": True}
    builder.module_map = {"method": "minmax"}
    builder.event_prefix = ""
    builder.log = logging.getLogger(__name__)
    builder._input_dir = str(tmp_path / "input")
    builder._data_name = "testset"
    input_dir = tmp_path / "input/testset"
    input_dir.mkdir(parents=True)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    graph = Data(hit_x=torch.tensor([1.0, 2.0]), num_nodes=2)
    save_pyg(graph, str(input_dir / "event123.pyg"))
    builder.build_graph = lambda event: event

    builder._process_single_event("123", output_dir=str(output_dir))

    output_path = output_dir / "1" / filename
    assert output_path.with_suffix(".pyg.gz").is_file()
    assert torch.equal(load_pyg(str(output_path)).hit_x, graph.hit_x)

    def unexpected_rebuild(event):
        pytest.fail("An existing sharded graph must be skipped")

    builder.build_graph = unexpected_rebuild
    builder._process_single_event("123", output_dir=str(output_dir))


def test_native_worker_preserves_device_and_block_count(monkeypatch):
    from acorn.stages.graph_construction.models import pymmg_graph_builder as module

    calls = []
    backend = SimpleNamespace(
        GraphBuilder=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setitem(sys.modules, "pymmg", backend)
    monkeypatch.setattr(module, "_graph_builder", None)
    monkeypatch.setattr(module, "validate_native_cut_support", lambda *args: [])

    module._init_graph_builder("module_map", device_index=2, nb_blocks=64)

    assert calls == [(("module_map",), {"device": 2, "nb_blocks": 64})]
