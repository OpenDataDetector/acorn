"""Helpers shared by the PyMMG stages."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch
from tqdm import tqdm


_graph_worker = None


def _init_graph_worker(model_class, hparams, dataset, output_dir, event_prefix):
    global _graph_worker
    model = model_class(hparams)
    model.event_prefix = event_prefix
    _graph_worker = model, dataset, output_dir


def _process_graph(index):
    model, dataset, output_dir = _graph_worker
    model._process_single_event(dataset[index], output_dir)


def build_graphs_in_parallel(
    model_class, hparams, dataset, output_dir, event_prefix=""
):
    """Keep a builder and dataset in each spawned worker; submit only indices."""
    if len(dataset) == 0:
        return
    with ProcessPoolExecutor(
        max_workers=min(hparams["max_workers"], len(dataset)),
        mp_context=get_context("spawn"),
        initializer=_init_graph_worker,
        initargs=(model_class, hparams, dataset, output_dir, event_prefix),
    ) as pool:
        for _ in tqdm(
            pool.map(_process_graph, range(len(dataset))), total=len(dataset)
        ):
            pass


def configure_mmg_device(hparams):
    """Resolve the CUDA device index the PyMMG models should run on.

    `accelerator` and `devices` follow the Lightning convention, where a list
    enumerates GPU indices and an integer is a *count* of GPUs. ModuleMapGraph
    is single-GPU, so only one index, or a count of one, is accepted. Asking for
    more raises rather than quietly running on a single device, so that the
    misconfiguration is fixed in the yaml rather than discovered in the logs.

    Raises ValueError for a non-CUDA accelerator or an unusable `devices`, and
    RuntimeError when no CUDA runtime is available.
    """
    accelerator = hparams.get("accelerator", "cuda")
    if accelerator != "cuda":
        raise ValueError("ModuleMapGraph currently only supports CUDA.")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA runtime not available. MMG currently requires an NVIDIA GPU with CUDA."
        )

    devices = hparams.get("devices", [0])
    if isinstance(devices, list):
        if len(devices) != 1:
            raise ValueError(
                f"ModuleMapGraph only supports a single GPU, but {devices} were "
                "requested. Set a single device index, such as [2]."
            )
        return int(devices[0])
    if isinstance(devices, int):
        if devices != 1:
            raise ValueError(
                f"ModuleMapGraph only supports a single GPU, but a count of "
                f"{devices} was requested. Use 1, or a list such as [2] to select "
                "a device index."
            )
        return 0
    raise ValueError(f"Invalid device configuration: {devices}")
