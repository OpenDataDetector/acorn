from pathlib import Path

import sys

sys.path.append(str(Path(__file__).parent.parent))
print(sys.path)

import yaml
import pytest

import pandas as pd
import numpy as np

from gnn4itk_cf.stages.data_reading.models.acts_reader import ActsReader

data_dir = Path(__file__).parent / "test_acts_reader"

common_config = {
    "simhit_stem": "hits",
    "detector_path": str(data_dir / "detectors.csv"),
    "data_split": [1, 0, 0],
    "feature_sets": {
        "hit_features": ["hit_id", "x", "y", "z", "r", "phi", "eta", "region"],
        "track_features": ["particle_id", "pt", "radius", "nhits", "particle_eta"],
    },
    "max_workers": 1,
    "region_labels": {
        1: {"volume_id": 16},
        2: {"volume_id": [23, 28]},
        3: {"volume_id": 17},
        4: {"volume_id": [24, 29]},
        5: {"volume_id": 18},
        6: {"volume_id": [25, 30]},
    },
    "module_columns": ["volume_id", "layer_id", "module_id"],
}

cell_features = [
    "cell_count",
    "cell_val",
    "leta",
    "lphi",
    "lx",
    "ly",
    "lz",
    "geta",
    "gphi",
]


def make_event_dict(event_id, tmp_path):
    return {
        "event_id": event_id,
        "particles": tmp_path / f"trainset/event{event_id}-particles.csv",
        "truth": tmp_path / f"trainset/event{event_id}-truth.csv",
    }


@pytest.mark.parametrize("true_hits", [True, False])
def test_reader_positions(tmp_path, true_hits):
    config = common_config.copy()
    config["use_truth_hits"] = true_hits
    config["stage_dir"] = tmp_path
    config["input_dir"] = str(data_dir / "exact")

    reader = ActsReader(config)
    reader.convert_to_csv()

    test_particles = pd.read_csv(
        Path(tmp_path) / "trainset/event000000000-particles.csv"
    )
    test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")

    ref_particles = pd.read_csv(data_dir / "exact/event000000000-particles_initial.csv")
    ref_truth = pd.read_csv(data_dir / "exact/event000000000-hits.csv")
    ref_meas = pd.read_csv(data_dir / "exact/event000000000-measurements.csv")

    assert len(ref_truth) == len(ref_meas) == len(test_truth)
    assert len(ref_particles) == len(test_particles)

    assert (ref_truth.geometry_id == test_truth.geometry_id).all()
    tol = 0.0 if true_hits else 1.0e-3

    assert (
        abs(
            ref_truth[["tx", "ty", "tz"]].to_numpy()
            - test_truth[["x", "y", "z"]].to_numpy()
        )
        <= tol
    ).all()

    reader._build_single_pyg_event(
        make_event_dict("000000000", tmp_path), output_dir=tmp_path
    )


@pytest.mark.parametrize("true_hits", [True, False])
def test_cell_information(tmp_path, true_hits):

    config = common_config.copy()
    config["use_truth_hits"] = true_hits
    config["stage_dir"] = tmp_path
    config["input_dir"] = str(data_dir / "geometric")
    config["feature_sets"]["hit_features"] += cell_features

    # We don't support cell info & true hits
    if true_hits:
        with pytest.raises(RuntimeError):
            ActsReader(config)
        return

    reader = ActsReader(config)
    reader.convert_to_csv()

    test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")

    for feat in cell_features:
        assert feat in test_truth

    test_particles = pd.read_csv(
        Path(tmp_path) / "trainset/event000000000-particles.csv"
    )
    test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")

    ref_meas = pd.read_csv(data_dir / "geometric/event000000000-measurements.csv")
    assert len(ref_meas) == len(test_truth)

    reader._build_single_pyg_event(
        make_event_dict("000000000", tmp_path), output_dir=tmp_path
    )


def helper_test_loop_protection(tmp_path, loop_protection_mode):
    config = common_config.copy()
    config["use_truth_hits"] = False
    config["stage_dir"] = tmp_path
    config["input_dir"] = str(data_dir / "looper1")
    config["loop_protection"] = loop_protection_mode

    reader = ActsReader(config)
    reader.convert_to_csv()

    test_particles = pd.read_csv(
        Path(tmp_path) / "trainset/event000000000-particles.csv"
    )
    test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")

    # if loop_protection_mode == "pseudo":
    #     import matplotlib.pyplot as plt
    #     det = pd.read_csv(data_dir/"detectors.csv")
    #     ref_truth = pd.read_csv(data_dir / "looper1" / "event000000000-hits.csv").sort_values("index")
    #     fig, ax = plt.subplots(1,2)
    #     ax[0].scatter(det.cz, np.hypot(det.cx, det.cy), color='lightgrey', s=10)
    #     ax[1].scatter(det.cx, det.cy, color='lightgrey', s=10)
    #
    #     ax[0].plot(ref_truth.tz, np.hypot(ref_truth.tx, ref_truth.ty), ":.", color='black')
    #     ax[1].plot(ref_truth.tx,ref_truth.ty, ":.", color='black')
    #
    #
    #     for pid, df in test_truth.groupby("particle_id"):
    #         ax[0].plot(df.z, np.hypot(df.x, df.y), "-x")
    #         ax[1].plot(df.x,df.y, "-x")
    #
    #     ax[0].set_xlim(-1500,1500)
    #     ax[0].set_ylim(0, 200)
    #     ax[1].set_xlim(-200, 200)
    #     ax[1].set_ylim(-200, 200)
    #     plt.show()

    if loop_protection_mode == "pseudo":
        assert len(test_particles) == 2
    else:
        assert len(test_particles) == 1

    if loop_protection_mode == "remove":
        assert len(test_truth) == 5
    else:
        assert len(test_truth) == 13

    main_hits = test_truth[
        test_truth.particle_id == test_particles.loc[0, "particle_id"]
    ]
    assert len(main_hits) == 5

    other_hits = test_truth[
        test_truth.particle_id != test_particles.loc[0, "particle_id"]
    ]
    pids = np.unique(other_hits.particle_id)

    if loop_protection_mode == "noise":
        assert len(pids) == 1 and pids[0] == 0
    if loop_protection_mode == "pseudo":
        assert len(pids) == 1 and pids[0] != 0

    reader._build_single_pyg_event(
        make_event_dict("000000000", tmp_path), output_dir=tmp_path
    )


@pytest.mark.parametrize("loop_protection_mode", ["remove", "noise", "pseudo"])
def test_loop_protection(tmp_path, loop_protection_mode):
    helper_test_loop_protection(tmp_path, loop_protection_mode)


# @pytest.mark.parametrize("loop_protection_mode", ["remove", "noise"])
# def test_loop_protection_pseudo(tmp_path):
#     config = common_config.copy()
#     config["use_truth_hits"] = False
#     config["stage_dir"] = tmp_path
#     config["input_dir"] = str(data_dir / "looper1")
#     config["loop_protection"] = "pseudo"
#
#     # print("\n",pd.read_csv(data_dir / "looper1/event000000000-hits.csv")[["particle_id", "geometry_id", "index", "tx", "ty", "tz"]].sort_values("index"))
#
#     # print("---")
#     reader = ActsReader(config)
#     reader.convert_to_csv()
#
#     test_particles = pd.read_csv(
#         Path(tmp_path) / "trainset/event000000000-particles.csv"
#     )
#     # assert len(test_particles) == 1
#
#     test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")
#
#     print(test_truth[["particle_id", "geometry_id", "hit_index", "x", "y", "z", "dr_dt"]])
#
#     print(test_particles)
#
#     # reader._build_single_pyg_event(
#     #     make_event_dict("000000000", tmp_path), output_dir=tmp_path
#     # )


def test_merged_hits(tmp_path):
    config = common_config.copy()
    config["use_truth_hits"] = False
    config["stage_dir"] = tmp_path
    config["input_dir"] = str(data_dir / "merged_hits")
    config["feature_sets"]["hit_features"] += cell_features

    reader = ActsReader(config)

    reader.convert_to_csv()

    test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000000-truth.csv")
    ref_truth = pd.read_csv(data_dir / "merged_hits/event000000000-hits.csv")

    assert len(test_truth) == len(ref_truth)
    assert len(np.unique(test_truth.x)) == 4
    assert len(np.unique(ref_truth.tx)) == 8

    reader._build_single_pyg_event(
        make_event_dict("000000000", tmp_path), output_dir=tmp_path
    )


def test_random_event(tmp_path):
    true_hits = False
    config = common_config.copy()
    config["use_truth_hits"] = true_hits
    config["stage_dir"] = tmp_path
    config["input_dir"] = str(data_dir / "event2")
    config["loop_protection"] = "pseudo"

    reader = ActsReader(config)

    reader.convert_to_csv()

    import os

    print(os.listdir(tmp_path / "trainset"))

    reader._build_single_pyg_event(
        make_event_dict("000000002", tmp_path), output_dir=tmp_path
    )

    # test_particles = pd.read_csv(
    #     Path(tmp_path) / "trainset/event000000002-particles.csv"
    # )
    # test_truth = pd.read_csv(Path(tmp_path) / "trainset/event000000002-truth.csv")
    #
    # ref_particles = pd.read_csv(data_dir / "event2/event000000002-particles_initial.csv")
    # ref_truth = pd.read_csv(data_dir / "event2/event000000002-hits.csv")
    # ref_meas = pd.read_csv(data_dir / "event2/event000000002-measurements.csv")
    #
    # assert len(ref_truth) == len(ref_meas) == len(test_truth)
    # assert len(ref_particles) == len(test_particles)
    #
    # assert (ref_truth.geometry_id == test_truth.geometry_id).all()
    # tol = 0.0 if true_hits else 1.0e-3
    #
    # assert (
    #     abs(
    #         ref_truth[["tx", "ty", "tz"]].to_numpy()
    #         - test_truth[["x", "y", "z"]].to_numpy()
    #     )
    #     <= tol
    # ).all()
