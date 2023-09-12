from atlasify import atlasify
import os
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from sklearn.metrics import auc, roc_curve
import torch
from tqdm import tqdm
import pandas as pd

from gnn4itk_cf.stages.track_building.utils import rearrange_by_distance
from gnn4itk_cf.utils.plotting_utils import (
    get_ratio,
    plot_1d_histogram,
    plot_2d_histogram,
    plot_eff_pur_region,
    plot_efficiency_rz,
)


def graph_construction_eval(lightning_module, plot_config, config):
    """
    Plot the per-edge graph construction efficiency in difference phase spaces.
    """
    variables = plot_config.get("variables", {"pt": "track-like", "eta": "node-like"})
    plots = plot_config.get("plots", {})

    graph_size = []
    truths = {variable: [] for variable in variables}
    truth_positives = {variable: [] for variable in variables}
    positives = {variable: [] for variable in variables}

    for event in tqdm(lightning_module.testset):
        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype=torch.bool)

        for variable, vtype in variables.items():
            if vtype == "track-like":
                truths[variable].append(event[variable][event.target_mask])
                truth_positives[variable].append(event[variable][event.target_mask][event.truth_map[event.target_mask] >= 0])
            elif vtype == "node-like":
                truths[variable].append(event[variable][event.track_edges[0, event.target_mask]])
                truth_positives[variable].append(event[variable][event.track_edges[0, event.target_mask]][event.truth_map[event.target_mask] >= 0])
                positives[variable].append(event[variable][event.edge_index[0]])

        graph_size.append(event.edge_index.size(1))

    for variable, vtype in variables.items():
        truths[variable] = torch.cat(truths[variable]).cpu().numpy()
        truth_positives[variable] = torch.cat(truth_positives[variable]).cpu().numpy()
        if vtype != "track-like":
            positives[variable] = torch.cat(positives[variable]).cpu().numpy()

    truths = pd.DataFrame(truths)
    truth_positives = pd.DataFrame(truth_positives)
    positives = pd.DataFrame(positives)
    truths.to_csv(os.path.join(config["stage_dir"], "truths.csv"))
    truth_positives.to_csv(os.path.join(config["stage_dir"], "truth_positives.csv"))
    positives.to_csv(os.path.join(config["stage_dir"], "positives.csv"))

    for plot, plot_params in plots.items():
        globals()[plot](truths, truth_positives, positives, graph_size, config, plot_config, plot_params)


def graph_scoring_eval(lightning_module, plot_config, config):
    """
    Plot the per-edge graph construction efficiency in difference phase spaces.
    """
    variables = plot_config.get("variables", {"pt": "track-like", "eta": "node-like"})
    plots = plot_config.get("plots", {})

    graph_size = []
    truths = {variable: [] for variable in variables}
    truth_positives = {variable: [] for variable in variables}
    positives = {variable: [] for variable in variables}

    for event in tqdm(lightning_module.testset):
        event = event.to(lightning_module.device)
        event_id = event.event_id
        while type(event_id) != str:
            event_id = event_id[0]

        if "score_cut" in config:
            lightning_module.apply_score_cut(event, config["score_cut"])
        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype=torch.bool)

        for variable, vtype in variables.items():
            if vtype == "track-like":
                truths[variable].append(event[variable][event.target_mask])
                truth_positives[variable].append(event[variable][event.target_mask][event.truth_map[event.target_mask] >= 0])
            elif vtype == "node-like":
                truths[variable].append(event[variable][event.track_edges[0, event.target_mask]])
                truth_positives[variable].append(event[variable][event.track_edges[0, event.target_mask]][event.truth_map[event.target_mask] >= 0])
                positives[variable].append(event[variable][event.edge_index[0, event.scores > config["score_cut"]]])

        graph_size.append(event.edge_index[0, event.scores > config["score_cut"]].size(0))

    for variable, vtype in variables.items():
        truths[variable] = torch.cat(truths[variable]).cpu().numpy()
        truth_positives[variable] = torch.cat(truth_positives[variable]).cpu().numpy()
        if vtype != "track-like":
            positives[variable] = torch.cat(positives[variable]).cpu().numpy()

    truths = pd.DataFrame(truths)
    truth_positives = pd.DataFrame(truth_positives)
    positives = pd.DataFrame(positives)
    truths.to_csv(os.path.join(config["stage_dir"], "truths.csv"))
    truth_positives.to_csv(os.path.join(config["stage_dir"], "truth_positives.csv"))
    positives.to_csv(os.path.join(config["stage_dir"], "positives.csv"))

    for plot, plot_params in plots.items():
        globals()[plot](truths, truth_positives, positives, graph_size, config, plot_config, plot_params)


def edge_efficiency_1D(truths, truth_positives, positives, graph_size, config, plot_config, plot_params):

    vars = plot_params["vars"]

    for variable, variable_config in vars.items():

        sf = variable_config.get("scale", 1)
        truth = truths[variable] * sf
        truth_positive = truth_positives[variable] * sf

        xrange = variable_config.get("range")
        nbins = variable_config.get("nbins", 50)
        if variable_config.get("log"):
            bins = np.logspace(np.log10(xrange[0]), np.log10(xrange[1]), nbins + 1)
        else:
            bins = np.linspace(xrange[0], xrange[1], nbins + 1)
        true_hist, _ = np.histogram(truth, bins=bins)
        true_pos_hist, _ = np.histogram(truth_positive, bins=bins)

        eff_hist, err = get_ratio(true_pos_hist, true_hist)
        fig, ax = plot_1d_histogram(
            eff_hist,
            bins,
            err,
            variable_config.get("x_label"),
            plot_params["title"],
            plot_params.get("ylim", [0.9, 1.04]),
            "Efficiency",
            logx=variable_config.get("log"),
        )

        if "subtext" in config:
            subtext = config["subtext"][0]
            for i in range(1, len(config["subtext"])):
                subtext += "\n" + str(config["subtext"][i])
        else:
            subtext = (
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions)\n"
                r"$p_T > 1$GeV, $|\eta| < 4$"
            )
        atlasify(
            atlas="Internal",
            subtext=subtext + (
                f"\n Mean graph size: {np.mean(graph_size):.2e} $\pm$ {np.std(graph_size):.2e} \n"
                f"Global efficiency: {len(truth_positive) / len(truth) :.4f}"
            )
        )

        filename = f"edgewise_efficiency_{variable}.png"
        fig.tight_layout()
        fig.savefig(os.path.join(config["stage_dir"], filename))
        print(
            "Finish plotting. Find the plot at"
            f' {os.path.join(config["stage_dir"], filename)}'
        )
        plt.close(fig)


def edge_purity_1D(truths, truth_positives, positives, graph_size, config, plot_config, plot_params):

    vars = plot_params["vars"]

    for variable, variable_config in vars.items():

        sf = variable_config.get("scale", 1)
        truth_positive = truth_positives[variable] * sf
        positive = positives[variable] * sf

        xrange = variable_config.get("range")
        nbins = variable_config.get("nbins", 50)
        if variable_config.get("log"):
            bins = np.logspace(np.log10(xrange[0]), np.log10(xrange[1]), nbins + 1)
        else:
            bins = np.linspace(xrange[0], xrange[1], nbins + 1)
        pos_hist, _ = np.histogram(positive, bins=bins)
        true_pos_hist, _ = np.histogram(truth_positive, bins=bins)

        pur_hist, err = get_ratio(true_pos_hist, pos_hist)
        fig, ax = plot_1d_histogram(
            pur_hist,
            bins,
            err,
            variable_config.get("x_label"),
            plot_params["title"],
            plot_params.get("ylim", [0, 0.6]),
            "Purity",
            logx=variable_config.get("log"),
        )

        if "subtext" in config:
            subtext = config["subtext"][0]
            for i in range(1, len(config["subtext"])):
                subtext += "\n" + str(config["subtext"][i])
        else:
            subtext = (
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions)\n"
                r"$p_T > 1$GeV, $|\eta| < 4$"
            )
        atlasify(
            atlas="Internal",
            subtext=subtext + (
                f"\n Mean graph size: {np.mean(graph_size):.2e} $\pm$ {np.std(graph_size):.2e} \n"
                f"Global purity: {len(truth_positive) / len(positive) :.4f}"
            )
        )

        filename = f"edgewise_purity_{variable}.png"
        fig.tight_layout()
        fig.savefig(os.path.join(config["stage_dir"], filename))
        print(
            "Finish plotting. Find the plot at"
            f' {os.path.join(config["stage_dir"], filename)}'
        )


def edge_efficiency_2D(truths, truth_positives, positives, graph_size, config, plot_config, plot_params):

    vars = plot_params["vars"]

    for variable, variable_config in vars.items():

        var_x, var_y = variable.split("-")

        sf = variable_config.get("scale", [1, 1])
        truth_x = truths[var_x] * sf[0]
        truth_positive_x = truth_positives[var_x] * sf[0]
        truth_y = truths[var_y] * sf[1]
        truth_positive_y = truth_positives[var_y] * sf[1]

        xrange, yrange = variable_config.get("range")
        xbins, ybins = variable_config.get("nbins", 50)
        xlabel, ylabel = variable_config.get("labels", ["", ""])
        logx, logy = variable_config.get("log", [False, False])
        if logx:
            xbins = np.logspace(np.log10(xrange[0]), np.log10(xrange[1]), xbins + 1)
        else:
            xbins = np.linspace(xrange[0], xrange[1], xbins + 1)
        if logy:
            ybins = np.logspace(np.log10(yrange[0]), np.log10(yrange[1]), ybins + 1)
        else:
            ybins = np.linspace(yrange[0], yrange[1], ybins + 1)

        true_hist, _, _ = np.histogram2d(truth_x, truth_y, bins=(xbins, ybins))
        true_pos_hist, _, _ = np.histogram2d(truth_positive_x, truth_positive_y, bins=(xbins, ybins))
        eff_hist = (true_pos_hist / true_hist).T
        fig, ax = plot_2d_histogram(
            eff_hist,
            xbins,
            ybins,
            xlabel,
            ylabel,
            plot_params["title"],
            logx=logx,
            logy=logy
        )

        if "subtext" in config:
            subtext = config["subtext"][0]
            for i in range(1, len(config["subtext"])):
                subtext += "\n" + str(config["subtext"][i])
        else:
            subtext = (
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions)\n"
                r"$p_T > 1$GeV, $|\eta| < 4$"
            )
        atlasify(
            atlas="Internal",
            subtext=subtext + (
                f"\n Mean graph size: {np.mean(graph_size):.2e} $\pm$ {np.std(graph_size):.2e} \n"
                f"Global efficiency: {len(truth_positive_x) / len(truth_x) :.4f}"
            )
        )

        filename = f"edgewise_efficiency_{variable}.png"
        fig.tight_layout()
        fig.savefig(os.path.join(config["stage_dir"], filename))
        print(
            "Finish plotting. Find the plot at"
            f' {os.path.join(config["stage_dir"], filename)}'
        )
        plt.close(fig)


def edge_purity_2D(truths, truth_positives, positives, graph_size, config, plot_config, plot_params):

    vars = plot_params["vars"]

    for variable, variable_config in vars.items():

        var_x, var_y = variable.split("-")

        sf = variable_config.get("scale", [1, 1])
        truth_positive_x = truth_positives[var_x] * sf[0]
        positive_x = positives[var_x] * sf[0]
        truth_positive_y = truth_positives[var_y] * sf[1]
        positive_y = positives[var_y] * sf[0]

        xrange, yrange = variable_config.get("range")
        xbins, ybins = variable_config.get("nbins", 50)
        xlabel, ylabel = variable_config.get("labels", ["", ""])
        logx, logy = variable_config.get("log", [False, False])
        if logx:
            xbins = np.logspace(np.log10(xrange[0]), np.log10(xrange[1]), xbins + 1)
        else:
            xbins = np.linspace(xrange[0], xrange[1], xbins + 1)
        if logy:
            ybins = np.logspace(np.log10(yrange[0]), np.log10(yrange[1]), ybins + 1)
        else:
            ybins = np.linspace(yrange[0], yrange[1], ybins + 1)

        pos_hist, _, _ = np.histogram2d(positive_x, positive_y, bins=(xbins, ybins))
        true_pos_hist, _, _ = np.histogram2d(truth_positive_x, truth_positive_y, bins=(xbins, ybins))
        pur_hist = (true_pos_hist / pos_hist).T
        fig, ax = plot_2d_histogram(
            pur_hist,
            xbins,
            ybins,
            xlabel,
            ylabel,
            plot_params["title"],
            zlim=plot_params.get("zlim", [0, 0.6]),
            logx=logx,
            logy=logy
        )

        if "subtext" in config:
            subtext = config["subtext"][0]
            for i in range(1, len(config["subtext"])):
                subtext += "\n" + str(config["subtext"][i])
        else:
            subtext = (
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions)\n"
                r"$p_T > 1$GeV, $|\eta| < 4$"
            )
        atlasify(
            atlas="Internal",
            subtext=subtext + (
                f"\n Mean graph size: {np.mean(graph_size):.2e} $\pm$ {np.std(graph_size):.2e} \n"
                f"Global purity: {len(truth_positive_x) / len(positive_x) :.4f}"
            )
        )

        filename = f"edgewise_purity_{variable}.png"
        fig.tight_layout()
        fig.savefig(os.path.join(config["stage_dir"], filename))
        print(
            "Finish plotting. Find the plot at"
            f' {os.path.join(config["stage_dir"], filename)}'
        )
        plt.close(fig)


def graph_construction_visualization(lightning_module, plot_config, config):

    outdir_rz = os.path.join(config["stage_dir"], "graph_visualization_rz")
    os.makedirs(outdir_rz, exist_ok=True)
    all_fig_rz, all_ax_rz = plt.subplots(figsize=(8, 6))
    all_ax_rz.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_rz.set_ylabel(r'$r$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_zx = os.path.join(config["stage_dir"], "graph_visualization_zx")
    os.makedirs(outdir_zx, exist_ok=True)
    all_fig_zx, all_ax_zx = plt.subplots(figsize=(8, 6))
    all_ax_zx.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_zx.set_ylabel(r'$x$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_xy = os.path.join(config["stage_dir"], "graph_visualization_xy")
    os.makedirs(outdir_xy, exist_ok=True)
    all_fig_xy, all_ax_xy = plt.subplots(figsize=(8, 6))
    all_ax_xy.set_xlabel(r'$x$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_xy.set_ylabel(r'$y$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_xyz = os.path.join(config["stage_dir"], "graph_visualization_xyz")
    os.makedirs(outdir_xyz, exist_ok=True)
    all_fig_xyz = plt.figure(figsize=(12, 12))
    all_ax_xyz = all_fig_xyz.add_subplot(111, projection='3d')
    all_ax_xyz.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_xyz.set_ylabel(r'$x$ [mm]', ha='right', y=0.95, fontsize=14)
    all_ax_xyz.set_zlabel(r'$y$ [mm]', ha='right', y=0.95, fontsize=14)

    if "subtext" in config:
        subtext = config["subtext"][0]
        for i in range(1, len(config["subtext"])):
            subtext += "\n" + str(config["subtext"][i])
    else:
        subtext = (
            r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
            r" $t \bar{t}$ and soft interactions)\n"
            r"$p_T > 1$GeV, $|\eta| < 4$"
        )

    nEvents = plot_config.get("nEvents", len(lightning_module.testset))
    for i, event in tqdm(enumerate(lightning_module.testset)):
        if i == nEvents:
            break

        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

        truth_edges = event.track_edges.T[event.target_mask].cpu().numpy()
        predicted_edges = event.edge_index.T.cpu().numpy()
        predicted_edges_truth_labels = event.y.cpu().numpy()
        truth_positive_edges = predicted_edges[predicted_edges_truth_labels == 1]
        false_positive_edges = predicted_edges[predicted_edges_truth_labels == 0]
        space_points_x = event.x.cpu().numpy()# * 1000
        space_points_z = event.z.cpu().numpy() * 1000
        space_points_r = event.r.cpu().numpy() * 1000
        space_points_phi = event.phi.cpu().numpy()
        # space_points_x = space_points_r * np.cos(space_points_phi)
        space_points_y = space_points_r * np.sin(space_points_phi)

        event_id = event.event_id
        while type(event_id) != str:
            event_id = event_id[0]

        all_fig_rz, all_ax_rz = plot_2D_graph(all_fig_rz, all_ax_rz, space_points_z, space_points_r, r'$z$ [mm]', r'$r$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_rz, event_id)
        all_fig_zx, all_ax_zx = plot_2D_graph(all_fig_zx, all_ax_zx, space_points_z, space_points_x, r'$z$ [mm]', r'$x$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_zx, event_id)
        all_fig_xy, all_ax_xy = plot_2D_graph(all_fig_xy, all_ax_xy, space_points_x, space_points_y, r'$x$ [mm]', r'$y$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_xy, event_id)
        all_fig_xyz, all_ax_xyz = plot_3D_graph(all_fig_xyz, all_ax_xyz, space_points_z, space_points_x, space_points_y, r'$z$ [mm]', r'$x$ [mm]', r'$y$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_xyz, event_id)

    atlasify(
        atlas="Internal", axes=all_ax_rz,
        subtext=subtext
    )
    all_fig_rz.savefig(os.path.join(outdir_rz, "all.png"))
    atlasify(
        atlas="Internal", axes=all_ax_zx,
        subtext=subtext
    )
    all_fig_zx.savefig(os.path.join(outdir_zx, "all.png"))
    atlasify(
        atlas="Internal", axes=all_ax_xy,
        subtext=subtext
    )
    all_fig_xy.savefig(os.path.join(outdir_xy, "all.png"))
    all_fig_xyz.tight_layout()
    all_fig_xyz.savefig(os.path.join(outdir_xyz, "all.png"))
    plt.close(all_fig_xy)
    plt.close(all_fig_xyz)


def graph_scoring_visualization(lightning_module, plot_config, config):

    outdir_rz = os.path.join(config["stage_dir"], "graph_visualization_rz")
    os.makedirs(outdir_rz, exist_ok=True)
    all_fig_rz, all_ax_rz = plt.subplots(figsize=(8, 6))
    all_ax_rz.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_rz.set_ylabel(r'$r$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_zx = os.path.join(config["stage_dir"], "graph_visualization_zx")
    os.makedirs(outdir_zx, exist_ok=True)
    all_fig_zx, all_ax_zx = plt.subplots(figsize=(8, 6))
    all_ax_zx.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_zx.set_ylabel(r'$x$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_xy = os.path.join(config["stage_dir"], "graph_visualization_xy")
    os.makedirs(outdir_xy, exist_ok=True)
    all_fig_xy, all_ax_xy = plt.subplots(figsize=(8, 6))
    all_ax_xy.set_xlabel(r'$x$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_xy.set_ylabel(r'$y$ [mm]', ha='right', y=0.95, fontsize=14)

    outdir_xyz = os.path.join(config["stage_dir"], "graph_visualization_xyz")
    os.makedirs(outdir_xyz, exist_ok=True)
    all_fig_xyz = plt.figure(figsize=(12, 12))
    all_ax_xyz = all_fig_xyz.add_subplot(111, projection='3d')
    all_ax_xyz.set_xlabel(r'$z$ [mm]', ha='right', x=0.95, fontsize=14)
    all_ax_xyz.set_ylabel(r'$x$ [mm]', ha='right', y=0.95, fontsize=14)
    all_ax_xyz.set_zlabel(r'$y$ [mm]', ha='right', y=0.95, fontsize=14)

    if "subtext" in config:
        subtext = config["subtext"][0]
        for i in range(1, len(config["subtext"])):
            subtext += "\n" + str(config["subtext"][i])
    else:
        subtext = (
            r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
            r" $t \bar{t}$ and soft interactions)\n"
            r"$p_T > 1$GeV, $|\eta| < 4$"
        )

    nEvents = plot_config.get("nEvents", len(lightning_module.testset))
    for i, event in tqdm(enumerate(lightning_module.testset)):
        if i == nEvents:
            break

        if "score_cut" in config:
            lightning_module.apply_score_cut(event, config["score_cut"])
        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype = torch.bool)

        truth_edges = event.track_edges.T[event.target_mask].cpu().numpy()
        predicted_edges = event.edge_index.T[event.scores > config["score_cut"]].cpu().numpy()
        predicted_edges_truth_labels = event.y[event.scores > config["score_cut"]].cpu().numpy()
        truth_positive_edges = predicted_edges[predicted_edges_truth_labels == 1]
        false_positive_edges = predicted_edges[predicted_edges_truth_labels == 0]
        space_points_x = event.x.cpu().numpy()# * 1000
        space_points_z = event.z.cpu().numpy() * 1000
        space_points_r = event.r.cpu().numpy() * 1000
        space_points_phi = event.phi.cpu().numpy()
        # space_points_x = space_points_r * np.cos(space_points_phi)
        space_points_y = space_points_r * np.sin(space_points_phi)

        event_id = event.event_id
        while type(event_id) != str:
            event_id = event_id[0]

        all_fig_rz, all_ax_rz = plot_2D_graph(all_fig_rz, all_ax_rz, space_points_z, space_points_r, r'$z$ [mm]', r'$r$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_rz, event_id)
        all_fig_zx, all_ax_zx = plot_2D_graph(all_fig_zx, all_ax_zx, space_points_z, space_points_x, r'$z$ [mm]', r'$x$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_zx, event_id)
        all_fig_xy, all_ax_xy = plot_2D_graph(all_fig_xy, all_ax_xy, space_points_x, space_points_y, r'$x$ [mm]', r'$y$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_xy, event_id)
        all_fig_xyz, all_ax_xyz = plot_3D_graph(all_fig_xyz, all_ax_xyz, space_points_z, space_points_x, space_points_y, r'$z$ [mm]', r'$x$ [mm]', r'$y$ [mm]', truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir_xyz, event_id)

    atlasify(
        atlas="Internal", axes=all_ax_rz,
        subtext=subtext
    )
    all_fig_rz.savefig(os.path.join(outdir_rz, "all.png"))
    atlasify(
        atlas="Internal", axes=all_ax_zx,
        subtext=subtext
    )
    all_fig_zx.savefig(os.path.join(outdir_zx, "all.png"))
    atlasify(
        atlas="Internal", axes=all_ax_xy,
        subtext=subtext
    )
    all_fig_xy.savefig(os.path.join(outdir_xy, "all.png"))
    all_fig_xyz.tight_layout()
    all_fig_xyz.savefig(os.path.join(outdir_xyz, "all.png"))


def plot_2D_graph(all_fig, all_ax, x, y, xlabel, ylabel, truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir, event_id):

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, s=24, color="black")
    ax.plot(x[truth_edges.T], y[truth_edges.T], markersize=0, linestyle=":", color="black")#, linewidth=1)
    ax.plot(x[truth_positive_edges.T], y[truth_positive_edges.T], markersize=0, linestyle=":", color="green")#, linewidth=1)
    ax.plot(x[false_positive_edges.T], y[false_positive_edges.T], markersize=0, linestyle=":", color="red")#, linewidth=1)

    ax.set_xlabel(xlabel, ha='right', x=0.95, fontsize=14)
    ax.set_ylabel(ylabel, ha='right', y=0.95, fontsize=14)

    # Save the plot
    atlasify(
        atlas="Internal", axes=ax,
        subtext=subtext + (
            "\n" + f"Number of spacepoints: {len(x)}\n"
            f"Number of truth edges: {len(truth_edges)}\n"
            f"Number of predicted edges: {len(truth_positive_edges) + len(false_positive_edges)}\n"
            f"Number of correctly predicted edges: {len(truth_positive_edges)}\n"
            f"Number of wrongly predicted edges: {len(false_positive_edges)}\n"
        )
    )
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"event{event_id}.png"))
    plt.close(fig)

    all_ax.scatter(x, y, s=24, color="black")
    all_ax.plot(x[truth_edges.T], y[truth_edges.T], markersize=0, linestyle=":", color="black")#, linewidth=1)
    all_ax.plot(x[truth_positive_edges.T], y[truth_positive_edges.T], markersize=0, linestyle=":", color="green")#, linewidth=1)
    all_ax.plot(x[false_positive_edges.T], y[false_positive_edges.T], markersize=0, linestyle=":", color="red")#, linewidth=1)

    return all_fig, all_ax


def plot_3D_graph(all_fig, all_ax, x, y, z, xlabel, ylabel, zlabel, truth_edges, truth_positive_edges, false_positive_edges, plot_config, config, subtext, outdir, event_id):

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, s=24, color="black")
    for j in range(len(truth_edges)):
        ax.plot(x[truth_edges.T][:, j], y[truth_edges.T][:, j], z[truth_edges.T][:, j], markersize=0, linestyle=":", color="black")
    for j in range(len(truth_positive_edges)):
        ax.plot(x[truth_positive_edges.T][:, j], y[truth_positive_edges.T][:, j], z[truth_positive_edges.T][:, j], markersize=0, linestyle=":", color="green")
    for j in range(len(false_positive_edges)):
        ax.plot(x[false_positive_edges.T][:, j], y[false_positive_edges.T][:, j], z[false_positive_edges.T][:, j], markersize=0, linestyle=":", color="red")

    ax.set_xlabel(xlabel, ha='right', x=0.95, fontsize=14)
    ax.set_ylabel(ylabel, ha='right', y=0.95, fontsize=14)
    ax.set_zlabel(zlabel, ha='right', y=0.95, fontsize=14)

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"event{event_id}.png"))
    plt.close(fig)

    all_ax.scatter(x, y, z, s=24, color="black")
    for j in range(len(truth_edges)):
        all_ax.plot(x[truth_edges.T][:, j], y[truth_edges.T][:, j], z[truth_edges.T][:, j], markersize=0, linestyle=":", color="black")
    for j in range(len(truth_positive_edges)):
        all_ax.plot(x[truth_positive_edges.T][:, j], y[truth_positive_edges.T][:, j], z[truth_positive_edges.T][:, j], markersize=0, linestyle=":", color="green")
    for j in range(len(false_positive_edges)):
        all_ax.plot(x[false_positive_edges.T][:, j], y[false_positive_edges.T][:, j], z[false_positive_edges.T][:, j], markersize=0, linestyle=":", color="red")

    return all_fig, all_ax


def multi_edgecut_graph_scoring_efficiency(lightning_module, plot_config, config):
    """Plot graph scoring efficiency across multiple score cuts

    Args:
        lightning_module (_type_): lightning module from which to draw evaluation
        plot_config (_type_): Plot config, must contain
            'score_cuts: LIST OF CUTS
            'filename_template': A TEMPLATE FOR FILENAME
        config (_type_): Usual config from lightning module and evaluation config
    """

    filenames = [
        f"{plot_config['template_filename']}_{cut*100:.0f}"
        for cut in plot_config["score_cuts"]
    ]
    for score_cut, filename in zip(plot_config["score_cuts"], filenames):
        config["score_cut"] = score_cut
        plot_config["filename"] = filename
        graph_scoring_efficiency(lightning_module, plot_config, config)


def graph_roc_curve(lightning_module, plot_config, config):
    """
    Plot the ROC curve for the graph construction efficiency.
    """
    print("Plotting the ROC curve")
    all_y_truth, all_scores = [], []

    for event in tqdm(lightning_module.testset):
        event = event.to(lightning_module.device)

        # Need to apply score cut and remap the truth_map
        if "weights" in event.keys:
            target_y = event.weights.bool() & event.y.bool()
        else:
            target_y = event.y.bool()

        all_y_truth.append(target_y)
        all_scores.append(event.scores)

    all_scores = torch.cat(all_scores).cpu().numpy()
    all_y_truth = torch.cat(all_y_truth).cpu().numpy()

    # Get the ROC curve
    fpr, tpr, _ = roc_curve(all_y_truth, all_scores)
    auc_score = auc(fpr, tpr)

    # Plot the ROC curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="black", label="ROC curve")
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="Random classifier")
    ax.set_xlabel("False Positive Rate", ha="right", x=0.95, fontsize=14)
    ax.set_ylabel("True Positive Rate", ha="right", y=0.95, fontsize=14)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(loc="lower right", fontsize=14)
    ax.text(
        0.95,
        0.20,
        f"AUC: {auc_score:.3f}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        fontsize=14,
    )

    # Save the plot
    atlasify(
        "Internal",
        f"{plot_config['title']} \n"
        r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t"
        r" \bar{t}$ and soft interactions) " + "\n"
        r"$p_T > 1$GeV, $|\eta| < 4$",
    )
    fig.savefig(os.path.join(config["stage_dir"], "roc_curve.png"))
    print(
        "Finish plotting. Find the ROC curve at"
        f' {os.path.join(config["stage_dir"], "roc_curve.png")}'
    )


def graph_region_efficiency_purity(lightning_module, plot_config, config):
    print("Plotting efficiency and purity by region")
    edge_truth, edge_regions, edge_positive = [], [], []
    node_r, node_z, node_regions = [], [], []

    for event in tqdm(lightning_module.testset):
        with torch.no_grad():
            eval_dict = lightning_module.shared_evaluation(
                event.to(lightning_module.device), 0
            )
        event = eval_dict["batch"]
        event.scores = torch.sigmoid(eval_dict["output"])

        edge_truth.append(event.y)
        edge_regions.append(
            event.x_region[event.edge_index[0]]
        )  # Assign region depending on first node in edge
        edge_positive.append(event.scores > config["edge_cut"])

        node_r.append(event.x_r)
        node_z.append(event.x_z)
        node_regions.append(event.x_region)

    edge_truth = torch.cat(edge_truth).cpu().numpy()
    edge_regions = torch.cat(edge_regions).cpu().numpy()
    edge_positive = torch.cat(edge_positive).cpu().numpy()

    node_r = torch.cat(node_r).cpu().numpy()
    node_z = torch.cat(node_z).cpu().numpy()
    node_regions = torch.cat(node_regions).cpu().numpy()

    fig, ax = plot_eff_pur_region(
        edge_truth,
        edge_positive,
        edge_regions,
        node_r,
        node_z,
        node_regions,
        plot_config,
    )
    fig.savefig(os.path.join(config["stage_dir"], "region_eff_pur.png"))
    print(
        "Finish plotting. Find the plot at"
        f' {os.path.join(config["stage_dir"], "region_eff_pur.png")}'
    )


def gnn_efficiency_rz(lightning_module, plot_config: dict, config: dict):
    """_summary_

    Args:
        plot_config (dict): any plotting config
        config (dict): config

    Plot GNN edgewise efficiency against rz
    """

    print("Plotting GNN edgewise efficiency as a function of rz")
    target = {"z": torch.empty(0), "r": torch.empty(0)}
    all_target = target.copy()
    true_positive = target.copy()
    for key in ["z_tight", "r_tight", "z_loose", "r_loose"]:
        true_positive[key] = torch.empty(0)

    for event in tqdm(lightning_module.testset):
        event = event.to(lightning_module.device)

        # Need to apply score cut and remap the truth_map
        if "score_cut" in config:
            lightning_module.apply_score_cut(event, config["score_cut"])
        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype=torch.bool)

        # scale r and z
        event.r /= 1000
        event.z /= 1000

        # flip edges that point inward if not undirected, since if undirected is True, lightning_module.apply_score_cut takes care of this
        event.edge_index = rearrange_by_distance(event, event.edge_index)
        event.track_edges = rearrange_by_distance(event, event.track_edges)
        event = event.cpu()

        # indices of all target edges present in the input graph
        target_edges = event.track_edges[
            :, event.target_mask & (event.graph_truth_map > -1)
        ]

        # indices of all target edges (may or may not be present in the input graph)
        all_target_edges = event.track_edges[:, event.target_mask]

        # get target z r
        for key, item in target.items():
            target[key] = torch.cat([item, event[key][target_edges[0]]], dim=0)
        for key, item in all_target.items():
            all_target[key] = torch.cat([item, event[key][all_target_edges[0]]], dim=0)
        if lightning_module.hparams.get("undirected"):
            for threshold in ["loose", "tight"]:
                target_true_positive_edges = event.track_edges[
                    :, event.target_mask & (event[f"truth_map_{threshold}"] > -1)
                ]
                for key in ["r", "z"]:
                    true_positive[f"{key}_{threshold}"] = torch.cat(
                        [
                            true_positive[f"{key}_{threshold}"],
                            event[key][target_true_positive_edges[0]],
                        ],
                        dim=0,
                    )

        # indices of all true positive target edges
        target_true_positive_edges = event.track_edges[
            :, event.target_mask & (event.truth_map > -1)
        ]
        for key in ["r", "z"]:
            true_positive[key] = torch.cat(
                [true_positive[key], event[key][target_true_positive_edges[0]]], dim=0
            )

    fig, ax = plot_efficiency_rz(
        target["z"], target["r"], true_positive["z"], true_positive["r"], plot_config
    )
    # Save the plot
    atlasify(
        "Internal",
        r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t"
        r" \bar{t}$ and soft interactions) \n"
        r"$p_T > 1$ GeV, $ | \eta | < 4$ \n"
        r"Edge score cut: " + str(config["score_cut"]) + "\n"
        "Graph Construction Efficiency:"
        f" {(target['z'].shape[0] / all_target['z'].shape[0]):.3f} \n"
        "Signal Efficiency:"
        f" {true_positive['z'].shape[0] / target['z'].shape[0] :.3f} \n",
    )
    plt.tight_layout()
    save_dir = os.path.join(config["stage_dir"], "edgewise_efficiency_rz.png")
    fig.savefig(save_dir)
    print(f"Finish plotting. Find the plot at {save_dir}")
    plt.close()

    fig, ax = plot_efficiency_rz(
        all_target["z"],
        all_target["r"],
        true_positive["z"],
        true_positive["r"],
        plot_config,
    )
    # Save the plot
    atlasify(
        "Internal",
        r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t"
        r" \bar{t}$ and soft interactions) " + "\n"
        r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
        r"Edge score cut: " + str(config["score_cut"]) + "\n",
    )
    plt.tight_layout()
    save_dir = os.path.join(
        config["stage_dir"], "cumulative_edgewise_efficiency_rz.png"
    )
    fig.savefig(save_dir)
    print(f"Finish plotting. Find the plot at {save_dir}")
    plt.close()
    if lightning_module.hparams.get("undirected"):
        for threshold in ["loose", "tight"]:
            fig, ax = plot_efficiency_rz(
                target["z"],
                target["r"],
                true_positive[f"z_{threshold}"],
                true_positive[f"r_{threshold}"],
                plot_config,
            )
            atlasify(
                "Internal",
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions) " + "\n"
                r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
                r"Edge score cut: "
                + str(config["score_cut"])
                + f", {threshold} prediction matching"
                + "\n"
                "Graph Construction Efficiency:"
                f" {(target['z'].shape[0] / all_target['z'].shape[0]):.3f}" + "\n"
                "Signal Efficiency:"
                f" {true_positive[f'z_{threshold}'].shape[0] / target['z'].shape[0] :.3f}"
                + "\n",
            )
            plt.tight_layout()
            save_dir = os.path.join(
                config["stage_dir"], f"edgewise_efficiency_rz_{threshold}.png"
            )
            fig.savefig(save_dir)
            print(f"Finish plotting. Find the plot at {save_dir}")
            plt.close()

            fig, ax = plot_efficiency_rz(
                all_target["z"],
                all_target["r"],
                true_positive[f"z_{threshold}"],
                true_positive[f"r_{threshold}"],
                plot_config,
            )
            # Save the plot
            atlasify(
                "Internal",
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions) " + "\n"
                r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
                r"Edge score cut: "
                + str(config["score_cut"])
                + f", {threshold} prediction matching"
                + "\n"
                "Graph Construction Efficiency:"
                f" {(target['z'].shape[0] / all_target['z'].shape[0]):.3f}" + "\n"
                "Signal Efficiency:"
                f" {true_positive[f'z_{threshold}'].shape[0] / all_target['z'].shape[0] :.3f}"
                + "\n",
            )
            plt.tight_layout()
            save_dir = os.path.join(
                config["stage_dir"],
                f"cumulative_edgewise_efficiency_rz_{threshold}.png",
            )
            fig.savefig(save_dir)
            print(f"Finish plotting. Find the plot at {save_dir}")
            plt.close()


def gnn_purity_rz(lightning_module, plot_config: dict, config: dict):
    """_summary_

    Args:
        plot_config (dict): any plotting config
        config (dict): config

    Plot GNN edgewise efficiency against rz
    """

    print("Plotting GNN edgewise efficiency as a function of rz")

    true_positive = {}
    for key in ["z_tight", "r_tight", "z_loose", "r_loose", "z", "r"]:
        true_positive[key] = torch.empty(0)
    pred = true_positive.copy()

    for event in tqdm(lightning_module.testset):
        event = event.to(lightning_module.device)
        if config.get("reprocess_classifier"):
            with torch.no_grad():
                eval_dict = lightning_module.shared_evaluation(event, 0)
            event = eval_dict["batch"]
            event.scores = torch.sigmoid(eval_dict["output"])
        # Need to apply score cut and remap the truth_map
        if "score_cut" in config:
            lightning_module.apply_score_cut(event, config["score_cut"])
        if "target_tracks" in config:
            lightning_module.apply_target_conditions(event, config["target_tracks"])
        else:
            event.target_mask = torch.ones(event.truth_map.shape[0], dtype=torch.bool)

        # scale r and z
        event.r /= 1000
        event.z /= 1000

        # flip edges that point inward if not undirected, since if undirected is True, lightning_module.apply_score_cut takes care of this
        event.edge_index = rearrange_by_distance(event, event.edge_index)
        event.track_edges = rearrange_by_distance(event, event.track_edges)
        event = event.cpu()

        # indices of all positive edges
        positive_edges = event.edge_index[:, event.pred]

        # indices of all target edges included in the graph
        # is_present_and_target = event.target_mask & (event.graph_truth_map > -1)
        all_included_target_edges = event.track_edges[
            :, event.target_mask & (event.graph_truth_map > -1)
        ]
        all_included_target_hits = all_included_target_edges.view(-1)
        target_hit_edge_mask = torch.isin(
            event.edge_index, all_included_target_hits
        ).any(dim=0)
        # print(target_hit_edge_mask)

        # get target z r
        # for key, item in pred.items():
        #     pred[key] = torch.cat([item, event[key][positive_edges[0]]], dim=0)
        if lightning_module.hparams.get("undirected"):
            for threshold in ["loose", "tight"]:
                target_true_positive_edges = event.track_edges[
                    :, event.target_mask & (event[f"truth_map_{threshold}"] > -1)
                ]
                positive_edges = event.edge_index[
                    :, event[f"passing_edge_mask_{threshold}"] & target_hit_edge_mask
                ]
                for key in ["r", "z"]:
                    true_positive[f"{key}_{threshold}"] = torch.cat(
                        [
                            true_positive[f"{key}_{threshold}"],
                            event[key][target_true_positive_edges[0]],
                        ],
                        dim=0,
                    )
                    pred[f"{key}_{threshold}"] = torch.cat(
                        [pred[f"{key}_{threshold}"], event[key][positive_edges[0]]],
                        dim=0,
                    )

        # indices of all true positive target edges
        target_true_positive_edges = event.track_edges[
            :, event.target_mask & (event.truth_map > -1)
        ]
        positive_edges = event.edge_index[:, event.pred]
        for key in ["r", "z"]:
            true_positive[key] = torch.cat(
                [true_positive[key], event[key][target_true_positive_edges[0]]], dim=0
            )
            pred[key] = torch.cat([pred[key], event[key][positive_edges[0]]], dim=0)

    fig, ax = plot_efficiency_rz(
        pred["z"], pred["r"], true_positive["z"], true_positive["r"], plot_config
    )
    # Save the plot
    atlasify(
        "Internal",
        r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t"
        r" \bar{t}$ and soft interactions) " + "\n"
        r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
        r"Edge score cut: " + str(config["score_cut"]) + "\n",
    )
    plt.tight_layout()
    save_dir = os.path.join(config["stage_dir"], "edgewise_purity_rz.png")
    fig.savefig(save_dir)
    print(f"Finish plotting. Find the plot at {save_dir}")
    plt.close()

    # fig, ax = plot_efficiency_rz(all_target['z'], all_target['r'], true_positive['z'], true_positive['r'], plot_config)
    # # Save the plot
    # atlasify("Internal",
    #     r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries $t \bar{t}$ and soft interactions) " + "\n"
    #     r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
    #     r"Edge score cut: " + str(config["score_cut"]) + "\n"
    # )
    # plt.tight_layout()
    # save_dir = os.path.join(config["stage_dir"], "cumulative_edgewise_efficiency_rz.png")
    # fig.savefig(save_dir)
    # print(f'Finish plotting. Find the plot at {save_dir}')
    # plt.close()
    if lightning_module.hparams.get("undirected"):
        for threshold in ["loose", "tight"]:
            fig, ax = plot_efficiency_rz(
                pred[f"z_{threshold}"],
                pred[f"r_{threshold}"],
                true_positive[f"z_{threshold}"],
                true_positive[f"r_{threshold}"],
                plot_config,
            )
            atlasify(
                "Internal",
                r"$\sqrt{s}=14$TeV, $t \bar{t}$, $\langle \mu \rangle = 200$, primaries"
                r" $t \bar{t}$ and soft interactions) " + "\n"
                r"$p_T > 1$ GeV, $ | \eta | < 4$" + "\n"
                r"Edge score cut: "
                + str(config["score_cut"])
                + f", {threshold} prediction matching"
                + "\n"
                r"Global average purity: "
                + f"{len(true_positive[f'z_{threshold}']) / len(pred[f'z_{threshold}']) : .3f}",
            )
            plt.tight_layout()
            save_dir = os.path.join(
                config["stage_dir"], f"edgewise_purity_rz_{threshold}.png"
            )
            fig.savefig(save_dir)
            print(f"Finish plotting. Find the plot at {save_dir}")
            plt.close()
