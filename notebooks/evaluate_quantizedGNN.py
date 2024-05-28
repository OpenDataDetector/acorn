#!/usr/bin/env python

import matplotlib.pyplot as plt
import sklearn.metrics
import torch
import time

from acorn.stages import edge_classifier


def reset_angle(angles):
    angles[angles > torch.pi] = angles[angles > torch.pi] - 2 * torch.pi
    angles[angles < -torch.pi] = angles[angles < -torch.pi] + 2 * torch.pi
    return angles


def handle_edge_features(event, edge_features):
    src, dst = event.edge_index
    data_features = event.keys()

    for edge_feature in edge_features:
        if "dr" in edge_features and "dr" not in data_features:
            event.dr = event.r[dst] - event.r[src]
        if "dphi" in edge_features and "dphi" not in data_features:
            event.dphi = (
                reset_angle((event.phi[dst] - event.phi[src]) * torch.pi) / torch.pi
            )
        if "dz" in edge_features and "dz" not in data_features:
            event.dz = event.z[dst] - event.z[src]
        if "deta" in edge_features and "deta" not in data_features:
            event.deta = event.eta[dst] - event.eta[src]
        if "phislope" in edge_features and "phislope" not in data_features:
            dr = event.r[dst] - event.r[src]
            dphi = reset_angle((event.phi[dst] - event.phi[src]) * torch.pi) / torch.pi
            phislope = dphi / dr
            event.phislope = phislope
        if "phislope" in edge_features:
            event.phislope = torch.nan_to_num(
                event.phislope, nan=0.0, posinf=100, neginf=-100
            )
            event.phislope = torch.clamp(event.phislope, -100, 100)
        if "rphislope" in edge_features and "rphislope" not in data_features:
            r_ = (event.r[dst] + event.r[src]) / 2.0
            dr = event.r[dst] - event.r[src]
            dphi = reset_angle((event.phi[dst] - event.phi[src]) * torch.pi) / torch.pi
            phislope = dphi / dr
            phislope = torch.nan_to_num(phislope, nan=0.0, posinf=100, neginf=-100)
            phislope = torch.clamp(phislope, -100, 100)
            rphislope = torch.multiply(r_, phislope)
            event.rphislope = rphislope  # features / norm / pre_proc once
        if "rphislope" in edge_features:
            event.rphislope = torch.nan_to_num(event.rphislope, nan=0.0)


def scale_features(event, node_features, node_scales):
    for i, feature in enumerate(node_features):
        event[feature] = event[feature] / node_scales[i]


def plot_metrics(
    odd,
    tdd,
    odd_th=0.5,
    tdd_th=0.5,
    outname=None,
    off_interactive=False,
    alternative=True,
):
    if off_interactive:
        plt.ioff()
    fontsize = 16
    minor_size = 14
    assert odd.shape == tdd.shape
    y_pred, y_true = (odd > odd_th), (tdd > tdd_th)
    fpr, tpr, _ = sklearn.metrics.roc_curve(y_true, odd)

    if alternative:
        results = []
        labels = [
            "Accuracy:           ",
            "Precision (purity): ",
            "Recall (efficiency):",
        ]
        thresholds = [0.1, 0.5, 0.8]

        for threshold in thresholds:
            y_p, y_t = (odd > threshold), (tdd > threshold)
            accuracy = sklearn.metrics.accuracy_score(y_t, y_p)
            precision = sklearn.metrics.precision_score(y_t, y_p)
            recall = sklearn.metrics.recall_score(y_t, y_p)
            results.append((accuracy, precision, recall))

        print("{:25.2f} {:7.2f} {:7.2f}".format(*thresholds))
        for idx, lab in enumerate(labels):
            print("{} {:6.4f} {:6.4f} {:6.4f}".format(lab, *[x[idx] for x in results]))

    else:
        accuracy = sklearn.metrics.accuracy_score(y_true, y_pred)
        precision = sklearn.metrics.precision_score(y_true, y_pred)
        recall = sklearn.metrics.recall_score(y_true, y_pred)
        print("Accuracy:            %.6f" % accuracy)
        print("Precision (purity):  %.6f" % precision)
        print("Recall (efficiency): %.6f" % recall)

    fig, axs = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    axs = axs.flatten()
    ax0, ax1, ax2, ax3 = axs

    # Plot the model outputs
    # binning=dict(bins=50, range=(0,1), histtype='step', log=True)
    binning = dict(bins=50, histtype="step", log=True)
    ax0.hist(odd[~y_true], lw=2, label="fake", **binning)
    ax0.hist(odd[y_true], lw=2, label="true", **binning)
    ax0.set_xlabel("Model output", fontsize=fontsize)
    ax0.tick_params(width=2, grid_alpha=0.5, labelsize=minor_size)
    ax0.legend(loc=0, fontsize=fontsize)

    # Plot the ROC curve
    auc = sklearn.metrics.auc(fpr, tpr)
    ax1.plot(fpr, tpr, lw=2)
    ax1.plot([0, 1], [0, 1], "--", lw=2)
    ax1.set_xlabel("False positive rate", fontsize=fontsize)
    ax1.set_ylabel("True positive rate", fontsize=fontsize)
    ax1.set_title("ROC curve, AUC = %.4f" % auc, fontsize=fontsize)
    ax1.tick_params(width=2, grid_alpha=0.5, labelsize=minor_size)
    print("AUC: %.4f" % auc)

    p, r, t = sklearn.metrics.precision_recall_curve(y_true, odd)
    ax2.plot(t, p[:-1], label="purity", lw=2)
    ax2.plot(t, r[:-1], label="efficiency", lw=2)
    ax2.set_xlabel("Cut on model score", fontsize=fontsize)
    ax2.tick_params(width=2, grid_alpha=0.5, labelsize=minor_size)
    ax2.legend(fontsize=fontsize, loc="upper right")

    ax3.plot(p, r, lw=2)
    ax3.set_xlabel("Purity", fontsize=fontsize)
    ax3.set_ylabel("Efficiency", fontsize=fontsize)
    ax3.tick_params(width=2, grid_alpha=0.5, labelsize=minor_size)

    if outname:
        plt.savefig(outname)


def evaluation(model_name, ckpt_fname, input_fname, outname, precision="medium"):
    torch.set_float32_matmul_precision(precision)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (
        getattr(edge_classifier, model_name).load_from_checkpoint(ckpt_fname).to(device)
    )
    model.eval()

    # get number of trainable parameters
    total_params = sum(p.numel() for p in model.parameters())

    data = torch.load(input_fname).to(device)
    truth = data.y.cpu().numpy()
    scale_features(data, model.hparams.node_features, model.hparams.node_scales)
    handle_edge_features(data, model.hparams.edge_features)

    with torch.no_grad():
        # run the model a few times to warm up.
        idx = 0
        while idx < 5:
            output = model(data)
            output = torch.sigmoid(output)
            idx += 1
        if device.type == "cuda":
            torch.cuda.synchronize()

        # now time the model
        start = time.time()
        output = model(data)
        output = torch.sigmoid(output)
        if device.type == "cuda":
            torch.cuda.synchronize()

    model_end = time.time()
    output = output.cpu().numpy()
    copy_end = time.time()
    elapsed = copy_end - start
    copy_time = copy_end - model_end
    print(f"GNN time: {elapsed:.6f} s")
    print(f"copy time: {copy_time:.6f} s")
    print(f"total number of edges: {len(output):,}")
    plot_metrics(output, truth, off_interactive=True, outname=outname + ".png")
    out_textfile = outname + ".txt"
    with open(out_textfile, "w") as f:
        # add torch info
        f.write(f"torch: {torch.__version__}\n")
        f.write(f"torch cuda: {torch.cuda.is_available()}\n")
        f.write(f"torch cuda device count: {torch.cuda.device_count()}\n")
        f.write(f"torch distributed: {torch.distributed.is_available()}\n")
        arch_list = ",".join(torch.cuda.get_arch_list())
        f.write(f"torch is compiled with cuda arch: {arch_list}\n\n")

        # add cuda device info
        unit_scale = 1024 * 1024 * 1024
        if device.type == "cuda":
            f.write(f"cuda device: {torch.cuda.get_device_name()}\n")
            f.write(
                f"cuda device compute capability: {torch.cuda.get_device_capability(0)}\n"
            )
            f.write(
                f"cuda device memory: {torch.cuda.get_device_properties(0).total_memory / unit_scale:.2f} GB\n"
            )
            f.write(
                f"cuda maximum memory allocated: {torch.cuda.max_memory_allocated() / unit_scale:.2f} GB\n"
            )
            f.write(
                f"cuda maximum memory reserved: {torch.cuda.max_memory_reserved() / unit_scale:.2f} GB\n"
            )
            f.write(
                f"cuda average power draw: {torch.cuda.power_draw() / 1000:.4f} W\n"
            )
            f.write(f"cuda temperature: {torch.cuda.temperature()} C\n")
            f.write(f"cuda clock rate: {torch.cuda.clock_rate():.0f} MHz\n")

        f.write(f"\nckpt_fname: {ckpt_fname}\n")
        f.write(f"input_fname: {input_fname}\n")
        f.write(f"outname: {outname}\n")

        f.write(f"\nmodel_name: {model_name}\n")
        f.write(f"\t total_params: {total_params:,}\n")
        f.write(f"\t total number of edges: {len(output):,}\n")
        f.write(f"elapsed time: {elapsed:.6f} s\n")
        f.write(f"copy time: {copy_time:.6f} s\n")
        f.write(f"precision: {precision}\n")


if __name__ == "__main__":
    from pathlib import Path

    base_dir = Path(".")

    full_model_config = {
        "model_name": "InteractionGNN2",
        "ckpt_fname": base_dir / "best_2M.ckpt",
        "input_fname": base_dir / "event005008295_00.pyg",
        "outname": "metrics4quantizedGNN_2M",
        "precision": "medium",
    }

    quantized_model_config = {
        "model_name": "InteractionGNN2Quantized",
        "ckpt_fname": base_dir / "full_25k.ckpt",
        "input_fname": base_dir / "event005008295_00.pyg",
        "outname": "metrics4quantizedGNN_25k",
        "precision": "medium",
    }

    evaluation(**full_model_config)
    evaluation(**quantized_model_config)
