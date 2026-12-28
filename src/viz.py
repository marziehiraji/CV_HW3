# Figures: colour-coded label maps, comparison grids, metric charts.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = np.array([
    [230,  60,  60], [ 60, 130, 230], [ 60, 180,  90], [240, 180,  50],
    [150,  80, 200], [ 70, 200, 200], [235, 120, 180], [140, 140, 140],
    [180, 220,  80], [ 90,  60, 170], [255, 140,  60], [ 40, 120, 120],
    [200, 100, 100], [120, 180, 230], [230, 230,  90], [100,  40,  40],
    [ 40,  40, 100], [220, 160, 120], [ 60,  60,  60], [160, 220, 180],
], dtype=np.uint8)


def color_labels(labels, seed=42):
    # stable random colour per cluster id
    rng = np.random.default_rng(seed)
    n_ids = int(labels.max()) + 1
    lut = PALETTE[rng.permutation(n_ids) % len(PALETTE)]
    out = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for i in range(n_ids):
        out[labels == i] = lut[i % len(lut)]
    return out


def comparison_figure(img_rgb, gt_list, outputs, out_path, title=""):
    # grid: input image, one human annotation, one cell per method
    n = 2 + len(outputs)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)

    cells = [("Input image", img_rgb),
             ("Human annotation #1", color_labels(gt_list[0]))]
    cells += [(name, color_labels(lab)) for name, lab in outputs.items()]

    for ax, (name, im) in zip(axes.flat, cells):
        ax.imshow(im)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(cells):]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def metrics_bar_chart(summary, out_path):
    # 2x2 panels: mIoU, ARI, boundary F, runtime
    methods = list(summary.keys())
    metrics = [("miou", "mIoU (matched, Hungarian)"),
               ("ari", "Adjusted Rand Index"),
               ("bf", "Boundary F-score (tol = 2 px)"),
               ("runtime_s", "Runtime (s / image)")]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, metrics):
        vals = [summary[m][key] for m in methods]
        bars = ax.bar(methods, vals, color="#b35120", width=0.6)
        fmt = ".2f" if key == "runtime_s" else ".3f"
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:{fmt}}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
