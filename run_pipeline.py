# HW3 image segmentation pipeline.
#
#   1. parameter selection on the VALIDATION split only
#        (lambda sweep + k sweep, mean ARI is the criterion)
#   2. final evaluation of the four methods on the TEST split
#        -> results/metrics.csv, results/metrics_summary.csv
#   3. figures for the best/worst test images + a summary chart
#
# Seeds are fixed (42), so the runs are reproducible. The test split is
# never touched during selection.

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ / "src"))

from prepare_data import load_split, split_sizes
from segmentation import METHODS, RANDOM_SEED, kmeans_color_pos
from evaluation import evaluate_image
from viz import color_labels, comparison_figure, metrics_bar_chart

DATA_ROOT = PROJ / "data" / "bsds500"
RESULTS = PROJ / "results"
FIG_DIR = RESULTS / "figures"
PROCESSED_DIR = RESULTS / "processed"

VAL_SUBSET = 30           # validation images used for the sweeps
K_DEFAULT = 8             # k used while sweeping lambda
LAMBDA_SWEEP = [0.0, 0.25, 0.5, 1.0, 2.0]
K_SWEEP = [4, 6, 8, 12, 16]
LAMBDA_OTHERS = 0.5       # lambda for GMM / Ward unless the sweep picks another
SELECTION_METHOD = "kmeans_color_pos"    # the sweeps run on this method


def select_parameters(data_root):
    print("[stage 1] parameter selection on the validation split")
    val = load_split(data_root, "val")
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(len(val), size=min(VAL_SUBSET, len(val)), replace=False)
    val_sub = [val[i] for i in sorted(idx)]
    print(f"  validation subset: {len(val_sub)} images (seed={RANDOM_SEED})")

    # lambda sweep, k fixed
    lam_scores = {}
    for lam in LAMBDA_SWEEP:
        scores = []
        for item in val_sub:
            res = kmeans_color_pos(item.image_rgb, K_DEFAULT, lam, RANDOM_SEED)
            scores.append(evaluate_image(res.labels, item.gt_labels)["ari"])
        lam_scores[lam] = float(np.nanmean(scores))
        print(f"  lambda={lam}: mean ARI = {lam_scores[lam]:.4f}")
    lam_best = max(lam_scores, key=lam_scores.get)
    if lam_best == 0.0:
        # the colour+position methods should get a lambda > 0
        pos = {l: s for l, s in lam_scores.items() if l > 0}
        lam_best = max(pos, key=pos.get)

    # k sweep at the chosen lambda
    k_scores = {}
    for k in K_SWEEP:
        scores = []
        for item in val_sub:
            res = kmeans_color_pos(item.image_rgb, k, lam_best, RANDOM_SEED)
            scores.append(evaluate_image(res.labels, item.gt_labels)["ari"])
        k_scores[k] = float(np.nanmean(scores))
        print(f"  k={k}: mean ARI = {k_scores[k]:.4f}")
    k_best = int(max(k_scores, key=k_scores.get))

    selection = {
        "seed": RANDOM_SEED,
        "val_subset_size": len(val_sub),
        "lambda_scores": {str(k): v for k, v in lam_scores.items()},
        "k_scores": {str(k): v for k, v in k_scores.items()},
        "lambda_best": float(lam_best),
        "k_best": k_best,
        "lambda_used_gmm_ward": float(LAMBDA_OTHERS),
        "selection_criterion": "mean ARI over validation subset",
        "note": ("the lambda sweep runs on kmeans_color_pos and GMM / Ward use "
                 "the same lambda. k is shared by all methods so the number of "
                 "regions stays comparable."),
    }
    if lam_best != LAMBDA_OTHERS:
        selection["lambda_used_gmm_ward"] = float(lam_best)
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))
    print(f"  selected: k={k_best}, lambda={selection['lambda_used_gmm_ward']}")
    return selection


def run_test_evaluation(data_root, k, lam, test_limit=None,
                        resume=False, max_seconds=None):
    print("[stage 2] final evaluation on the test split")
    test = load_split(data_root, "test")
    if test_limit is not None and test_limit < len(test):
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(len(test), size=test_limit, replace=False)
        test = [test[i] for i in sorted(idx)]
    print(f"  test images: {len(test)}")

    metrics_path = RESULTS / "metrics.csv"
    done = set()
    if resume and metrics_path.exists():
        try:
            prev = pd.read_csv(metrics_path, dtype={"image": str})
            done = set(zip(prev["image"], prev["method"]))
            print(f"  resuming: {len(done)} (image, method) rows already done")
        except Exception:
            done = set()
    else:
        metrics_path.write_text(
            "image,method,miou,ari,bf,n_regions,runtime_s\n")

    t0 = time.perf_counter()
    truncated = False
    with metrics_path.open("a") as fh:
        for i, item in enumerate(test):
            for name, fn in METHODS.items():
                if (item.image_id, name) in done:
                    continue
                res = fn(item.image_rgb, k, lam, RANDOM_SEED)
                ev = evaluate_image(res.labels, item.gt_labels)
                fh.write(f"{item.image_id},{name},{ev['miou']:.6f},"
                         f"{ev['ari']:.6f},{ev['bf']:.6f},{ev['n_regions']},"
                         f"{res.runtime_s:.4f}\n")
            fh.flush()
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(test)} images touched "
                      f"({time.perf_counter() - t0:.0f}s)")
            if (max_seconds is not None
                    and time.perf_counter() - t0 > max_seconds
                    and i + 1 < len(test)):
                truncated = True
                print("  time budget reached, work saved - "
                      "rerun with --resume to continue")
                break

    df = pd.read_csv(metrics_path)
    complete = len(df) == len(test) * len(METHODS) and not truncated
    print(f"  rows: {len(df)}/{len(test) * len(METHODS)} (complete={complete})")
    if complete:
        agg = (df.groupby("method")
                 .agg(mean_miou=("miou", "mean"),
                      mean_ari=("ari", "mean"),
                      mean_bf=("bf", "mean"),
                      mean_runtime_s=("runtime_s", "mean"),
                      mean_regions=("n_regions", "mean"))
                 .reset_index())
        agg.to_csv(RESULTS / "metrics_summary.csv", index=False)
        print(agg.to_string(index=False))
    return df, complete


def make_figures(data_root, df, k, lam):
    print("[stage 3] figures")
    test = load_split(data_root, "test")
    by_img = df.groupby("image")["miou"].mean()
    id_to_item = {str(it.image_id): it for it in test}

    # best and worst test images by mean mIoU across methods
    for tag, img_id in (("best", str(by_img.idxmax())),
                        ("worst", str(by_img.idxmin()))):
        item = id_to_item[img_id]
        outputs = {}
        for name, fn in METHODS.items():
            res = fn(item.image_rgb, k, lam, RANDOM_SEED)
            outputs[name] = res.labels
            png = PROCESSED_DIR / f"{item.image_id}__{name}.png"
            cv2.imwrite(str(png), cv2.cvtColor(color_labels(res.labels),
                                               cv2.COLOR_RGB2BGR))
        comparison_figure(item.image_rgb, item.gt_labels, outputs,
                          FIG_DIR / f"{tag}_{img_id}_compare.png",
                          title=f"{tag} test image ({img_id}): k={k}, lambda={lam}")

    agg = pd.read_csv(RESULTS / "metrics_summary.csv")
    rename = {"mean_miou": "miou", "mean_ari": "ari",
              "mean_bf": "bf", "mean_runtime_s": "runtime_s"}
    summary = {}
    for _, r in agg.iterrows():
        summary[r["method"]] = {v: float(r[key]) for key, v in rename.items()}
    metrics_bar_chart(summary, FIG_DIR / "metrics_summary.png")
    print(f"  figures written to {FIG_DIR}")


def main():
    ap = argparse.ArgumentParser(description="HW3 segmentation pipeline")
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    ap.add_argument("--k", type=int, help="fix k (skip the sweeps)")
    ap.add_argument("--lambda-cpp", type=float,
                    help="fix lambda for the colour+position methods")
    ap.add_argument("--test-limit", type=int,
                    help="only evaluate this many test images")
    ap.add_argument("--skip-selection", action="store_true",
                    help="reuse results/selection.json")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted test evaluation")
    ap.add_argument("--max-seconds", type=float,
                    help="stop cleanly after this many seconds")
    args = ap.parse_args()

    for d in (RESULTS, FIG_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)
    print(f"split sizes: {split_sizes(data_root)}")

    sel_path = RESULTS / "selection.json"
    if args.k is not None and args.lambda_cpp is not None:
        k_best, lam_best = args.k, args.lambda_cpp
    elif args.skip_selection and sel_path.exists():
        sel = json.loads(sel_path.read_text())
        k_best, lam_best = sel["k_best"], sel["lambda_used_gmm_ward"]
        print(f"reusing selection: k={k_best}, lambda={lam_best}")
    else:
        sel = select_parameters(data_root)
        k_best, lam_best = sel["k_best"], sel["lambda_used_gmm_ward"]

    df, complete = run_test_evaluation(data_root, k_best, lam_best,
                                       args.test_limit, resume=args.resume,
                                       max_seconds=args.max_seconds)
    if complete:
        make_figures(data_root, df, k_best, lam_best)
    else:
        print("evaluation incomplete, figures skipped - rerun with --resume")

    print("\n=== SUMMARY (test split) ===")
    print(f"k = {k_best}, lambda = {lam_best}, seed = {RANDOM_SEED}")
    if complete:
        agg = pd.read_csv(RESULTS / "metrics_summary.csv")
        print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
