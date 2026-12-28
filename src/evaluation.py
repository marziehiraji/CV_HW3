# Segmentation metrics against the BSDS500 human ground truth.
#
# Every image has 4-9 human segmentations; each score is computed against
# every annotation and averaged. mIoU uses Hungarian matching between the
# predicted regions and the GT regions (cluster ids are arbitrary).
# Boundary F matches boundary pixels within a tolerance of 2 px.

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

TOL_PX = 2   # boundary tolerance in pixels


def _contingency(pred, gt):
    # joint histogram: rows = predicted regions, cols = GT regions
    p_ids, p_inv = np.unique(pred, return_inverse=True)
    g_ids, g_inv = np.unique(gt, return_inverse=True)
    p_inv = p_inv.reshape(-1)   # numpy >= 2.0 keeps the input shape here
    g_inv = g_inv.reshape(-1)
    joint = np.bincount(p_inv * len(g_ids) + g_inv,
                        minlength=len(p_ids) * len(g_ids))
    return joint.reshape(len(p_ids), len(g_ids))


def _boundary(labels):
    # a pixel is on the boundary when a 4-neighbour has a different label
    b = np.zeros(labels.shape, dtype=bool)
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    b[1:, :]  |= labels[:-1, :] != labels[1:, :]
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:, 1:]  |= labels[:, :-1] != labels[:, 1:]
    return b


def _dilate(mask, r):
    # binary dilation with an elliptical kernel (tolerance zone)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def miou_single(pred, gt):
    # Hungarian matching, mean IoU over the matched pairs
    joint = _contingency(pred, gt)
    p_areas = joint.sum(axis=1)
    g_areas = joint.sum(axis=0)
    union = p_areas[:, None] + g_areas[None, :] - joint
    iou = np.where(union > 0, joint / np.maximum(union, 1), 0.0)

    rows, cols = linear_sum_assignment(-iou)
    if len(rows) == 0:
        return 0.0
    return float(iou[rows, cols].mean())


def boundary_f_single(pred, gt, tol_px=TOL_PX):
    # precision/recall of boundary pixels inside the tolerance zone
    pb = _boundary(pred)
    gb = _boundary(gt)
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0
    precision = float((pb & _dilate(gb, tol_px)).sum()) / float(pb.sum())
    recall = float((gb & _dilate(pb, tol_px)).sum()) / float(gb.sum())
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_image(pred, gt_labels):
    # average every metric over all human annotations
    if len(gt_labels) == 0:
        return {"miou": np.nan, "ari": np.nan, "bf": np.nan,
                "n_gt": 0, "n_regions": int(len(np.unique(pred)))}

    mious, aris, bfs = [], [], []
    for gt in gt_labels:
        mious.append(miou_single(pred, gt))
        aris.append(adjusted_rand_score(gt.reshape(-1), pred.reshape(-1)))
        bfs.append(boundary_f_single(pred, gt))
    return {"miou": float(np.mean(mious)),
            "ari": float(np.mean(aris)),
            "bf": float(np.mean(bfs)),
            "n_gt": len(gt_labels),
            "n_regions": int(len(np.unique(pred)))}
