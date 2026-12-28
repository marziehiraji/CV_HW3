# BSDS500 dataset loading: extraction check, split loading, ground-truth
# parsing. Every image (and every ground-truth map) is resized so the longer
# side is 240 px; ground truth uses nearest-neighbour interpolation so the
# labels stay integer region ids. Official split sizes: 200/100/200.

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

WORK_LONG_SIDE = 240


class BSDSImage:
    """One image with all its human ground-truth segmentations."""

    def __init__(self, image_id, image_rgb, gt_labels):
        self.image_id = image_id        # e.g. "106025"
        self.image_rgb = image_rgb      # H x W x 3 uint8 (resized)
        self.gt_labels = gt_labels      # list of H x W int label maps


def _import_downloader():
    # download_data.py sits in the project root (this file is in src/)
    proj_root = Path(__file__).resolve().parents[1]
    if str(proj_root) not in sys.path:
        sys.path.insert(0, str(proj_root))
    import download_data
    return download_data


def ensure_dataset(data_root):
    """Return .../BSR/BSDS500, extracting or downloading the data if needed."""
    data_root = Path(data_root)
    bsds_dir = data_root / "BSR" / "BSDS500"
    images_root = bsds_dir / "data" / "images"
    if (images_root / "test").is_dir():
        return bsds_dir

    # the archive may already sit in data_root or next to it (data/)
    archive = None
    for cand in (data_root / "BSR_bsds500.tgz",
                 data_root.parent / "BSR_bsds500.tgz"):
        if cand.exists() and cand.stat().st_size > 10_000_000:
            archive = cand
            break

    dl = _import_downloader()
    if archive is not None:
        print(f"[prepare_data] extracting {archive} -> {data_root}")
        dl.verify_archive(archive)
        dl.extract_archive(archive, data_root)
    else:
        # nothing local: download_data.py fetches it into the project's data/
        dl.ensure()
        if not (images_root / "test").is_dir():
            # custom --data-root: reuse the archive downloaded into data/
            print(f"[prepare_data] extracting {dl.ARCHIVE_PATH} -> {data_root}")
            dl.extract_archive(dl.ARCHIVE_PATH, data_root)

    if not (images_root / "test").is_dir():
        raise RuntimeError("BSDS500 is missing, run: python3 download_data.py")
    return bsds_dir


def resize_image(img_rgb, long_side=WORK_LONG_SIDE):
    h, w = img_rgb.shape[:2]
    scale = long_side / max(h, w)
    size = (int(round(w * scale)), int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img_rgb, size, interpolation=interp)


def resize_labels(labels, size_hw):
    return cv2.resize(labels.astype(np.int32), (size_hw[1], size_hw[0]),
                      interpolation=cv2.INTER_NEAREST)


def load_gt_mat(gt_path, size_hw):
    """One ground-truth .mat -> list of label maps (one per annotator)."""
    mat = loadmat(str(gt_path))
    gt = mat["groundTruth"][0]
    anns = []
    for i in range(gt.shape[0]):
        seg = gt[i][0, 0]["Segmentation"]
        anns.append(resize_labels(np.asarray(seg), size_hw))
    return anns


def load_split(data_root, split):
    """Load one split ('train' | 'val' | 'test') as BSDSImage items."""
    bsds_dir = ensure_dataset(data_root)
    img_dir = bsds_dir / "data" / "images" / split
    gt_dir = bsds_dir / "data" / "groundTruth" / split

    items = []
    for jpg in sorted(img_dir.glob("*.jpg")):
        bgr = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = resize_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        size = rgb.shape[:2]
        gt_path = gt_dir / f"{jpg.stem}.mat"
        gt = load_gt_mat(gt_path, size) if gt_path.exists() else []
        items.append(BSDSImage(jpg.stem, rgb, gt))
    return items


def split_sizes(data_root):
    bsds_dir = ensure_dataset(data_root)
    out = {}
    for split in ("train", "val", "test"):
        out[split] = len(list((bsds_dir / "data" / "images" / split).glob("*.jpg")))
    return out
