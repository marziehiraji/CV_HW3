# HW3 — Image Segmentation with Unsupervised Clustering (BSDS500)

Every BSDS500 image is split into k regions by four unsupervised clustering
methods. The hyper-parameters (k, lambda) are tuned on the validation split
only, and the final numbers come from the held-out test split, scored
against the human annotations with mIoU (Hungarian matching), ARI and
Boundary F-score.

## Setup

```
pip install -r requirements.txt
```

Python 3.12 (numpy 2.1.3, scikit-learn 1.5.2, scipy 1.14.1,
opencv-python 4.13.0, pandas 2.2.3, matplotlib 3.9.2).

## Dataset

```
python3 download_data.py
```

Downloads the official BSDS500 archive (~70 MB) into `data/`, extracts it
into `data/bsds500/` and checks the official split sizes
(train 200 / val 100 / test 200). Re-running it does nothing if the dataset
is already there. Options: `--archive PATH` (offline copy), `--url URL`,
`--force`. The archive size and sha256 are checked after download.

`run_pipeline.py` runs the same download automatically on first use, so a
fresh checkout works without any manual step. BSDS500 is free for research
use; the dataset is kept out of git (see `.gitignore`).

## Run

```
python3 run_pipeline.py                    # selection -> test evaluation -> figures
python3 run_pipeline.py --skip-selection   # reuse results/selection.json
python3 run_pipeline.py --k 6 --lambda-cpp 2.0 --skip-selection
python3 run_pipeline.py --skip-selection --test-limit 40   # quick check
```

Outputs go to `results/`: `metrics.csv` (one row per image and method),
`metrics_summary.csv`, `selection.json`, `figures/`, `processed/`
(colour-coded segmentations of the example images) and `pipeline.log`.

## Notes

- Seed 42 everywhere (numpy `default_rng`, sklearn `random_state`); the
  methods are deterministic given the seed.
- Images are resized so the longer side is 240 px; ground truth is resized
  with nearest-neighbour interpolation.
- Features: Lab scaled to [0, 1]; the colour+position methods append
  lambda * (x, y).
- GMM and Ward are fitted on a seeded random subsample of 8000 pixels and
  every pixel is assigned to the nearest cluster centroid.
- Each prediction is scored against every human annotation and the scores
  are averaged; boundary F uses a tolerance of 2 px.
- The sweeps (mean ARI on a 30-image validation subset) picked k = 6 and
  lambda = 2.0; see `results/selection.json`.

## Methods

- `kmeans_color` — K-Means on Lab only
- `kmeans_color_pos` — K-Means on Lab + lambda * (x, y)
- `gmm_color_pos` — diagonal-covariance GMM on Lab + lambda * (x, y)
- `ward_color_pos` — Ward linkage on Lab + lambda * (x, y)

## Reports

- `report/HW3_ImageSegmentation_Report.pdf` / `.docx` (English)
- `report/HW3_گزارش_بخش‌بندی_تصویر.pdf` / `.docx` (فارسی)

## Files

```
download_data.py    dataset bootstrap (download -> data/, extract, verify)
run_pipeline.py     selection -> evaluation -> figures
src/prepare_data.py dataset loading, ground-truth parsing, resize policy
src/segmentation.py the four clustering methods + feature construction
src/evaluation.py   mIoU (Hungarian), ARI, boundary F
src/viz.py          figures
tools/              scripts that build the reports (PDF/DOCX)
```
