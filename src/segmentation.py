# Segmentation methods for HW3.
#
# Features are CIE-Lab colours scaled to [0, 1], optionally plus the pixel
# position (x, y) scaled to [0, 1] and multiplied by lambda (spatial weight).
# lambda = 0 means colour-only clustering, larger lambda gives more compact
# regions. All randomness uses seed 42.

import time

import cv2
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

RANDOM_SEED = 42
KMEANS_N_INIT = 4
KMEANS_MAX_ITER = 300
GMM_MAX_ITER = 200
MAX_FIT_SAMPLES = 8000   # GMM / Ward are fitted on a seeded subsample of this size


class SegmentationResult:
    def __init__(self, labels, runtime_s, n_regions):
        self.labels = labels          # H x W int label map
        self.runtime_s = runtime_s    # fit + predict time in seconds
        self.n_regions = n_regions


def color_features(img_rgb):
    # Lab scaled to [0, 1]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] /= 100.0
    lab[..., 1] = (lab[..., 1] + 127.0) / 255.0
    lab[..., 2] = (lab[..., 2] + 127.0) / 255.0
    return lab


def build_features(img_rgb, lam=0.0):
    # N x D feature matrix; lam = 0 -> colour only (D = 3)
    h, w = img_rgb.shape[:2]
    color = color_features(img_rgb).reshape(-1, 3)
    if lam <= 0.0:
        return color
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32),
                         np.arange(w, dtype=np.float32), indexing="ij")
    x = (xs / max(w - 1, 1)).reshape(-1, 1)
    y = (ys / max(h - 1, 1)).reshape(-1, 1)
    return np.hstack([color, lam * x, lam * y]).astype(np.float32)


def _fit_subsample(X, seed=RANDOM_SEED):
    # random subsample of at most 8000 pixels, used to fit GMM and Ward
    n = X.shape[0]
    if n <= MAX_FIT_SAMPLES:
        return np.ascontiguousarray(X)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=MAX_FIT_SAMPLES, replace=False)
    return np.ascontiguousarray(X[idx])


def _kmeans(X, k, seed):
    km = KMeans(n_clusters=k, init="k-means++", n_init=KMEANS_N_INIT,
                max_iter=KMEANS_MAX_ITER, algorithm="lloyd", random_state=seed)
    return km.fit_predict(X)


def _result(labels, h, w, dt):
    return SegmentationResult(labels.reshape(h, w).astype(np.int32), dt,
                              int(len(np.unique(labels))))


def kmeans_color(img_rgb, k, seed=RANDOM_SEED):
    # K-Means on colour only
    h, w = img_rgb.shape[:2]
    X = build_features(img_rgb, lam=0.0)
    t0 = time.perf_counter()
    labels = _kmeans(X, k, seed)
    return _result(labels, h, w, time.perf_counter() - t0)


def kmeans_color_pos(img_rgb, k, lam=0.5, seed=RANDOM_SEED):
    # K-Means on colour + position
    h, w = img_rgb.shape[:2]
    X = build_features(img_rgb, lam=lam)
    t0 = time.perf_counter()
    labels = _kmeans(X, k, seed)
    return _result(labels, h, w, time.perf_counter() - t0)


def gmm_color_pos(img_rgb, k, lam=0.5, seed=RANDOM_SEED):
    # Gaussian mixture fitted on a subsample, every pixel by posterior argmax
    h, w = img_rgb.shape[:2]
    X = build_features(img_rgb, lam=lam)
    X_sub = _fit_subsample(X, seed)
    t0 = time.perf_counter()
    gm = GaussianMixture(n_components=k, covariance_type="diag",
                         max_iter=GMM_MAX_ITER, n_init=2,
                         random_state=seed, reg_covar=1e-4)
    gm.fit(X_sub)
    labels = gm.predict(X)
    return _result(labels, h, w, time.perf_counter() - t0)


def ward_color_pos(img_rgb, k, lam=0.5, seed=RANDOM_SEED):
    # Ward linkage on a subsample, cut at k clusters; AgglomerativeClustering
    # has no predict(), so every pixel gets the nearest cluster centroid
    h, w = img_rgb.shape[:2]
    X = build_features(img_rgb, lam=lam)
    X_sub = _fit_subsample(X, seed)
    t0 = time.perf_counter()
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
    sub_labels = ward.fit_predict(X_sub)

    centroids = np.vstack([X_sub[sub_labels == c].mean(axis=0)
                           for c in range(k)])
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(d2, axis=1)
    return _result(labels, h, w, time.perf_counter() - t0)


METHODS = {
    "kmeans_color":     lambda img, k, lam, seed: kmeans_color(img, k, seed),
    "kmeans_color_pos": lambda img, k, lam, seed: kmeans_color_pos(img, k, lam, seed),
    "gmm_color_pos":    lambda img, k, lam, seed: gmm_color_pos(img, k, lam, seed),
    "ward_color_pos":   lambda img, k, lam, seed: ward_color_pos(img, k, lam, seed),
}
