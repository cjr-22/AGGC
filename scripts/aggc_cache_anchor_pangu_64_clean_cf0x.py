#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean 64-anchor Pangu graph cache builder for DICHASUS cf0x.

Purpose
-------
Keep the downstream-effective improvement over the Pangu baseline, but remove
historical QC/experiment clutter from the cache builder.

Graph construction is train-only:
  1. load calibrated time-domain CSI, position and timestamp;
  2. select a fixed-width tap window, adaptive by energy by default;
  3. split train/test before graph construction;
  4. compute train ADP dissimilarity;
  5. estimate global Pangu gamma;
  6. select 64 train coordinate anchors for local gamma calibration and as a
     proxy gate for suspicious temporal shortcuts;
  7. build kNN graph from

        D(i,j) = min(D_adp(i,j),
                     max(lambda_ij * sqrt(rho_i*rho_j),
                         sqrt(gamma_i*gamma_j) * |dt|))

The train/test split is performed before graph construction to ensure a strict
inductive protocol.

The cache is compatible with the dual-head training scripts:
  - csi_time_domain_train.npy
  - groundtruth_positions_train.npy
  - geodesic_soft_peak_train.npy
  - csi_time_domain_test.npy
  - groundtruth_positions_test.npy
  - metadata_anchor_pangu_clean.json with adaptive_pangu_info.anchor_indices
"""

import gc
import json
import multiprocessing as mp
import os
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from scipy.sparse import csr_matrix, save_npz
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm


# =============================================================================
# Config
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def display_path(path):
    if not path:
        return "None"
    try:
        path_str = os.fspath(path)
    except TypeError:
        return "None"
    if path_str.lower() == "nan":
        return "None"
    if path_str.startswith("<external_path>/"):
        return path_str
    project_prefixes = ("data/", "cache/", "outputs/", "scripts/", "results/")
    if path_str.startswith(project_prefixes):
        return path_str
    path_obj = Path(path).expanduser().resolve()
    try:
        return str(path_obj.relative_to(PROJECT_ROOT))
    except ValueError:
        name = path_obj.name or "path"
        return f"<external_path>/{name}"


DATA_ROOT = os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data" / "dichasus_cf0x"))
INPUTPATHS = [
    {
        "tfrecords": os.path.join(DATA_ROOT, "dichasus-cf02.tfrecords"),
        "offsets": os.path.join(DATA_ROOT, "reftx-offsets-dichasus-cf02.json"),
    },
    {
        "tfrecords": os.path.join(DATA_ROOT, "dichasus-cf03.tfrecords"),
        "offsets": os.path.join(DATA_ROOT, "reftx-offsets-dichasus-cf03.json"),
    },
    {
        "tfrecords": os.path.join(DATA_ROOT, "dichasus-cf04.tfrecords"),
        "offsets": os.path.join(DATA_ROOT, "reftx-offsets-dichasus-cf04.json"),
    },
]
CACHE_DIR = os.environ.get("CACHE_DIR", str(PROJECT_ROOT / "cache" / "aggc_cf0x"))

SHARD_NUM = int(os.environ.get("SHARD_NUM", "4"))
SHARD_INDEX = int(os.environ.get("SHARD_INDEX", "0"))
_MAX_CAP = int(os.environ.get("MAX_SAMPLES_AFTER_SHARD", "-1"))
MAX_SAMPLES_AFTER_SHARD: Optional[int] = None if _MAX_CAP <= 0 else _MAX_CAP

TEST_RATIO = float(os.environ.get("TEST_RATIO", "0.20"))
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
SPLIT_MODE = os.environ.get("SPLIT_MODE", "random")

TAP_MODE = os.environ.get("TAP_MODE", "adaptive").lower()  # adaptive or fixed
TAP_START = int(os.environ.get("TAP_START", "507"))
TAP_STOP = int(os.environ.get("TAP_STOP", "520"))
TAP_WIDTH = int(os.environ.get("TAP_WIDTH", str(TAP_STOP - TAP_START)))
TAP_EST_BATCH_SIZE = int(os.environ.get("TAP_EST_BATCH_SIZE", "128"))
_TAP_EST_CAP = int(os.environ.get("TAP_EST_MAX_SAMPLES", "-1"))
TAP_EST_MAX_SAMPLES: Optional[int] = None if _TAP_EST_CAP <= 0 else _TAP_EST_CAP

N_NEIGHBORS = int(os.environ.get("N_NEIGHBORS", "20"))
DIJKSTRA_CHUNK_SIZE = int(os.environ.get("DIJKSTRA_CHUNK_SIZE", "512"))
ADP_MAX_WORKERS = int(os.environ.get("ADP_MAX_WORKERS", str(min(16, max(1, mp.cpu_count() - 1)))))

ANCHOR_COUNT = int(os.environ.get("ANCHOR_COUNT", "64"))
ANCHOR_SELECTION = os.environ.get("ANCHOR_SELECTION", "coord_fps_seeded")
ANCHOR_SEED = int(os.environ.get("ANCHOR_SEED", str(SPLIT_SEED)))
ANCHOR_INTERP_K = int(os.environ.get("ANCHOR_INTERP_K", "8"))
LOCAL_SCALE_K = int(os.environ.get("LOCAL_SCALE_K", "10"))
AP_LAMBDA_LB = float(os.environ.get("AP_LAMBDA_LB", "0.55"))
AP_USE_PROXY_GATE = os.environ.get("AP_USE_PROXY_GATE", "1") != "0"
AP_PROXY_DIST_Q = float(os.environ.get("AP_PROXY_DIST_Q", "0.70"))
AP_PROXY_CONF_Q = float(os.environ.get("AP_PROXY_CONF_Q", "0.25"))
AP_LAMBDA_UNTRUST = float(os.environ.get("AP_LAMBDA_UNTRUST", "0.95"))
AP_GAMMA_LOCAL_BLEND = float(os.environ.get("AP_GAMMA_LOCAL_BLEND", "0.45"))
AP_GAMMA_CLIP_GLOBAL_LOW = float(os.environ.get("AP_GAMMA_CLIP_GLOBAL_LOW", "0.55"))
AP_GAMMA_CLIP_GLOBAL_HIGH = float(os.environ.get("AP_GAMMA_CLIP_GLOBAL_HIGH", "1.75"))
LOCALGAMMA_ANCHOR_K = int(os.environ.get("LOCALGAMMA_ANCHOR_K", "8"))
LOCALGAMMA_PAIR_PHYS_Q = float(os.environ.get("LOCALGAMMA_PAIR_PHYS_Q", "0.65"))
LOCALGAMMA_PAIR_DT_Q = float(os.environ.get("LOCALGAMMA_PAIR_DT_Q", "0.85"))

AP_GLOBAL_TIME_THRESHOLD = float(os.environ.get("AP_GLOBAL_TIME_THRESHOLD", "2.0"))
AP_GLOBAL_HIST_BINS = int(os.environ.get("AP_GLOBAL_HIST_BINS", "1500"))
AP_GLOBAL_HIST_MIN = float(os.environ.get("AP_GLOBAL_HIST_MIN", "0.0"))
AP_GLOBAL_HIST_MAX = float(os.environ.get("AP_GLOBAL_HIST_MAX", "50.0"))
ROW_CHUNK = int(os.environ.get("ROW_CHUNK", "384"))

RUN_DIAGNOSTICS = os.environ.get("RUN_DIAGNOSTICS", "1") != "0"
DIAG_SEED = int(os.environ.get("DIAG_SEED", "42"))
DIAG_MAX_POINTS = int(os.environ.get("DIAG_MAX_POINTS", "3000"))
DIAG_NUM_PAIRS = int(os.environ.get("DIAG_NUM_PAIRS", "200000"))
DIAG_K = int(os.environ.get("DIAG_K", "10"))
SAVE_GRAPH = os.environ.get("SAVE_GRAPH", "1") != "0"
SAVE_ADP_DISTANCE = os.environ.get("SAVE_ADP_DISTANCE", "0") == "1"

ASSIGNMENTS = [
    [0, 13, 31, 29, 3, 7, 1, 12],
    [30, 26, 21, 25, 24, 8, 22, 15],
    [28, 5, 10, 14, 6, 2, 16, 18],
    [19, 4, 23, 17, 20, 11, 9, 27],
]
ANTENNACOUNT = int(np.sum([len(a) for a in ASSIGNMENTS]))


# =============================================================================
# Small utilities
# =============================================================================
def robust_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def robust_scale(vals, qlo=0.20, qhi=0.80, eps=1e-6):
    vals = np.asarray(vals, dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0, 0.0, 1.0
    lo = float(np.quantile(vals, qlo))
    hi = float(np.quantile(vals, qhi))
    return lo, hi, 0.5 * (lo + hi), max((hi - lo) / 4.0, eps)


def positive_median(x: np.ndarray, eps=1e-8) -> float:
    vals = np.asarray(x)
    vals = vals[np.isfinite(vals) & (vals > eps)]
    return float(np.median(vals)) if vals.size else 1.0


# =============================================================================
# Data loading
# =============================================================================
def load_calibrated_time_domain(path: str, offset_path: str, tap_start: Optional[int], tap_stop: Optional[int]) -> tf.data.Dataset:
    with open(offset_path, "r", encoding="utf-8") as f:
        offsets = json.load(f)

    def parse_record(proto):
        record = tf.io.parse_single_example(
            proto,
            {
                "csi": tf.io.FixedLenFeature([], tf.string, default_value=""),
                "pos-tachy": tf.io.FixedLenFeature([], tf.string, default_value=""),
                "time": tf.io.FixedLenFeature([], tf.float32, default_value=0.0),
            },
        )
        csi = tf.ensure_shape(tf.io.parse_tensor(record["csi"], out_type=tf.float32), (ANTENNACOUNT, 1024, 2))
        csi = tf.complex(csi[:, :, 0], csi[:, :, 1])
        csi = tf.signal.fftshift(csi, axes=1)
        pos = tf.ensure_shape(tf.io.parse_tensor(record["pos-tachy"], out_type=tf.float64), (3,))
        return csi, pos[:2], tf.ensure_shape(record["time"], ())

    def calibrate(csi, pos, timestamp):
        n_sub = tf.shape(csi)[1]
        phase_axis = 2 * np.pi * tf.range(n_sub, dtype=tf.float32) / tf.cast(n_sub, tf.float32)
        sto_offset = tf.tensordot(tf.constant(offsets["sto"], dtype=tf.float32), phase_axis, axes=0)
        cpo_offset = tf.tensordot(tf.constant(offsets["cpo"], dtype=tf.float32), tf.ones(n_sub, dtype=tf.float32), axes=0)
        csi = csi * tf.exp(tf.complex(0.0, sto_offset + cpo_offset))
        return csi, pos, timestamp

    def to_time_domain(csi, pos, timestamp):
        csi = tf.signal.fftshift(tf.signal.ifft(tf.signal.fftshift(csi, axes=1)), axes=1)
        return csi, pos, timestamp

    def cut_taps(csi, pos, timestamp):
        if tap_start is None or tap_stop is None:
            return csi, pos, timestamp
        return csi[:, tap_start:tap_stop], pos, timestamp

    def group_antennas(csi, pos, timestamp):
        csi = tf.stack([tf.gather(csi, antenna_indices) for antenna_indices in ASSIGNMENTS])
        return csi, pos, timestamp

    ds = tf.data.TFRecordDataset(path)
    ds = ds.map(parse_record, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(calibrate, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(to_time_domain, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(cut_taps, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(group_antennas, num_parallel_calls=tf.data.AUTOTUNE)
    return ds


def estimate_adaptive_tap_window(inputpaths, shard_num, shard_index, width, batch_size, max_samples):
    full_ds = load_calibrated_time_domain(inputpaths[0]["tfrecords"], inputpaths[0]["offsets"], None, None)
    for item in inputpaths[1:]:
        full_ds = full_ds.concatenate(load_calibrated_time_domain(item["tfrecords"], item["offsets"], None, None))
    ds = full_ds.shard(shard_num, shard_index)

    energy = np.zeros(1024, dtype=np.float64)
    n_seen = 0
    t0 = time.time()
    for csi, *_ in tqdm(ds.batch(batch_size), desc="Adaptive tap energy"):
        arr = csi.numpy()
        if max_samples is not None:
            arr = arr[: max(0, max_samples - n_seen)]
            if arr.shape[0] == 0:
                break
        energy += np.sum(np.abs(arr) ** 2, axis=tuple(range(arr.ndim - 1))).astype(np.float64)
        n_seen += int(arr.shape[0])
        if max_samples is not None and n_seen >= max_samples:
            break
    if n_seen == 0:
        raise RuntimeError("No samples for adaptive tap estimation.")

    width = int(max(1, min(width, 1024)))
    window_energy = np.convolve(energy, np.ones(width, dtype=np.float64), mode="valid")
    start = int(np.argmax(window_energy))
    stop = int(start + width)
    info = {
        "mode": "adaptive_energy_argmax",
        "selected_start": start,
        "selected_stop": stop,
        "width": width,
        "peak_tap": int(np.argmax(energy)),
        "samples_used": int(n_seen),
        "runtime_s": float(time.time() - t0),
        "selected_window_energy_ratio": float(window_energy[start] / max(np.sum(energy), 1e-12)),
    }
    print("[TapSelect]", json.dumps(info, indent=2, ensure_ascii=False))
    return start, stop, info


def load_dataset(inputpaths, shard_num, shard_index, max_samples_after_shard, tap_start, tap_stop):
    full_ds = load_calibrated_time_domain(inputpaths[0]["tfrecords"], inputpaths[0]["offsets"], tap_start, tap_stop)
    for item in inputpaths[1:]:
        full_ds = full_ds.concatenate(load_calibrated_time_domain(item["tfrecords"], item["offsets"], tap_start, tap_stop))
    ds = full_ds.shard(shard_num, shard_index)

    csi_list, pos_list, ts_list = [], [], []
    t0 = time.time()
    for csi, pos, timestamp in tqdm(ds.batch(1000), desc="TFRecord -> NumPy"):
        csi_list.append(csi.numpy())
        pos_list.append(pos.numpy())
        ts_list.append(timestamp.numpy())
    if not csi_list:
        raise RuntimeError("No samples loaded.")
    csi_all = np.concatenate(csi_list).astype(np.complex64)
    pos_all = np.concatenate(pos_list).astype(np.float32)
    ts_all = np.concatenate(ts_list).astype(np.float32)

    if max_samples_after_shard is not None and len(csi_all) > max_samples_after_shard:
        idx = np.linspace(0, len(csi_all) - 1, max_samples_after_shard).astype(np.int64)
        csi_all, pos_all, ts_all = csi_all[idx], pos_all[idx], ts_all[idx]
        print(f"[Load] applied MAX_SAMPLES_AFTER_SHARD={max_samples_after_shard}")
    print(f"[Load] elapsed={time.time() - t0:.2f}s")
    print("[Load] CSI:", csi_all.shape, csi_all.dtype)
    print("[Load] POS:", pos_all.shape, pos_all.dtype)
    print("[Load] TIME:", ts_all.shape, ts_all.dtype)
    return csi_all, pos_all, ts_all


def train_test_split(num_samples, timestamps, test_ratio, seed, mode):
    n_test = int(round(num_samples * test_ratio))
    n_test = max(1, min(n_test, num_samples - 1))
    if mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(num_samples)
        test_idx = np.sort(perm[:n_test]).astype(np.int64)
        train_idx = np.sort(perm[n_test:]).astype(np.int64)
    elif mode == "time_contiguous":
        order = np.argsort(timestamps)
        test_idx = np.sort(order[-n_test:]).astype(np.int64)
        train_idx = np.sort(order[:-n_test]).astype(np.int64)
    else:
        raise ValueError(f"Unsupported SPLIT_MODE={mode}")
    assert np.intersect1d(train_idx, test_idx).size == 0
    return train_idx, test_idx


# =============================================================================
# ADP
# =============================================================================
_GLOBAL_CSI_FOR_ADP = None


def _init_adp_worker(csi_array):
    global _GLOBAL_CSI_FOR_ADP
    _GLOBAL_CSI_FOR_ADP = csi_array


def _adp_row_worker(index):
    x = _GLOBAL_CSI_FOR_ADP
    h = x[index]
    w = x[index:]
    dot = np.abs(np.einsum("bmt,lbmt->lbt", np.conj(h), w, optimize="optimal")) ** 2
    nh = np.einsum("bmt,bmt->bt", h, np.conj(h), optimize="optimal")
    nw = np.einsum("lbmt,lbmt->lbt", w, np.conj(w), optimize="optimal")
    dis = 1.0 - dot / np.maximum(np.real(nh * nw), 1e-12)
    dis = np.sum(np.maximum(dis, 0.0), axis=(1, 2))
    return index, dis.astype(np.float32)


def compute_adp_dissimilarity_matrix(csi_train, workers):
    n = int(csi_train.shape[0])
    dist = np.zeros((n, n), dtype=np.float32)
    workers = max(1, min(int(workers), n))
    print(f"[ADP] Computing ADP matrix: N={n}, workers={workers}")
    if workers == 1:
        _init_adp_worker(csi_train)
        for i, row in tqdm(map(_adp_row_worker, range(n)), total=n, desc="ADP rows"):
            dist[i, i:] = row
            dist[i:, i] = row
    else:
        with mp.Pool(processes=workers, initializer=_init_adp_worker, initargs=(csi_train,)) as pool:
            for i, row in tqdm(pool.imap_unordered(_adp_row_worker, range(n), chunksize=1), total=n, desc="ADP rows"):
                dist[i, i:] = row
                dist[i:, i] = row
    np.fill_diagonal(dist, 0.0)
    return dist


# =============================================================================
# Graph and anchor helpers
# =============================================================================
def make_undirected_min_graph(rows, cols, data, n):
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    data = np.asarray(data, dtype=np.float32)
    mask = rows != cols
    rows, cols, data = rows[mask], cols[mask], data[mask]
    a = np.minimum(rows, cols)
    b = np.maximum(rows, cols)
    key = a * np.int64(n) + b
    order = np.lexsort((data, key))
    key_sorted = key[order]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = key_sorted[1:] != key_sorted[:-1]
    a_u, b_u, d_u = a[order][keep], b[order][keep], data[order][keep]
    rr = np.concatenate([a_u, b_u])
    cc = np.concatenate([b_u, a_u])
    dd = np.concatenate([d_u, d_u]).astype(np.float32)
    return csr_matrix((dd, (rr, cc)), shape=(n, n), dtype=np.float32)


def knn_indices_from_precomputed(D: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    W = D.astype(np.float32, copy=True)
    np.fill_diagonal(W, np.inf)
    k_eff = min(max(1, int(k)), D.shape[0] - 1)
    idx = np.argpartition(W, kth=k_eff - 1, axis=1)[:, :k_eff]
    row = np.arange(D.shape[0])[:, None]
    vals = W[row, idx]
    order = np.argsort(vals, axis=1)
    return np.take_along_axis(idx, order, axis=1).astype(np.int64), np.take_along_axis(vals, order, axis=1).astype(np.float32)


def compute_local_scales(D: np.ndarray, k_scale: int) -> np.ndarray:
    _, vals = knn_indices_from_precomputed(D, k_scale)
    return np.maximum(vals[:, -1].astype(np.float32), 1e-8)


def farthest_point_sampling_seeded(points: np.ndarray, m: int, seed: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    m = int(max(1, min(m, n)))
    if m >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = np.zeros(m, dtype=np.int64)
    dist = np.full(n, np.inf, dtype=np.float64)
    selected[0] = int(rng.integers(0, n))
    for i in range(1, m):
        last = points[selected[i - 1]]
        dist = np.minimum(dist, np.linalg.norm(points - last, axis=1))
        selected[i] = int(np.argmax(dist))
    return np.sort(selected).astype(np.int64)


def select_anchor_indices(pos_train: np.ndarray) -> np.ndarray:
    count = int(max(1, min(ANCHOR_COUNT, len(pos_train))))
    if ANCHOR_SELECTION == "random":
        rng = np.random.default_rng(ANCHOR_SEED)
        return np.sort(rng.choice(len(pos_train), size=count, replace=False).astype(np.int64))
    if ANCHOR_SELECTION == "coord_fps_seeded":
        return farthest_point_sampling_seeded(pos_train, count, ANCHOR_SEED)
    raise ValueError(f"Unsupported ANCHOR_SELECTION={ANCHOR_SELECTION}")


def build_anchor_proxy_positions(D_adp: np.ndarray, pos_train: np.ndarray, anchor_idx: np.ndarray):
    k = int(max(1, min(ANCHOR_INTERP_K, len(anchor_idx))))
    D_to_anchor = D_adp[:, anchor_idx].astype(np.float32)
    nn = np.argpartition(D_to_anchor, kth=k - 1, axis=1)[:, :k]
    row = np.arange(D_to_anchor.shape[0])[:, None]
    vals = D_to_anchor[row, nn]
    order = np.argsort(vals, axis=1)
    nn = np.take_along_axis(nn, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)

    med = np.median(vals[:, -1]) + 1e-8
    tau = np.maximum(vals[:, -1:], med * 0.25) + 1e-8
    w = np.exp(-vals / tau)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    proxy = np.einsum("nk,nkd->nd", w, pos_train[anchor_idx[nn]], optimize=True).astype(np.float32)

    nearest = vals[:, 0]
    _, _, mid, scale = robust_scale(nearest)
    conf = (1.0 - robust_sigmoid((nearest - mid) / max(scale, 1e-6))).astype(np.float32)
    return proxy, conf, {
        "interp_k": int(k),
        "anchor_dist_p50": float(np.quantile(nearest, 0.50)),
        "anchor_dist_p90": float(np.quantile(nearest, 0.90)),
        "proxy_conf_p50": float(np.quantile(conf, 0.50)),
    }


def estimate_pangu_global_gamma(D_adp: np.ndarray, timestamps: np.ndarray) -> Tuple[float, Dict[str, object]]:
    ts = np.asarray(timestamps, dtype=np.float32)
    time_dist = np.abs(np.subtract.outer(ts, ts)).astype(np.float32)
    mask = (time_dist < AP_GLOBAL_TIME_THRESHOLD) & (time_dist > 0)
    ratios = D_adp[mask] / np.maximum(time_dist[mask], 1e-12)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if ratios.size < 100:
        nonzero = time_dist > 0
        ratios = D_adp[nonzero] / np.maximum(time_dist[nonzero], 1e-12)
        ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
        gamma = float(np.median(ratios)) if ratios.size else 1.0
        return gamma, {"method": "median_fallback", "valid_ratio_count": int(ratios.size), "gamma": gamma}

    occurrences, edges = np.histogram(ratios, range=(AP_GLOBAL_HIST_MIN, AP_GLOBAL_HIST_MAX), bins=AP_GLOBAL_HIST_BINS)
    centers = edges[:-1] + np.diff(edges) / 2.0
    max_bin = int(np.argmax(occurrences))
    if max_bin <= 1:
        gamma = float(np.median(ratios))
        method = "median_hist_boundary_fallback"
    else:
        min_threshold = np.quantile(occurrences[:max_bin], 0.5)
        threshold_bin = 0
        for b in range(max_bin - 1, -1, -1):
            if occurrences[b] < min_threshold:
                threshold_bin = b
                break
        gamma = float(centers[threshold_bin])
        method = "pangu_histogram_valley"
    if not np.isfinite(gamma) or gamma <= 0:
        gamma = float(np.median(ratios)) if ratios.size else 1.0
        method = "median_invalid_fallback"
    return gamma, {
        "method": method,
        "time_threshold": float(AP_GLOBAL_TIME_THRESHOLD),
        "valid_ratio_count": int(ratios.size),
        "ratio_p10": float(np.quantile(ratios, 0.10)),
        "ratio_p50": float(np.quantile(ratios, 0.50)),
        "ratio_p90": float(np.quantile(ratios, 0.90)),
        "gamma": float(gamma),
    }


def estimate_anchor_local_gamma(D_adp: np.ndarray, pos_train: np.ndarray, timestamps: np.ndarray, anchor_idx: np.ndarray):
    n = D_adp.shape[0]
    A = len(anchor_idx)
    if A < 3:
        return np.ones(n, dtype=np.float32), {"enabled": False, "reason": "too_few_anchors"}

    aa_i, aa_j = np.triu_indices(A, k=1)
    ai, aj = anchor_idx[aa_i], anchor_idx[aa_j]
    dt = np.abs(timestamps[ai].astype(np.float64) - timestamps[aj].astype(np.float64))
    dadp = D_adp[ai, aj].astype(np.float64)
    dphys = np.linalg.norm(pos_train[ai] - pos_train[aj], axis=1).astype(np.float64)
    valid = np.isfinite(dt) & np.isfinite(dadp) & np.isfinite(dphys) & (dt > 1e-8) & (dadp > 1e-12)
    if np.sum(valid) < 10:
        fallback = positive_median(D_adp[anchor_idx][:, anchor_idx]) / max(positive_median(dt[dt > 1e-8]), 1e-8)
        return np.full(n, fallback, dtype=np.float32), {"enabled": False, "reason": "fallback", "fallback_gamma": float(fallback)}

    dt_v, dadp_v, dphys_v = dt[valid], dadp[valid], dphys[valid]
    phys_thr = float(np.quantile(dphys_v, LOCALGAMMA_PAIR_PHYS_Q))
    dt_thr = float(np.quantile(dt_v, LOCALGAMMA_PAIR_DT_Q))
    good = (dphys_v <= phys_thr) & (dt_v <= dt_thr)
    if np.sum(good) < 10:
        good = np.ones_like(dt_v, dtype=bool)
    ratios_all = dadp_v[good] / np.maximum(dt_v[good], 1e-8)
    ratios_all = ratios_all[np.isfinite(ratios_all) & (ratios_all > 0)]
    global_anchor_gamma = float(np.median(ratios_all)) if ratios_all.size else 1.0
    lo = max(float(np.quantile(ratios_all, 0.05)) if ratios_all.size else global_anchor_gamma * 0.5, 1e-12)
    hi = max(float(np.quantile(ratios_all, 0.95)) if ratios_all.size else global_anchor_gamma * 2.0, lo * 1.01)

    ratio_mat = np.full((A, A), np.nan, dtype=np.float32)
    ratio = np.clip(dadp / np.maximum(dt, 1e-8), lo, hi).astype(np.float32)
    ratio_mat[aa_i, aa_j] = ratio
    ratio_mat[aa_j, aa_i] = ratio

    k_eff = int(max(3, min(LOCALGAMMA_ANCHOR_K, A)))
    D_to_anchor = D_adp[:, anchor_idx].astype(np.float32)
    nearest = np.argpartition(D_to_anchor, kth=k_eff - 1, axis=1)[:, :k_eff]
    gamma = np.empty(n, dtype=np.float32)
    for i in range(n):
        loc = nearest[i]
        vals = ratio_mat[np.ix_(loc, loc)]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        gamma[i] = float(np.median(vals)) if vals.size else global_anchor_gamma
    gamma = np.clip(gamma, lo, hi).astype(np.float32)
    return gamma, {
        "enabled": True,
        "anchor_count": int(A),
        "k_anchor": int(k_eff),
        "anchor_pair_gamma_p50": float(global_anchor_gamma),
        "gamma_p10": float(np.quantile(gamma, 0.10)),
        "gamma_p50": float(np.quantile(gamma, 0.50)),
        "gamma_p90": float(np.quantile(gamma, 0.90)),
        "ratio_clip_lo": float(lo),
        "ratio_clip_hi": float(hi),
        "phys_pair_threshold": float(phys_thr),
        "dt_pair_threshold": float(dt_thr),
    }


def blend_gamma_with_global(local_gamma: np.ndarray, global_gamma: float):
    g0 = max(float(global_gamma), 1e-12)
    lo = max(AP_GAMMA_CLIP_GLOBAL_LOW * g0, 1e-12)
    hi = max(AP_GAMMA_CLIP_GLOBAL_HIGH * g0, lo * 1.01)
    local = np.nan_to_num(local_gamma, nan=g0, posinf=hi, neginf=lo)
    local = np.clip(local, lo, hi)
    blend = float(np.clip(AP_GAMMA_LOCAL_BLEND, 0.0, 1.0))
    gamma = np.exp((1.0 - blend) * np.log(g0) + blend * np.log(np.maximum(local, 1e-12)))
    gamma = np.clip(gamma, lo, hi).astype(np.float32)
    return gamma, {
        "global_gamma": float(g0),
        "local_blend": blend,
        "clip_global_low": float(AP_GAMMA_CLIP_GLOBAL_LOW),
        "clip_global_high": float(AP_GAMMA_CLIP_GLOBAL_HIGH),
        "local_clipped_p50": float(np.quantile(local, 0.50)),
        "gamma_p10": float(np.quantile(gamma, 0.10)),
        "gamma_p50": float(np.quantile(gamma, 0.50)),
        "gamma_p90": float(np.quantile(gamma, 0.90)),
    }


def build_anchor_pangu_graph(D_adp: np.ndarray, pos_train: np.ndarray, timestamps: np.ndarray):
    n = D_adp.shape[0]
    anchor_idx = select_anchor_indices(pos_train)
    rho = compute_local_scales(D_adp, LOCAL_SCALE_K).astype(np.float32)
    gamma_global, global_gamma_info = estimate_pangu_global_gamma(D_adp, timestamps)
    if AP_GAMMA_LOCAL_BLEND > 0:
        gamma_anchor_raw, anchor_gamma_info = estimate_anchor_local_gamma(D_adp, pos_train, timestamps, anchor_idx)
        gamma_local, gamma_blend_info = blend_gamma_with_global(gamma_anchor_raw, gamma_global)
    else:
        gamma_local = np.full(n, float(gamma_global), dtype=np.float32)
        anchor_gamma_info = {"enabled": False, "reason": "disabled_in_clean_mainline"}
        gamma_blend_info = {"enabled": False, "global_gamma": float(gamma_global), "local_blend": 0.0}

    if AP_USE_PROXY_GATE:
        pos_proxy, proxy_conf, proxy_info = build_anchor_proxy_positions(D_adp, pos_train, anchor_idx)
        proxy_conf_thr = float(np.quantile(proxy_conf[np.isfinite(proxy_conf)], AP_PROXY_CONF_Q))
    else:
        pos_proxy, proxy_conf, proxy_info = None, None, {"enabled": False}
        proxy_conf_thr = 0.0

    ts = np.asarray(timestamps, dtype=np.float32)
    k_eff = min(max(1, N_NEIGHBORS), n - 1)
    rows_all, cols_all, vals_all = [], [], []
    temporal_win = 0
    lower_active = 0
    total = 0

    for start in tqdm(range(0, n, ROW_CHUNK), desc="AnchorPangu rows"):
        stop = min(n, start + ROW_CHUNK)
        rr = np.arange(start, stop, dtype=np.int64)
        D_spatial = D_adp[start:stop].astype(np.float32, copy=True)
        dt = np.abs(ts[start:stop, None] - ts[None, :]).astype(np.float32)
        gamma_ij = np.sqrt(np.maximum(gamma_local[start:stop, None] * gamma_local[None, :], 1e-24)).astype(np.float32)
        rho_ij = np.sqrt(np.maximum(rho[start:stop, None] * rho[None, :], 1e-12)).astype(np.float32)
        lambda_ij = np.full_like(rho_ij, AP_LAMBDA_LB, dtype=np.float32)

        if AP_USE_PROXY_GATE:
            proxy_dist = np.linalg.norm(pos_proxy[start:stop, None, :] - pos_proxy[None, :, :], axis=2).astype(np.float32)
            proxy_thr = np.quantile(proxy_dist, AP_PROXY_DIST_Q, axis=1, keepdims=True).astype(np.float32)
            conf_pair = np.minimum(proxy_conf[start:stop, None], proxy_conf[None, :]).astype(np.float32)
            lambda_ij[(proxy_dist > proxy_thr) | (conf_pair <= proxy_conf_thr)] = max(AP_LAMBDA_LB, AP_LAMBDA_UNTRUST)

        raw_time = gamma_ij * dt
        lower = lambda_ij * rho_ij
        bounded_time = np.maximum(lower, raw_time).astype(np.float32)
        fused = np.minimum(D_spatial, bounded_time).astype(np.float32)
        fused[np.arange(stop - start), rr] = np.inf

        finite_mask = np.isfinite(D_spatial)
        finite_mask[np.arange(stop - start), rr] = False
        total += int(np.sum(finite_mask))
        temporal_win += int(np.sum((bounded_time < D_spatial) & finite_mask))
        lower_active += int(np.sum((lower >= raw_time) & finite_mask))

        idx = np.argpartition(fused, kth=k_eff - 1, axis=1)[:, :k_eff]
        vals = np.take_along_axis(fused, idx, axis=1)
        order = np.argsort(vals, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        vals = np.take_along_axis(vals, order, axis=1)
        rows_all.append(np.repeat(rr, k_eff))
        cols_all.append(idx.reshape(-1).astype(np.int64))
        vals_all.append(vals.reshape(-1).astype(np.float32))

    graph = make_undirected_min_graph(np.concatenate(rows_all), np.concatenate(cols_all), np.concatenate(vals_all), n)
    info = {
        "method": "anchor_pangu_64_clean_local_gamma_rho_proxy",
        "important_note": "Train-only ADP+timestamp graph. Active improvements over baseline are sparse-anchor local gamma, RF-scale lower bound, and 64-anchor proxy gate.",
        "anchor_count": int(len(anchor_idx)),
        "anchor_selection": ANCHOR_SELECTION,
        "anchor_indices": anchor_idx.tolist(),
        "k": int(k_eff),
        "lambda_lb": float(AP_LAMBDA_LB),
        "use_proxy_gate": bool(AP_USE_PROXY_GATE),
        "lambda_untrust": float(AP_LAMBDA_UNTRUST),
        "temporal_win_ratio_all_pairs": float(temporal_win / max(total, 1)),
        "lower_bound_active_ratio_all_pairs": float(lower_active / max(total, 1)),
        "rho_p10": float(np.quantile(rho, 0.10)),
        "rho_p50": float(np.quantile(rho, 0.50)),
        "rho_p90": float(np.quantile(rho, 0.90)),
        "global_gamma_info": global_gamma_info,
        "anchor_gamma_info": anchor_gamma_info,
        "gamma_blend_info": gamma_blend_info,
        "proxy_info": proxy_info,
        "proxy_conf_threshold": float(proxy_conf_thr),
    }
    return graph, info


def build_geodesic(graph: csr_matrix, chunk_size: int) -> np.ndarray:
    n = graph.shape[0]
    out = np.empty((n, n), dtype=np.float32)
    all_idx = np.arange(n)
    for start in tqdm(range(0, n, chunk_size), desc="Dijkstra"):
        stop = min(start + chunk_size, n)
        out[start:stop] = dijkstra(graph, directed=False, indices=all_idx[start:stop], return_predecessors=False).astype(np.float32)
    finite = np.isfinite(out)
    if not np.all(finite):
        fill = float(np.max(out[finite])) * 1.05 if np.any(finite) else 1.0
        out[~finite] = fill
    return out


def summarize_connectivity(graph: csr_matrix, geo: np.ndarray) -> Dict[str, object]:
    n_components, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    deg = np.diff(graph.indptr)
    return {
        "num_components": int(n_components),
        "largest_component_ratio": float(sizes.max() / graph.shape[0]) if sizes.size else 0.0,
        "degree_min": int(deg.min()) if deg.size else 0,
        "degree_mean": float(deg.mean()) if deg.size else 0.0,
        "degree_max": int(deg.max()) if deg.size else 0,
        "geodesic_inf_ratio": float(1.0 - np.isfinite(geo).mean()),
    }


def _knn_from_precomputed(D: np.ndarray, k: int) -> np.ndarray:
    return knn_indices_from_precomputed(D, k)[0]


def _knn_from_points(X: np.ndarray, k: int) -> np.ndarray:
    k_eff = min(k + 1, len(X))
    return NearestNeighbors(n_neighbors=k_eff, metric="euclidean", n_jobs=-1).fit(X).kneighbors(return_distance=False)[:, 1:]


def _overlap_knn(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k_eff = min(k, a.shape[1], b.shape[1])
    vals = [len(set(a[i, :k_eff]).intersection(set(b[i, :k_eff]))) / k_eff for i in range(a.shape[0])]
    return float(np.mean(vals)) if vals else 0.0


def evaluate_graph_distance(name: str, geo: np.ndarray, positions: np.ndarray):
    rng = np.random.default_rng(DIAG_SEED)
    n_total = len(positions)
    sel = np.sort(rng.choice(n_total, size=DIAG_MAX_POINTS, replace=False)) if n_total > DIAG_MAX_POINTS else np.arange(n_total)
    D = np.asarray(geo[np.ix_(sel, sel)], dtype=np.float32)
    Y = np.asarray(positions[sel], dtype=np.float32)
    graph_knn = _knn_from_precomputed(D, DIAG_K)
    phys_knn = _knn_from_points(Y, DIAG_K)

    ii = rng.integers(0, len(sel), size=DIAG_NUM_PAIRS)
    jj = rng.integers(0, len(sel), size=DIAG_NUM_PAIRS)
    mask = ii != jj
    gd = D[ii[mask], jj[mask]]
    pd = np.linalg.norm(Y[ii[mask]] - Y[jj[mask]], axis=1)
    valid = np.isfinite(gd) & np.isfinite(pd) & (gd > 1e-12)

    row = np.arange(len(sel))[:, None]
    local_g = D[row, phys_knn].reshape(-1)
    local_p = np.linalg.norm(Y[row] - Y[phys_knn], axis=2).reshape(-1)
    valid_l = np.isfinite(local_g) & np.isfinite(local_p) & (local_g > 1e-12)
    return {
        "name": name,
        "diag_points": int(len(sel)),
        "knn_overlap_wrt_physical": _overlap_knn(graph_knn, phys_knn, DIAG_K),
        "pair_pearson": float(pearsonr(gd[valid], pd[valid])[0]) if np.sum(valid) >= 3 else float("nan"),
        "pair_spearman": float(spearmanr(gd[valid], pd[valid])[0]) if np.sum(valid) >= 3 else float("nan"),
        "local_phys_knn_pearson": float(pearsonr(local_g[valid_l], local_p[valid_l])[0]) if np.sum(valid_l) >= 3 else float("nan"),
        "local_phys_knn_spearman": float(spearmanr(local_g[valid_l], local_p[valid_l])[0]) if np.sum(valid_l) >= 3 else float("nan"),
    }


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    for item in INPUTPATHS:
        if not os.path.exists(item["tfrecords"]):
            raise FileNotFoundError(display_path(item["tfrecords"]))
        if not os.path.exists(item["offsets"]):
            raise FileNotFoundError(display_path(item["offsets"]))

    print("=" * 100)
    print("Clean Anchor-Pangu 64 cache builder")
    print("=" * 100)
    print("[CACHE_DIR]", display_path(CACHE_DIR))

    if TAP_MODE == "adaptive":
        tap_start, tap_stop, tap_info = estimate_adaptive_tap_window(
            INPUTPATHS, SHARD_NUM, SHARD_INDEX, TAP_WIDTH, TAP_EST_BATCH_SIZE, TAP_EST_MAX_SAMPLES
        )
    elif TAP_MODE == "fixed":
        tap_start, tap_stop = TAP_START, TAP_STOP
        tap_info = {"mode": "fixed", "selected_start": tap_start, "selected_stop": tap_stop, "width": tap_stop - tap_start}
    else:
        raise ValueError(f"Unsupported TAP_MODE={TAP_MODE}")

    csi_all, pos_all, ts_all = load_dataset(INPUTPATHS, SHARD_NUM, SHARD_INDEX, MAX_SAMPLES_AFTER_SHARD, tap_start, tap_stop)
    train_idx, test_idx = train_test_split(len(csi_all), ts_all, TEST_RATIO, SPLIT_SEED, SPLIT_MODE)
    csi_train, pos_train, ts_train = csi_all[train_idx], pos_all[train_idx], ts_all[train_idx]
    csi_test, pos_test, ts_test = csi_all[test_idx], pos_all[test_idx], ts_all[test_idx]
    print(f"[Split] train={len(train_idx)}, test={len(test_idx)}")
    del csi_all, pos_all, ts_all
    gc.collect()

    np.save(os.path.join(CACHE_DIR, "train_idx.npy"), train_idx)
    np.save(os.path.join(CACHE_DIR, "test_idx.npy"), test_idx)
    np.save(os.path.join(CACHE_DIR, "csi_time_domain_train.npy"), csi_train)
    np.save(os.path.join(CACHE_DIR, "csi_time_domain_test.npy"), csi_test)
    np.save(os.path.join(CACHE_DIR, "groundtruth_positions_train.npy"), pos_train)
    np.save(os.path.join(CACHE_DIR, "groundtruth_positions_test.npy"), pos_test)
    np.save(os.path.join(CACHE_DIR, "timestamps_train.npy"), ts_train)
    np.save(os.path.join(CACHE_DIR, "timestamps_test.npy"), ts_test)

    t0 = time.time()
    D_adp = compute_adp_dissimilarity_matrix(csi_train, ADP_MAX_WORKERS)
    adp_info = {"workers": int(ADP_MAX_WORKERS), "runtime_s": float(time.time() - t0)}
    if SAVE_ADP_DISTANCE:
        np.save(os.path.join(CACHE_DIR, "dissimilarity_adp_train.npy"), D_adp.astype(np.float32))

    graph, graph_info = build_anchor_pangu_graph(D_adp, pos_train, ts_train)
    if SAVE_GRAPH:
        save_npz(os.path.join(CACHE_DIR, "knn_graph_anchor_pangu_64_clean_train.npz"), graph)
    geo = build_geodesic(graph, DIJKSTRA_CHUNK_SIZE)
    np.save(os.path.join(CACHE_DIR, "geodesic_anchor_pangu_64_clean_train.npy"), geo.astype(np.float32))
    np.save(os.path.join(CACHE_DIR, "geodesic_soft_peak_train.npy"), geo.astype(np.float32))

    diagnostics = evaluate_graph_distance("anchor_pangu_64_clean", geo, pos_train) if RUN_DIAGNOSTICS else {}
    connectivity = summarize_connectivity(graph, geo)
    metadata = {
        "script": os.path.basename(__file__),
        "method": "Clean Anchor-Pangu 64 graph cache: local gamma + rho lower bound + proxy gate",
        "important_note": "Simplified downstream-oriented mainline; train-only graph; 64 train-coordinate anchors calibrate local gamma/proxy gating and are part of graph-stage supervision metadata.",
        "config": {
            "DATA_ROOT": display_path(DATA_ROOT),
            "CACHE_DIR": display_path(CACHE_DIR),
            "SHARD_NUM": SHARD_NUM,
            "SHARD_INDEX": SHARD_INDEX,
            "MAX_SAMPLES_AFTER_SHARD": MAX_SAMPLES_AFTER_SHARD,
            "TEST_RATIO": TEST_RATIO,
            "SPLIT_SEED": SPLIT_SEED,
            "SPLIT_MODE": SPLIT_MODE,
            "TAP_MODE": TAP_MODE,
            "TAP_SELECTED_START": tap_start,
            "TAP_SELECTED_STOP": tap_stop,
            "N_NEIGHBORS": N_NEIGHBORS,
            "ANCHOR_COUNT": ANCHOR_COUNT,
            "AP_LAMBDA_LB": AP_LAMBDA_LB,
            "AP_USE_PROXY_GATE": AP_USE_PROXY_GATE,
            "AP_GAMMA_LOCAL_BLEND": AP_GAMMA_LOCAL_BLEND,
        },
        "tap_info": tap_info,
        "adp_info": adp_info,
        "adaptive_pangu_info": graph_info,
        "diagnostics": diagnostics,
        "connectivity": connectivity,
    }
    with open(os.path.join(CACHE_DIR, "metadata_anchor_pangu_clean.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    with open(os.path.join(CACHE_DIR, "metadata_adaptive_pangu_v2.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    with open(os.path.join(CACHE_DIR, "graph_distance_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump({"diagnostics": diagnostics, "connectivity": connectivity, "adaptive_pangu_info": graph_info}, f, indent=2, ensure_ascii=False)

    print("[Connectivity]", json.dumps(connectivity, indent=2, ensure_ascii=False))
    print("[Diagnostics]", json.dumps(diagnostics, indent=2, ensure_ascii=False))
    print("[Saved]", display_path(CACHE_DIR))


if __name__ == "__main__":
    main()
