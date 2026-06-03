#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AdaptivePangu-v2 label-ratio dual-head channel-charting/localization script.

Protocol
--------
- Train with only three active losses:
  1) pairwise geodesic-distance loss on chart_head;
  2) low-frequency local graph loss on chart_head;
  3) sparse-anchor coordinate MSE on direct/align_head.
- No global loss, no temporal loss, no Sinkhorn loss.
- No EMA, no top-k averaging, no affine/TPS calibration.
- Model selection uses QuickEval direct raw MAE only.
- Final evaluation reports only: MAE, CDF50, CDF90, CT, TW, KS.
- Read the strict inductive AdaptivePangu-v2 cache: train/test are already split
  before graph construction.
- All train CSI participates in pair/local graph training.
- Only the coordinate-label anchor MSE subset changes across label ratios.
- Label ratios: 100%, 50%, 10%, 5%, 1%.
- Seeds: 29, 31, 42.
"""

import os
import json
import time
import sys
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial import distance_matrix
from sklearn.manifold import trustworthiness

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# User config
# ============================================================
CACHE_DIR = os.environ.get("CACHE_DIR", "acc/geo/label_sensitive/data_anchor_pangu_64_clean_cf0x")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/mnt/cjr/acc/geo/anchor_pangu_64_clean_cf0x")
EXTERNAL_GEODESIC_PATH = os.environ.get("EXTERNAL_GEODESIC_PATH", "")
FIXED_LABEL_SOURCE_DIR = os.environ.get("FIXED_LABEL_SOURCE_DIR", "")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Three-seed stability experiment. Each seed reinitializes model training and label selection.
SEEDS = [int(x) for x in os.environ.get("SEEDS", "29,31,42").split(",") if x.strip()]
DEFAULT_SEED = SEEDS[0]

# All training CSI participates in pair/local training. Only the coordinate-label subset changes.
# For ratio protocols, label_count = round(ratio * num_train_samples).
ALL_LABEL_PROTOCOLS = [
    {"name": "label_100pct", "mode": "ratio", "value": 1.00},
    {"name": "label_050pct", "mode": "ratio", "value": 0.50},
    {"name": "label_010pct", "mode": "ratio", "value": 0.10},
    {"name": "label_005pct", "mode": "ratio", "value": 0.05},
    {"name": "label_001pct", "mode": "ratio", "value": 0.01},
    {"name": "label_64",     "mode": "count", "value": 64},
    {"name": "label_32",     "mode": "count", "value": 32},
    {"name": "label_16",     "mode": "count", "value": 16},
    {"name": "label_8",      "mode": "count", "value": 8},
    {"name": "label_4",      "mode": "count", "value": 4},
    {"name": "label_2",      "mode": "count", "value": 2},
    {"name": "label_1",      "mode": "count", "value": 1},
    {"name": "label_0",      "mode": "count", "value": 0},
]
LABEL_PROTOCOLS = list(ALL_LABEL_PROTOCOLS)
_LABEL_FILTER = {x.strip() for x in os.environ.get("LABEL_PROTOCOL_FILTER", "").split(",") if x.strip()}
if _LABEL_FILTER:
    LABEL_PROTOCOLS = [p for p in LABEL_PROTOCOLS if p["name"] in _LABEL_FILTER]
    if not LABEL_PROTOCOLS:
        raise ValueError(f"LABEL_PROTOCOL_FILTER selected no protocols: {_LABEL_FILTER}")

LABEL_SELECTION = "coord_fps_seeded"  # "coord_fps_seeded" or "random"
LABEL_BATCH_SIZE = 512                 # mini-batch size for coordinate/anchor MSE, avoids full-label forward cost
REQUIRE_GRAPH_ANCHOR_LABELS = os.environ.get("REQUIRE_GRAPH_ANCHOR_LABELS", "1") != "0"

EPOCHS = int(os.environ.get("EPOCHS", "80"))
STAGE_A_EPOCHS = 15
STAGE_B_EPOCHS = EPOCHS - STAGE_A_EPOCHS

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "512"))
PAIRS_PER_EPOCH = int(os.environ.get("PAIRS_PER_EPOCH", "16000"))

LR = 1e-3
LR_MILESTONES = [30, 50, 70]
LR_GAMMA = 0.5
WEIGHT_DECAY = 0.0

PAIR_RATIO_NEAR = 0.70
PAIR_RATIO_MID = 0.20
PAIR_RATIO_FAR = 0.10

LOCAL_K = 12
LOCAL_POS_PER_SAMPLE = 2
LOCAL_NEG_PER_SAMPLE = 1
LOCAL_LOSS_EVERY = 4
ALPHA_LOCAL = 0.40

USE_ANCHOR_MSE = True
ANCHOR_START_EPOCH = 25
ANCHOR_EVERY = 2
ALPHA_ANCHOR = 0.02

QUICK_EVAL_SIZE = 1500
QUICK_EVAL_EVERY = 5
BASELINE_METRIC_FRACTION = 0.20
RESUME_SKIP_COMPLETED = os.environ.get("RESUME_SKIP_COMPLETED", "1") != "0"
MERGE_EXISTING_RESULTS = os.environ.get("MERGE_EXISTING_RESULTS", "1") != "0"
FINAL_EVAL_MODE = os.environ.get("FINAL_EVAL_MODE", "last").lower()  # last or best
if FINAL_EVAL_MODE not in {"last", "best"}:
    raise ValueError(f"Unsupported FINAL_EVAL_MODE={FINAL_EVAL_MODE}. Use 'last' or 'best'.")

TARGET_GEO_MEDIAN = 5.0
USE_FULL_Q30_MARGIN = True

# ============================================================
# Logging helpers
# ============================================================
class TeeLogger:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, message):
        self.stream.write(message)
        self.log_file.write(message)
        self.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return hasattr(self.stream, "isatty") and self.stream.isatty()


def setup_run_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "terminal_run_log.txt")
    command_path = os.path.join(output_dir, "RUN_COMMANDS.txt")

    log_file = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = TeeLogger(sys.stdout, log_file)
    sys.stderr = TeeLogger(sys.stderr, log_file)

    script_path = os.path.abspath(__file__) if "__file__" in globals() else "dual_head_direct_mainline_label_ratio_allcsi_3seed.py"
    command_text = f"""# Recommended commands for this experiment

python {script_path}

# Optional shell-level logging:
python {script_path} 2>&1 | tee {os.path.join(output_dir, "terminal_run_log_shell_tee.txt")}

# Key output files:
# - {os.path.join(output_dir, "terminal_run_log.txt")}
# - {os.path.join(output_dir, "history.csv")}
# - {os.path.join(output_dir, "final_summary.csv")}
# - {os.path.join(output_dir, "mainline_direct_results.csv")}
# - {os.path.join(output_dir, "best_model.pt")}
"""
    with open(command_path, "w", encoding="utf-8") as f:
        f.write(command_text)

    return log_path, command_path


# ============================================================
# Utils and metrics
# ============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(DEFAULT_SEED)
torch.backends.cudnn.benchmark = True


def farthest_point_sampling(points, m):
    points = np.asarray(points, dtype=np.float32)
    N = len(points)
    if m > N:
        raise ValueError(f"m={m} exceeds number of points N={N}")
    selected = np.zeros(m, dtype=np.int64)
    dist = np.full(N, np.inf, dtype=np.float64)
    centroid = np.mean(points, axis=0)
    selected[0] = int(np.argmax(np.linalg.norm(points - centroid, axis=1)))
    for i in range(1, m):
        last = points[selected[i - 1]]
        dist = np.minimum(dist, np.linalg.norm(points - last, axis=1))
        selected[i] = int(np.argmax(dist))
    return selected


def continuity_baseline(X, X_embedded, n_neighbors):
    """Baseline definition: continuity is trustworthiness with original and embedded spaces swapped."""
    n_neighbors = int(max(1, min(n_neighbors, len(X) - 1)))
    return float(trustworthiness(X_embedded, X, n_neighbors=n_neighbors))


def kruskal_stress_baseline(X, X_embedded):
    X = np.asarray(X, dtype=np.float64)
    X_embedded = np.asarray(X_embedded, dtype=np.float64)
    dist_X = distance_matrix(X, X)
    dist_Z = distance_matrix(X_embedded, X_embedded)
    beta = np.sum(dist_X * dist_Z) / (np.sum(dist_Z * dist_Z) + 1e-12)
    return float(np.sqrt(np.sum((dist_X - beta * dist_Z) ** 2) / (np.sum(dist_X * dist_X) + 1e-12)))


def evaluate_required_metrics(name, pred_pos, gt_pos, metric_fraction=0.20, seed=42):
    """Final metrics: MAE/CDF on full set; CT/TW/KS on deterministic 1/5 subset."""
    pred_pos = np.asarray(pred_pos, dtype=np.float32)
    gt_pos = np.asarray(gt_pos, dtype=np.float32)
    err = np.linalg.norm(pred_pos - gt_pos, axis=1)

    n = len(gt_pos)
    subset_n = int(max(3, min(n, round(metric_fraction * n))))
    rng = np.random.default_rng(seed)
    subset_indices = np.sort(rng.choice(n, size=subset_n, replace=False))
    gt_subset = gt_pos[subset_indices]
    pred_subset = pred_pos[subset_indices]
    n_neighbors = int(max(1, min(int(0.05 * len(gt_subset)), len(gt_subset) - 1)))

    return {
        "method": name,
        "MAE": float(np.mean(err)),
        "CDF50": float(np.percentile(err, 50)),
        "CDF90": float(np.percentile(err, 90)),
        "CT": continuity_baseline(gt_subset, pred_subset, n_neighbors=n_neighbors),
        "TW": float(trustworthiness(gt_subset, pred_subset, n_neighbors=n_neighbors)),
        "KS": kruskal_stress_baseline(gt_subset, pred_subset),
    }


def predict_direct_positions(model, csi_data, device, chunk=1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(csi_data), chunk):
            e = min(s + chunk, len(csi_data))
            x = torch.tensor(csi_data[s:e], dtype=torch.complex64, device=device)
            _, pred_pos = model(x, return_both=True)
            outs.append(pred_pos.detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def compute_distance_quantiles(geo_sub):
    tri_u = np.triu_indices_from(geo_sub, k=1)
    vals = geo_sub[tri_u]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    q01 = float(np.quantile(vals, 0.01))
    q30 = float(np.quantile(vals, 0.30))
    q70 = float(np.quantile(vals, 0.70))
    median = float(np.median(vals))
    return q01, q30, q70, median


def build_local_knn_from_geodesic(geo_sub, local_k=8):
    geo_work = geo_sub.copy()
    np.fill_diagonal(geo_work, np.inf)
    return np.argsort(geo_work, axis=1)[:, :local_k]


def sample_pair_from_class(geo_sub, q30, q70, cls, rng, max_trials=100):
    N = geo_sub.shape[0]
    for _ in range(max_trials):
        i = int(rng.integers(0, N))
        j = int(rng.integers(0, N - 1))
        if j >= i:
            j += 1
        d = float(geo_sub[i, j])
        if not np.isfinite(d) or d <= 0:
            continue
        if cls == "near" and d <= q30:
            return i, j, d
        if cls == "mid" and (q30 < d <= q70):
            return i, j, d
        if cls == "far" and d > q70:
            return i, j, d

    for _ in range(max_trials):
        i = int(rng.integers(0, N))
        j = int(rng.integers(0, N - 1))
        if j >= i:
            j += 1
        d = float(geo_sub[i, j])
        if np.isfinite(d) and d > 0:
            return i, j, d
    raise RuntimeError("Unable to sample a valid pair.")


# ============================================================
# Dataset
# ============================================================
class StratifiedPairDataset(Dataset):
    def __init__(self, csi_data, geodesic_matrix, n_pairs, seed=42,
                 ratio_near=0.7, ratio_mid=0.2, ratio_far=0.1):
        self.csi_data = csi_data
        self.geo = geodesic_matrix
        self.n_pairs = n_pairs
        self.rng = np.random.default_rng(seed)
        self.ratio_near = ratio_near
        self.ratio_mid = ratio_mid
        self.ratio_far = ratio_far
        _, self.q30, self.q70, _ = compute_distance_quantiles(self.geo)

    def __len__(self):
        return self.n_pairs

    def __getitem__(self, idx):
        r = self.rng.random()
        if r < self.ratio_near:
            cls = "near"
        elif r < self.ratio_near + self.ratio_mid:
            cls = "mid"
        else:
            cls = "far"

        i, j, d = sample_pair_from_class(self.geo, self.q30, self.q70, cls, self.rng)
        return (
            torch.tensor(self.csi_data[i], dtype=torch.complex64),
            torch.tensor(self.csi_data[j], dtype=torch.complex64),
            torch.tensor(d, dtype=torch.float32),
            torch.tensor(i, dtype=torch.long),
            torch.tensor(j, dtype=torch.long),
        )


# ============================================================
# Model
# ============================================================
class AttentionChartingModel(nn.Module):
    """Dual-head model: chart_head for graph structure, align_head for direct coordinates."""
    def __init__(self, tap_count=13, token_dim_in=4 * 4 * 8 * 2, proj_dim=128):
        super().__init__()
        self.tap_proj = nn.Sequential(
            nn.Linear(token_dim_in, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.attention = nn.MultiheadAttention(embed_dim=proj_dim, num_heads=4, batch_first=True)
        self.feature_head = nn.Sequential(
            nn.Linear(tap_count * proj_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.chart_head = nn.Linear(128, 2)
        self.align_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x, return_both=False):
        # x: [B, 4, 8, 13] complex64
        x = x.permute(0, 1, 3, 2)  # [B, 4, 13, 8]
        autocorr = torch.einsum("bdta,beta->btdea", x, torch.conj(x))
        z = torch.cat([autocorr.real, autocorr.imag], dim=-1)
        z = z.reshape(z.shape[0], z.shape[1], -1)

        z = self.tap_proj(z)
        attn_out, _ = self.attention(z, z, z)
        z = z + attn_out
        z = z.reshape(z.shape[0], -1)

        feat = self.feature_head(z)
        chart = self.chart_head(feat)
        pred_pos = self.align_head(feat)
        return (chart, pred_pos) if return_both else chart


# ============================================================
# Losses
# ============================================================
def sammon_pair_loss(pred_dist, true_dist, eps=1e-8):
    return torch.mean(((pred_dist - true_dist) ** 2) / (true_dist + eps))


def local_graph_loss(pos_i, pos_j, idx_i, idx_j, train_geo, local_neighbors, margin,
                     local_pos_per_sample=2, local_neg_per_sample=1):
    device = pos_i.device
    pred_map = {}
    for k in range(len(idx_i)):
        pred_map[int(idx_i[k].item())] = pos_i[k]
        pred_map[int(idx_j[k].item())] = pos_j[k]

    unique_idx = list(pred_map.keys())
    if len(unique_idx) < 4:
        return torch.tensor(0.0, device=device)

    loss_pos = []
    loss_neg = []
    for i in unique_idx:
        z_i = pred_map[i]
        nbrs = local_neighbors[i]

        pos_candidates = [n for n in nbrs if n in pred_map and n != i]
        for j in random.sample(pos_candidates, min(local_pos_per_sample, len(pos_candidates))):
            z_j = pred_map[j]
            d_pred = torch.norm(z_i - z_j, dim=0)
            d_true = torch.tensor(float(train_geo[i, j]), device=device)
            loss_pos.append(((d_pred - d_true) ** 2) / (d_true + 1e-8))

        nbr_set = set(nbrs)
        neg_candidates = [n for n in unique_idx if n != i and n not in nbr_set]
        for j in random.sample(neg_candidates, min(local_neg_per_sample, len(neg_candidates))):
            z_j = pred_map[j]
            d_pred = torch.norm(z_i - z_j, dim=0)
            loss_neg.append(F.relu(margin - d_pred))

    pos_term = torch.mean(torch.stack(loss_pos)) if loss_pos else torch.tensor(0.0, device=device)
    neg_term = torch.mean(torch.stack(loss_neg)) if loss_neg else torch.tensor(0.0, device=device)
    return pos_term + 0.1 * neg_term


# ============================================================
# Evaluation during training
# ============================================================
@torch.no_grad()
def quick_eval_embedding(model, csi_data, gt_pos, device="cuda", max_eval=3000):
    model.eval()
    N = len(csi_data)
    sel = np.linspace(0, N - 1, min(max_eval, N)).astype(np.int64)

    outs = []
    for s in range(0, len(sel), 1024):
        idx = sel[s:s + 1024]
        x = torch.tensor(csi_data[idx], dtype=torch.complex64, device=device)
        _, pred_pos = model(x, return_both=True)
        outs.append(pred_pos.detach().cpu().numpy())

    pred_direct = np.concatenate(outs, axis=0).astype(np.float32)
    gt = gt_pos[sel].astype(np.float32)
    row = evaluate_required_metrics(
        "quick_direct_raw",
        pred_direct,
        gt,
        metric_fraction=BASELINE_METRIC_FRACTION,
        seed=DEFAULT_SEED,
    )
    return {
        "direct_mae": row["MAE"],
        "CDF50": row["CDF50"],
        "CDF90": row["CDF90"],
        "CT": row["CT"],
        "TW": row["TW"],
        "KS": row["KS"],
    }



# ============================================================
# Label-budget experiment helpers
# ============================================================
def farthest_point_sampling_seeded(points, m, seed=42):
    """Coordinate FPS with a seed-dependent first point, for globally covered but seed-varied labels."""
    points = np.asarray(points, dtype=np.float32)
    N = len(points)
    if m >= N:
        return np.arange(N, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = np.zeros(m, dtype=np.int64)
    dist = np.full(N, np.inf, dtype=np.float64)
    selected[0] = int(rng.integers(0, N))
    for i in range(1, m):
        last = points[selected[i - 1]]
        dist = np.minimum(dist, np.linalg.norm(points - last, axis=1))
        selected[i] = int(np.argmax(dist))
    return np.sort(selected)


def complete_labels_with_required_indices(points, m, seed, required_indices):
    points = np.asarray(points, dtype=np.float32)
    N = len(points)
    required = np.asarray(required_indices if required_indices is not None else [], dtype=np.int64)
    required = np.unique(required[(required >= 0) & (required < N)])
    if len(required) > m:
        raise ValueError(
            f"Label budget m={m} is smaller than required graph anchors={len(required)}. "
            "Use a cache with no more graph anchors than the label budget, or disable "
            "REQUIRE_GRAPH_ANCHOR_LABELS only for an explicitly non-budgeted graph-stage experiment."
        )
    if m >= N:
        return np.arange(N, dtype=np.int64)
    if len(required) == m:
        return np.sort(required).astype(np.int64)

    rng = np.random.default_rng(seed)
    if LABEL_SELECTION == "random":
        remaining = np.setdiff1d(np.arange(N, dtype=np.int64), required, assume_unique=False)
        extra = rng.choice(remaining, size=m - len(required), replace=False).astype(np.int64)
        return np.sort(np.concatenate([required, extra])).astype(np.int64)

    if LABEL_SELECTION != "coord_fps_seeded":
        raise ValueError(f"Unknown LABEL_SELECTION={LABEL_SELECTION}")

    selected = list(map(int, required.tolist()))
    selected_set = set(selected)
    dist = np.full(N, np.inf, dtype=np.float64)
    for idx in selected:
        dist = np.minimum(dist, np.linalg.norm(points - points[idx], axis=1))

    if not selected:
        first = int(rng.integers(0, N))
        selected.append(first)
        selected_set.add(first)
        dist = np.minimum(dist, np.linalg.norm(points - points[first], axis=1))
    elif len(selected) < m:
        remaining = np.setdiff1d(np.arange(N, dtype=np.int64), np.asarray(selected, dtype=np.int64), assume_unique=False)
        first_extra = int(rng.choice(remaining))
        selected.append(first_extra)
        selected_set.add(first_extra)
        dist = np.minimum(dist, np.linalg.norm(points - points[first_extra], axis=1))

    while len(selected) < m:
        if selected_set:
            dist[np.fromiter(selected_set, dtype=np.int64)] = -np.inf
        next_idx = int(np.argmax(dist))
        selected.append(next_idx)
        selected_set.add(next_idx)
        dist = np.minimum(dist, np.linalg.norm(points - points[next_idx], axis=1))

    return np.sort(np.asarray(selected, dtype=np.int64))


def select_label_indices(train_pos, protocol, seed, required_indices=None):
    N = len(train_pos)
    if FIXED_LABEL_SOURCE_DIR:
        info_path = os.path.join(
            FIXED_LABEL_SOURCE_DIR,
            protocol["name"],
            f"seed_{seed}",
            "label_selection_info.json",
        )
        if not os.path.exists(info_path):
            raise FileNotFoundError(f"Fixed label source not found: {info_path}")
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        for key in (
            "label_indices_within_train",
            "label_indices",
            "label_indices_within_train_pool",
            "anchor_indices_within_train_pool",
        ):
            if key in info:
                fixed = np.sort(np.asarray(info[key], dtype=np.int64))
                if len(fixed) == 0:
                    return fixed
                if fixed.min() < 0 or fixed.max() >= N:
                    raise ValueError(
                        f"Fixed labels for {protocol['name']}/seed={seed} are outside train range N={N}."
                    )
                return fixed
        raise KeyError(f"No train-local label index field found in {info_path}")

    if protocol["mode"] == "ratio":
        ratio = float(protocol["value"])
        m = int(round(ratio * N))
    elif protocol["mode"] == "count":
        m = int(protocol["value"])
    else:
        raise ValueError(f"Unknown label protocol mode: {protocol['mode']}")
    m = int(max(0, min(N, m)))
    if m == 0:
        if REQUIRE_GRAPH_ANCHOR_LABELS and required_indices is not None and len(required_indices) > 0:
            raise ValueError(
                "label_0 cannot include required graph anchors. Set REQUIRE_GRAPH_ANCHOR_LABELS=0 "
                "for a network-anchor ablation on a fixed graph-anchor cache."
            )
        return np.array([], dtype=np.int64)

    if m >= N:
        return np.arange(N, dtype=np.int64)

    if REQUIRE_GRAPH_ANCHOR_LABELS:
        return complete_labels_with_required_indices(train_pos, m, seed, required_indices)
    if LABEL_SELECTION == "coord_fps_seeded":
        return farthest_point_sampling_seeded(train_pos, m, seed=seed)
    if LABEL_SELECTION == "random":
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(N, size=m, replace=False).astype(np.int64))
    raise ValueError(f"Unknown LABEL_SELECTION={LABEL_SELECTION}")


@torch.no_grad()
def quick_eval_embedding_for_seed(model, csi_data, gt_pos, device="cuda", max_eval=1500, metric_seed=42):
    model.eval()
    N = len(csi_data)
    sel = np.linspace(0, N - 1, min(max_eval, N)).astype(np.int64)

    outs = []
    for s in range(0, len(sel), 1024):
        idx = sel[s:s + 1024]
        x = torch.tensor(csi_data[idx], dtype=torch.complex64, device=device)
        _, pred_pos = model(x, return_both=True)
        outs.append(pred_pos.detach().cpu().numpy())

    pred_direct = np.concatenate(outs, axis=0).astype(np.float32)
    gt = gt_pos[sel].astype(np.float32)
    row = evaluate_required_metrics(
        "quick_direct_raw",
        pred_direct,
        gt,
        metric_fraction=BASELINE_METRIC_FRACTION,
        seed=metric_seed,
    )
    return {
        "direct_mae": row["MAE"],
        "CDF50": row["CDF50"],
        "CDF90": row["CDF90"],
        "CT": row["CT"],
        "TW": row["TW"],
        "KS": row["KS"],
    }


def train_one_run(
    run_output_dir,
    protocol,
    run_seed,
    train_csi,
    train_pos,
    train_geo,
    test_csi,
    test_pos,
    local_neighbors,
    local_margin,
    graph_anchor_indices,
):
    os.makedirs(run_output_dir, exist_ok=True)
    set_seed(run_seed)

    graph_anchor_indices = np.asarray(graph_anchor_indices if graph_anchor_indices is not None else [], dtype=np.int64)
    label_idx = select_label_indices(train_pos, protocol, seed=run_seed, required_indices=graph_anchor_indices)
    label_count = int(len(label_idx))
    label_ratio = float(label_count / len(train_pos))
    label_rng = np.random.default_rng(run_seed + 20260507)
    required_anchor_count = int(len(np.unique(graph_anchor_indices)))
    included_anchor_count = int(np.intersect1d(label_idx, graph_anchor_indices).size)
    if REQUIRE_GRAPH_ANCHOR_LABELS and included_anchor_count != required_anchor_count:
        raise RuntimeError(
            f"Graph-anchor label inclusion failed: included={included_anchor_count}, required={required_anchor_count}"
        )

    label_info = {
        "protocol_name": protocol["name"],
        "protocol_mode": protocol["mode"],
        "protocol_value": protocol["value"],
        "seed": int(run_seed),
        "label_selection": LABEL_SELECTION,
        "label_count": label_count,
        "label_ratio": label_ratio,
        "require_graph_anchor_labels": bool(REQUIRE_GRAPH_ANCHOR_LABELS),
        "graph_anchor_count": required_anchor_count,
        "graph_anchor_included_count": included_anchor_count,
        "graph_anchor_indices": graph_anchor_indices.tolist(),
        "label_indices": label_idx.tolist(),
        "note": "All train CSI participates in pair/local losses; coordinate labels include graph anchors when required.",
    }
    with open(os.path.join(run_output_dir, "label_selection_info.json"), "w", encoding="utf-8") as f:
        json.dump(label_info, f, ensure_ascii=False, indent=2)

    # Save a light label-coverage plot only once per run.
    plt.figure(figsize=(6, 5))
    plt.scatter(train_pos[:, 0], train_pos[:, 1], s=3, alpha=0.18, label="train positions")
    label_plot_idx = label_idx if label_count <= 2000 else label_idx[::max(1, label_count // 2000)]
    plt.scatter(train_pos[label_plot_idx, 0], train_pos[label_plot_idx, 1], s=12, marker="x", label=f"labels shown={len(label_plot_idx)}/{label_count}")
    plt.axis("equal")
    plt.title(f"{protocol['name']} | seed={run_seed} | labels={label_count}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_output_dir, "label_coverage.png"), dpi=150)
    plt.close()

    train_dataset = StratifiedPairDataset(
        train_csi,
        train_geo,
        PAIRS_PER_EPOCH,
        seed=run_seed,
        ratio_near=PAIR_RATIO_NEAR,
        ratio_mid=PAIR_RATIO_MID,
        ratio_far=PAIR_RATIO_FAR,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        pin_memory=(DEVICE == "cuda"),
        num_workers=0,
    )

    model = AttentionChartingModel().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=LR_MILESTONES, gamma=LR_GAMMA)

    history = []
    best_quick_metric = float("inf")
    best_quick_epoch = 0
    best_model_path = os.path.join(run_output_dir, "best_model.pt")
    best_model_info_path = os.path.join(run_output_dir, "best_model_info.json")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_pair = 0.0
        total_local = 0.0
        total_anchor = 0.0
        total_anchor_weighted = 0.0
        use_anchor = USE_ANCHOR_MSE and (label_count > 0) and ((epoch + 1) > ANCHOR_START_EPOCH)
        epoch_t0 = time.time()

        for bi, batch in enumerate(train_loader):
            csi_i, csi_j, d_true, idx_i, idx_j = batch
            csi_i = csi_i.to(DEVICE)
            csi_j = csi_j.to(DEVICE)
            d_true = d_true.to(DEVICE)
            idx_i = idx_i.to(DEVICE)
            idx_j = idx_j.to(DEVICE)

            optimizer.zero_grad()
            chart_i, _ = model(csi_i, return_both=True)
            chart_j, _ = model(csi_j, return_both=True)

            d_pred = torch.norm(chart_i - chart_j, dim=1)
            loss_pair = sammon_pair_loss(d_pred, d_true)

            if (ALPHA_LOCAL > 0.0) and (bi % LOCAL_LOSS_EVERY == 0):
                loss_local = local_graph_loss(
                    chart_i, chart_j, idx_i, idx_j,
                    train_geo, local_neighbors,
                    margin=local_margin,
                    local_pos_per_sample=LOCAL_POS_PER_SAMPLE,
                    local_neg_per_sample=LOCAL_NEG_PER_SAMPLE,
                )
            else:
                loss_local = torch.tensor(0.0, device=DEVICE)

            loss = loss_pair + ALPHA_LOCAL * loss_local

            loss_anchor = torch.tensor(0.0, device=DEVICE)
            if use_anchor and (bi % ANCHOR_EVERY == 0):
                m = min(LABEL_BATCH_SIZE, label_count)
                chosen = label_rng.choice(label_idx, size=m, replace=False if m <= label_count else True)
                label_csi = torch.tensor(train_csi[chosen], dtype=torch.complex64, device=DEVICE)
                label_pos = torch.tensor(train_pos[chosen], dtype=torch.float32, device=DEVICE)
                _, label_pred = model(label_csi, return_both=True)
                loss_anchor = F.mse_loss(label_pred, label_pos)
                loss = loss + ALPHA_ANCHOR * loss_anchor

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_pair += float(loss_pair.item())
            total_local += float(loss_local.item())
            total_anchor += float(loss_anchor.item())
            total_anchor_weighted += float((ALPHA_ANCHOR * loss_anchor).item())

        scheduler.step()
        epoch_time = time.time() - epoch_t0
        denom = len(train_loader)
        rec = {
            "label_protocol": protocol["name"],
            "seed": run_seed,
            "epoch": epoch + 1,
            "loss": total_loss / denom,
            "loss_pair": total_pair / denom,
            "loss_local": total_local / denom,
            "loss_anchor": total_anchor / denom,
            "loss_anchor_weighted": total_anchor_weighted / denom,
            "epoch_time_s": epoch_time,
            "lr": scheduler.get_last_lr()[0],
            "label_count": label_count,
            "label_ratio": label_ratio,
        }
        history.append(rec)

        log_parts = [
            f"[Train][{protocol['name']}][seed={run_seed}] Epoch {epoch+1:03d}/{EPOCHS}",
            f"LR={rec['lr']:.5f}",
            f"loss={rec['loss']:.4f}",
            f"pair={rec['loss_pair']:.4f}",
        ]
        if ALPHA_LOCAL > 0.0:
            log_parts.append(f"local={rec['loss_local']:.4f}")
        if use_anchor or rec["loss_anchor"] != 0.0:
            log_parts.append(f"anchor={rec['loss_anchor']:.6f}")
            log_parts.append(f"anchor_w={rec['loss_anchor_weighted']:.8f}")
        log_parts.append(f"time={epoch_time:.2f}s")
        print(" | ".join(log_parts))

        if ((epoch + 1) % QUICK_EVAL_EVERY == 0) or (epoch == 0) or ((epoch + 1) == EPOCHS):
            quick = quick_eval_embedding_for_seed(
                model,
                test_csi,
                test_pos,
                DEVICE,
                max_eval=QUICK_EVAL_SIZE,
                metric_seed=run_seed,
            )
            rec.update({
                "quick_direct_mae": quick["direct_mae"],
                "quick_CDF50": quick["CDF50"],
                "quick_CDF90": quick["CDF90"],
                "quick_CT": quick["CT"],
                "quick_TW": quick["TW"],
                "quick_KS": quick["KS"],
            })
            print(
                f"  [QuickEval/direct_raw] MAE={quick['direct_mae']:.4f}, "
                f"CDF50={quick['CDF50']:.4f}, CDF90={quick['CDF90']:.4f}, "
                f"CT={quick['CT']:.4f}, TW={quick['TW']:.4f}, KS={quick['KS']:.4f}"
            )

            current_metric = float(quick["direct_mae"])
            if current_metric < best_quick_metric:
                best_quick_metric = current_metric
                best_quick_epoch = epoch + 1
                best_payload = {
                    "epoch": epoch + 1,
                    "candidate": "raw",
                    "metric_name": "quick_direct_raw_mae",
                    "metric_value": best_quick_metric,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "quick": quick,
                    "label_info": {k: v for k, v in label_info.items() if k != "label_indices"},
                    "config": {
                        "epochs": EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "pairs_per_epoch": PAIRS_PER_EPOCH,
                        "label_batch_size": LABEL_BATCH_SIZE,
                        "label_selection": LABEL_SELECTION,
                        "require_graph_anchor_labels": REQUIRE_GRAPH_ANCHOR_LABELS,
                        "local_k": LOCAL_K,
                        "local_pos_per_sample": LOCAL_POS_PER_SAMPLE,
                        "local_neg_per_sample": LOCAL_NEG_PER_SAMPLE,
                        "local_loss_every": LOCAL_LOSS_EVERY,
                        "alpha_local": ALPHA_LOCAL,
                        "alpha_anchor": ALPHA_ANCHOR,
                        "anchor_start_epoch": ANCHOR_START_EPOCH,
                        "lr_milestones": LR_MILESTONES,
                        "quick_eval_size": QUICK_EVAL_SIZE,
                        "quick_eval_every": QUICK_EVAL_EVERY,
                        "final_eval_mode": FINAL_EVAL_MODE,
                        "final_protocol": "direct_raw_only_all_train_csi_label_budget",
                    },
                }
                torch.save(best_payload, best_model_path)
                with open(best_model_info_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "epoch": best_quick_epoch,
                        "candidate": "raw",
                        "metric_name": "quick_direct_raw_mae",
                        "metric_value": best_quick_metric,
                        "best_model_path": best_model_path,
                        "label_protocol": protocol["name"],
                        "seed": int(run_seed),
                        "label_count": label_count,
                        "label_ratio": label_ratio,
                    }, f, ensure_ascii=False, indent=2)
                print(
                    f"  [BestModel] updated: epoch={best_quick_epoch}, "
                    f"quick_direct_raw_mae={best_quick_metric:.4f}, saved_to={best_model_path}"
                )

    # Final evaluation.  For fair label-budget comparisons, the default is the
    # last epoch model; best-checkpoint mode is kept only as an explicit option.
    final_eval_epoch = int(EPOCHS)
    if FINAL_EVAL_MODE == "best" and os.path.exists(best_model_path):
        best_ckpt = torch.load(best_model_path, map_location=DEVICE)
        model.load_state_dict(best_ckpt["model_state_dict"])
        final_eval_epoch = int(best_ckpt.get("epoch", best_quick_epoch))
        print(
            f"\n[FinalEvalMode=best][{protocol['name']}][seed={run_seed}] loaded checkpoint: "
            f"epoch={final_eval_epoch}, "
            f"quick_direct_mae={best_ckpt.get('metric_value', best_quick_metric):.4f}"
        )
    elif FINAL_EVAL_MODE == "best":
        print(
            f"\n[FinalEvalMode=best][Warning][{protocol['name']}][seed={run_seed}] "
            "No best_model.pt found; final uses last epoch."
        )
    else:
        print(
            f"\n[FinalEvalMode=last][{protocol['name']}][seed={run_seed}] "
            f"using retained epoch={final_eval_epoch} model. "
            f"best_quick_epoch={best_quick_epoch}, best_quick_direct_mae={best_quick_metric:.4f}"
        )

    direct_test = predict_direct_positions(model, test_csi, DEVICE, chunk=1024)
    final_row = evaluate_required_metrics(
        "direct_raw",
        direct_test,
        test_pos,
        metric_fraction=BASELINE_METRIC_FRACTION,
        seed=run_seed,
    )
    final_row.update({
        "label_protocol": protocol["name"],
        "label_mode": protocol["mode"],
        "label_value": protocol["value"],
        "seed": int(run_seed),
        "label_count": label_count,
        "label_ratio": label_ratio,
        "graph_anchor_count": required_anchor_count,
        "graph_anchor_included_count": included_anchor_count,
        "final_eval_mode": FINAL_EVAL_MODE,
        "final_eval_epoch": int(final_eval_epoch),
        "best_quick_epoch": int(best_quick_epoch),
        "best_quick_direct_mae": float(best_quick_metric),
        "run_output_dir": run_output_dir,
    })

    results_df = pd.DataFrame([final_row], columns=[
        "label_protocol", "label_mode", "label_value", "seed", "label_count", "label_ratio",
        "graph_anchor_count", "graph_anchor_included_count",
        "method", "MAE", "CDF50", "CDF90", "CT", "TW", "KS",
        "final_eval_mode", "final_eval_epoch",
        "best_quick_epoch", "best_quick_direct_mae", "run_output_dir",
    ])
    results_df.to_csv(os.path.join(run_output_dir, "mainline_direct_results.csv"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(run_output_dir, "history.csv"), index=False)
    np.save(os.path.join(run_output_dir, "direct_raw.npy"), direct_test)

    print(f"\n[Final][{protocol['name']}][seed={run_seed}]")
    print(results_df[["label_protocol", "seed", "label_count", "MAE", "CDF50", "CDF90", "CT", "TW", "KS"]].to_string(index=False))
    return final_row


def load_inductive_cache():
    required_files = [
        "csi_time_domain_train.npy",
        "groundtruth_positions_train.npy",
        "geodesic_soft_peak_train.npy",
        "csi_time_domain_test.npy",
        "groundtruth_positions_test.npy",
    ]
    missing = [fn for fn in required_files if not os.path.exists(os.path.join(CACHE_DIR, fn))]
    if missing:
        raise FileNotFoundError(
            "The selected CACHE_DIR does not look like a strict inductive cache. "
            f"CACHE_DIR={CACHE_DIR}, missing={missing}"
        )

    train_csi = np.array(np.load(os.path.join(CACHE_DIR, "csi_time_domain_train.npy"), mmap_mode="r"), dtype=np.complex64)
    train_pos = np.array(np.load(os.path.join(CACHE_DIR, "groundtruth_positions_train.npy"), mmap_mode="r"), dtype=np.float32)
    train_geo = np.array(np.load(os.path.join(CACHE_DIR, "geodesic_soft_peak_train.npy"), mmap_mode="r"), dtype=np.float32)
    test_csi = np.array(np.load(os.path.join(CACHE_DIR, "csi_time_domain_test.npy"), mmap_mode="r"), dtype=np.complex64)
    test_pos = np.array(np.load(os.path.join(CACHE_DIR, "groundtruth_positions_test.npy"), mmap_mode="r"), dtype=np.float32)

    if EXTERNAL_GEODESIC_PATH:
        ext_geo = np.array(np.load(EXTERNAL_GEODESIC_PATH, mmap_mode="r"), dtype=np.float32)
        if ext_geo.shape != train_geo.shape:
            raise ValueError(
                f"EXTERNAL_GEODESIC_PATH shape mismatch: got {ext_geo.shape}, expected {train_geo.shape}"
            )
        train_geo = ext_geo

    metadata_path = os.path.join(CACHE_DIR, "metadata_adaptive_pangu_v2.json")
    graph_anchor_indices = np.array([], dtype=np.int64)
    cache_metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            cache_metadata = json.load(f)
        graph_anchor_indices = np.asarray(
            cache_metadata.get("adaptive_pangu_info", {}).get("anchor_indices", []),
            dtype=np.int64,
        )
    if REQUIRE_GRAPH_ANCHOR_LABELS and graph_anchor_indices.size == 0:
        raise FileNotFoundError(
            "REQUIRE_GRAPH_ANCHOR_LABELS=1 but cache metadata has no adaptive_pangu_info.anchor_indices. "
            f"metadata_path={metadata_path}"
        )
    if graph_anchor_indices.size > 0:
        if np.any(graph_anchor_indices < 0) or np.any(graph_anchor_indices >= len(train_pos)):
            raise ValueError("Cache graph anchor indices are out of train range.")
        graph_anchor_indices = np.sort(np.unique(graph_anchor_indices)).astype(np.int64)
    return train_csi, train_pos, train_geo, test_csi, test_pos, graph_anchor_indices, cache_metadata


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    terminal_log_path, command_file_path = setup_run_logging(OUTPUT_DIR)

    print("========== RUN: AdaptivePangu-v2 label-ratio all-train-CSI 3-seed raw-only inductive ==========")
    print("[RUNNING_FILE]", __file__)
    print("[OUTPUT_DIR]", OUTPUT_DIR)
    print("[TERMINAL_LOG]", terminal_log_path)
    print("[COMMAND_FILE]", command_file_path)
    print("[CACHE_DIR]", CACHE_DIR)
    print("[EXTERNAL_GEODESIC_PATH]", EXTERNAL_GEODESIC_PATH or "None")
    print("[FIXED_LABEL_SOURCE_DIR]", FIXED_LABEL_SOURCE_DIR or "None")
    print("[CONFIG] active_losses = pair + local + label-coordinate-anchor")
    print("[CONFIG] all_train_CSI_participates = True")
    print("[CONFIG] label_protocols =", LABEL_PROTOCOLS)
    print("[CONFIG] seeds =", SEEDS)
    print("[CONFIG] label_selection =", LABEL_SELECTION)
    print("[CONFIG] label_batch_size =", LABEL_BATCH_SIZE)
    print("[CONFIG] require_graph_anchor_labels =", REQUIRE_GRAPH_ANCHOR_LABELS)
    print("[CONFIG] EPOCHS =", EPOCHS)
    print("[CONFIG] LR_MILESTONES =", LR_MILESTONES)
    print("[CONFIG] BATCH_SIZE =", BATCH_SIZE)
    print("[CONFIG] PAIRS_PER_EPOCH =", PAIRS_PER_EPOCH)
    print("[CONFIG] LOCAL_LOSS_EVERY =", LOCAL_LOSS_EVERY)
    print("[CONFIG] ALPHA_LOCAL =", ALPHA_LOCAL)
    print("[CONFIG] ALPHA_ANCHOR =", ALPHA_ANCHOR)
    print("[CONFIG] ANCHOR_START_EPOCH =", ANCHOR_START_EPOCH)
    print("[CONFIG] RESUME_SKIP_COMPLETED =", RESUME_SKIP_COMPLETED)
    print("[CONFIG] MERGE_EXISTING_RESULTS =", MERGE_EXISTING_RESULTS)
    print("[CONFIG] FINAL_EVAL_MODE =", FINAL_EVAL_MODE)

    train_csi, train_pos, train_geo, test_csi, test_pos, graph_anchor_indices, cache_metadata = load_inductive_cache()
    print(f"[Cache] loaded strict inductive cache from {CACHE_DIR}")
    print(f"[Split] train={len(train_csi)}, test={len(test_csi)}")
    print(f"[GraphAnchors] count={len(graph_anchor_indices)}, first10={graph_anchor_indices[:10].tolist()}")
    print("[LeakageCheck] pair/local geodesic is train-only. Test CSI is used only for QuickEval/final evaluation.")

    valid_geo = train_geo[np.isfinite(train_geo) & (train_geo > 0)]
    if len(valid_geo) == 0:
        raise RuntimeError("No valid positive geodesic distances found in train_geo.")
    scale_factor = float(np.median(valid_geo) / TARGET_GEO_MEDIAN)
    train_geo = train_geo / scale_factor
    print(f"[Scale Fix] train_geo scaled down by factor: {scale_factor:.4f}")

    q01, q30, q70, q50 = compute_distance_quantiles(train_geo)
    print(f"[Geo] q01={q01:.6f}, q30={q30:.6f}, q50={q50:.6f}, q70={q70:.6f}")
    local_margin = q30 if USE_FULL_Q30_MARGIN else 0.5 * q30
    local_neighbors = build_local_knn_from_geodesic(train_geo, LOCAL_K)
    print(f"[Local] k={LOCAL_K}, margin={local_margin:.6f}, every={LOCAL_LOSS_EVERY} mini-batches")

    def result_key(row):
        return (
            str(row.get("label_protocol")),
            int(row.get("seed")),
            str(row.get("final_eval_mode", FINAL_EVAL_MODE)).lower(),
        )

    all_csv = os.path.join(OUTPUT_DIR, "all_runs_results.csv")
    rows_by_key = {}
    partial_csv = os.path.join(OUTPUT_DIR, "all_runs_results_partial.csv")
    merge_source_csv = all_csv if os.path.exists(all_csv) else partial_csv
    if MERGE_EXISTING_RESULTS and os.path.exists(merge_source_csv):
        existing_df = pd.read_csv(merge_source_csv)
        for row in existing_df.to_dict("records"):
            rows_by_key[result_key(row)] = row
        print(f"[MergeExisting] loaded {len(rows_by_key)} rows from {merge_source_csv}")

    t0 = time.time()
    for protocol in LABEL_PROTOCOLS:
        for run_seed in SEEDS:
            run_dir = os.path.join(OUTPUT_DIR, protocol["name"], f"seed_{run_seed}")
            result_path = os.path.join(run_dir, "mainline_direct_results.csv")
            if RESUME_SKIP_COMPLETED and os.path.exists(result_path):
                prev = pd.read_csv(result_path)
                if len(prev) > 0:
                    row = prev.iloc[0].to_dict()
                    prev_mode = str(row.get("final_eval_mode", "best")).lower()
                    if prev_mode == FINAL_EVAL_MODE:
                        rows_by_key[result_key(row)] = row
                        print(f"[Resume] skip completed protocol={protocol['name']} seed={run_seed}: {result_path}")
                        pd.DataFrame(list(rows_by_key.values())).to_csv(os.path.join(OUTPUT_DIR, "all_runs_results_partial.csv"), index=False)
                        continue
                    print(
                        f"[Resume] existing result has final_eval_mode={prev_mode}; "
                        f"rerun with final_eval_mode={FINAL_EVAL_MODE}: {result_path}"
                    )
            print("\n" + "=" * 100)
            print(f"[RunStart] protocol={protocol['name']} seed={run_seed} output={run_dir}")
            print("=" * 100)
            row = train_one_run(
                run_output_dir=run_dir,
                protocol=protocol,
                run_seed=run_seed,
                train_csi=train_csi,
                train_pos=train_pos,
                train_geo=train_geo,
                test_csi=test_csi,
                test_pos=test_pos,
                local_neighbors=local_neighbors,
                local_margin=local_margin,
                graph_anchor_indices=graph_anchor_indices,
            )
            rows_by_key[result_key(row)] = row
            pd.DataFrame(list(rows_by_key.values())).to_csv(os.path.join(OUTPUT_DIR, "all_runs_results_partial.csv"), index=False)

    all_df = pd.DataFrame(list(rows_by_key.values()))
    all_df.to_csv(all_csv, index=False)

    metric_cols = ["MAE", "CDF50", "CDF90", "CT", "TW", "KS"]
    summary_rows = []
    present_protocols = set(all_df["label_protocol"].astype(str)) if len(all_df) else set()
    for protocol in ALL_LABEL_PROTOCOLS:
        if protocol["name"] not in present_protocols:
            continue
        sub = all_df[all_df["label_protocol"] == protocol["name"]]
        rec = {
            "label_protocol": protocol["name"],
            "label_mode": protocol["mode"],
            "label_value": protocol["value"],
            "label_count_mean": float(sub["label_count"].mean()),
            "label_ratio_mean": float(sub["label_ratio"].mean()),
            "num_seeds": int(len(sub)),
        }
        for col in metric_cols:
            rec[f"{col}_mean"] = float(sub[col].mean())
            rec[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        summary_rows.append(rec)
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(OUTPUT_DIR, "summary_mean_std.csv")
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 100)
    print("[All Runs Results]")
    print(all_df[["label_protocol", "seed", "label_count", "MAE", "CDF50", "CDF90", "CT", "TW", "KS"]].to_string(index=False))
    print("\n[Summary mean ± std over seeds]")
    display_cols = ["label_protocol", "label_count_mean"]
    for col in metric_cols:
        display_cols.extend([f"{col}_mean", f"{col}_std"])
    print(summary_df[display_cols].to_string(index=False))
    print(f"\nSaved all run results to: {all_csv}")
    print(f"Saved mean/std summary to: {summary_csv}")
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
