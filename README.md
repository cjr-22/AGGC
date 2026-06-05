# AGGC: Anchor-Guided Geodesic Charting for Few-Label CSI Indoor Localization

This repository provides the main cache-building and training scripts for the
AGGC experiments.

The lightweight reference table in `results/aggc/paper_key_numbers.csv`
corresponds to the AGGC MAE results in Exp. 1.

The protocol is strictly inductive: the train/test split is performed before
graph construction, and test CSI is never used when computing the graph geodesic
prior.

Run all commands from this directory:

```bash
cd AGGC
```

The scripts assume they are located under scripts/.

## Layout

```text
AGGC/
  scripts/                         # cache and training scripts
  results/aggc/                    # lightweight reference results
  data/dichasus_cf0x/              # user-provided raw data
  cache/aggc_cf0x/                 # generated cache files
  outputs/aggc_cf0x_label_ratio/   # generated training outputs
```

Large data, cache, and training-output files should be ignored by git.

## Requirements

Use Python 3 with:

```text
numpy pandas matplotlib scipy scikit-learn tqdm tensorflow torch
```

A CUDA GPU is recommended for training.

## Prepare Data

The DICHASUS cf0x data are publicly available. Download the raw files and place
them in `data/dichasus_cf0x/`:

```text
dichasus-cf02.tfrecords
dichasus-cf03.tfrecords
dichasus-cf04.tfrecords
reftx-offsets-dichasus-cf02.json
reftx-offsets-dichasus-cf03.json
reftx-offsets-dichasus-cf04.json
```

## Scripts

`aggc_cache_anchor_pangu_64_clean_cf0x.py` builds the train-only graph-distance
cache.

`aggc_dual_head_anchor_label_ratio_allcsi_3seed.py` trains the dual-head AGGC
localization model using the generated cache.

Anchor-Pangu refers to the graph-distance cache construction module, while AGGC
refers to the full few-label localization framework.

## 1. Build Cache

```bash
python3 scripts/aggc_cache_anchor_pangu_64_clean_cf0x.py
```

The cache is written to `cache/aggc_cf0x/`. Key files include:

```text
csi_time_domain_train.npy
groundtruth_positions_train.npy
geodesic_soft_peak_train.npy
csi_time_domain_test.npy
groundtruth_positions_test.npy
metadata_adaptive_pangu_v2.json
```

## 2. Run Training

```bash
python3 scripts/aggc_dual_head_anchor_label_ratio_allcsi_3seed.py
```

By default, the script runs seeds `29,31,42` with these coordinate-anchor
budgets:

```text
label_100pct, label_050pct, label_010pct, label_005pct, label_001pct, label_64
```

Training outputs are written to `outputs/aggc_cf0x_label_ratio/`. Key files
include:

```text
all_runs_results.csv
summary_mean_std.csv
<label_protocol>/seed_<seed>/history.csv
<label_protocol>/seed_<seed>/mainline_direct_results.csv
```

## Useful Overrides

```bash
DATA_ROOT=...       # raw data directory
CACHE_DIR=...      # cache directory
OUTPUT_DIR=...     # training output directory
SEEDS=29,31,42
LABEL_PROTOCOL_FILTER=label_010pct
```

Example single-protocol run:

```bash
CACHE_DIR=cache/aggc_cf0x \
OUTPUT_DIR=outputs/aggc_cf0x_label10 \
LABEL_PROTOCOL_FILTER=label_010pct \
SEEDS=29,31,42 \
python3 scripts/aggc_dual_head_anchor_label_ratio_allcsi_3seed.py
```

## Small-Scale Sanity Check

```bash
MAX_SAMPLES_AFTER_SHARD=1000 python3 scripts/aggc_cache_anchor_pangu_64_clean_cf0x.py
EPOCHS=2 LABEL_PROTOCOL_FILTER=label_010pct SEEDS=29 python3 scripts/aggc_dual_head_anchor_label_ratio_allcsi_3seed.py
```

## Suggested `.gitignore`

```text
data/
cache/
outputs/
*.npy
*.npz
*.pt
*.pth
*.csv
*.log
terminal_run_log.txt
RUN_COMMANDS.txt
__pycache__/
.ipynb_checkpoints/
!results/
!results/**/
!results/**/*.csv
```
