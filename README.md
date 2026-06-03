# AGGC Main Experiment Code

This folder is a clean AGGC-only code snapshot for the main cf0x label-ratio
experiment.

The AGGC result used in `result_view/exp1` and the best ablation column in
`result_view/exp3` is:

- method: `Anchor-Guided Graph + Proposed Learner`
- protocol: `label_010pct`
- coordinate-supervision anchors: `1680`
- 3-seed MAE: `0.29921629031499225 m`

## Scripts

- `scripts/aggc_cache_anchor_pangu_64_clean_cf0x.py`
  - Builds the train-only AGGC graph/cache with 64 graph-stage anchors.
- `scripts/aggc_dual_head_anchor_label_ratio_allcsi_3seed.py`
  - Trains/evaluates the AGGC proposed learner across label budgets.
  - Writes `all_runs_results.csv` and `summary_mean_std.csv`.
- `scripts/plot_aggc_mae_label_curve.py`
  - Recomputes AGGC mean/std metrics from `results/aggc/all_runs_results.csv`.
  - Redraws the MAE-vs-anchor curve.
  - Exports the `label_010pct` best ablation column.

## Lightweight Result Check

The lightweight AGGC records are kept under `results/aggc/`:

- `all_runs_results.csv`: per-seed AGGC results produced by the AGGC training script.
- `summary_mean_std_reference.csv`: original AGGC summary used by `result_view/exp1`.
- `summary_mean_std_recomputed.csv`: regenerated from `all_runs_results.csv`.
- `aggc_mae_label_curve.csv`: MAE-vs-anchor curve data.
- `aggc_mae_label_curve.svg`: regenerated MAE-vs-anchor curve.
- `aggc_label10_ablation_best_column.csv`: regenerated best ablation column for 10% anchors.

Regenerate the curve and 10% ablation column:

```bash
python3 acc/geo/main_exp/scripts/plot_aggc_mae_label_curve.py
```

Reproduce only the 10% anchor training/evaluation run:

```bash
CACHE_DIR=acc/geo/label_sensitive/data_anchor_pangu_64_clean_cf0x \
OUTPUT_DIR=acc/geo/main_exp/results/aggc_run_reproduce \
LABEL_PROTOCOL_FILTER=label_010pct \
SEEDS=29,31,42 \
FINAL_EVAL_MODE=last \
python3 acc/geo/main_exp/scripts/aggc_dual_head_anchor_label_ratio_allcsi_3seed.py
```

Large artifacts such as checkpoints, numpy arrays, cached datasets, and raw CSI
data are not copied here.
