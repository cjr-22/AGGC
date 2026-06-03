#!/usr/bin/env python3
"""Rebuild the AGGC MAE-vs-label curve from AGGC run results.

This script intentionally uses only the Python standard library so the
publication curve can be checked before installing the full training stack.

Input:
  results/aggc/all_runs_results.csv

Outputs:
  results/aggc/summary_mean_std_recomputed.csv
  results/aggc/aggc_mae_label_curve.csv
  results/aggc/aggc_mae_label_curve.svg
  results/aggc/aggc_label10_ablation_best_column.csv
"""

from __future__ import annotations

import csv
import math
from pathlib import Path


PROTOCOLS = [
    "label_100pct",
    "label_050pct",
    "label_010pct",
    "label_005pct",
    "label_001pct",
    "label_64",
    "label_32",
    "label_16",
    "label_8",
    "label_4",
]

METRICS = ["MAE", "CDF50", "CDF90", "CT", "TW", "KS"]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def fnum(value: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def recompute_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    out = []
    for protocol in PROTOCOLS:
        sub = [r for r in rows if r.get("label_protocol") == protocol]
        if not sub:
            continue

        rec: dict[str, object] = {
            "label_protocol": protocol,
            "label_mode": sub[0].get("label_mode", ""),
            "label_value": fnum(sub[0].get("label_value", "")),
            "label_count_mean": mean([fnum(r["label_count"]) for r in sub]),
            "label_ratio_mean": mean([fnum(r["label_ratio"]) for r in sub]),
            "num_seeds": len(sub),
        }
        for metric in METRICS:
            vals = [fnum(r.get(metric, "")) for r in sub]
            vals = [v for v in vals if math.isfinite(v)]
            rec[f"{metric}_mean"] = mean(vals) if vals else math.nan
            rec[f"{metric}_std"] = sample_std(vals) if vals else math.nan
        out.append(rec)
    return out


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_curve_rows(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for rec in summary:
        rows.append(
            {
                "label_protocol": rec["label_protocol"],
                "anchor_count": int(round(float(rec["label_count_mean"]))),
                "MAE_mean": rec["MAE_mean"],
                "MAE_std": rec["MAE_std"],
            }
        )
    return rows


def write_svg(path: Path, curve_rows: list[dict[str, object]]) -> None:
    width, height = 840, 520
    left, right, top, bottom = 82, 28, 36, 86
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_y = max(float(r["MAE_mean"]) for r in curve_rows) * 1.12
    max_y = max(max_y, 1.0)

    def x_at(i: int) -> float:
        if len(curve_rows) == 1:
            return left + plot_w / 2
        return left + i * plot_w / (len(curve_rows) - 1)

    def y_at(v: float) -> float:
        return top + plot_h - (v / max_y) * plot_h

    points = [(x_at(i), y_at(float(r["MAE_mean"]))) for i, r in enumerate(curve_rows)]
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)

    y_ticks = 5
    tick_lines = []
    for t in range(y_ticks + 1):
        value = max_y * t / y_ticks
        y = y_at(value)
        tick_lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" '
            'stroke="#e6e6e6" stroke-width="1"/>'
        )
        tick_lines.append(
            f'<text x="{left-12}" y="{y+4:.2f}" text-anchor="end" '
            f'font-size="13">{value:.2f}</text>'
        )

    x_labels = []
    for i, rec in enumerate(curve_rows):
        x = x_at(i)
        label = str(rec["anchor_count"])
        x_labels.append(
            f'<text x="{x:.2f}" y="{height-48}" text-anchor="end" '
            f'transform="rotate(-32 {x:.2f} {height-48})" font-size="13">{label}</text>'
        )

    markers = []
    for (x, y), rec in zip(points, curve_rows):
        markers.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#1f77b4"/>')
        markers.append(
            f'<title>{rec["label_protocol"]}: MAE={float(rec["MAE_mean"]):.4f} m</title>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width/2:.1f}" y="24" text-anchor="middle" font-size="18" font-weight="bold">AGGC MAE vs. Coordinate-Supervision Anchors</text>
{''.join(tick_lines)}
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333" stroke-width="1.4"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333" stroke-width="1.4"/>
<polyline points="{polyline}" fill="none" stroke="#1f77b4" stroke-width="3"/>
{''.join(markers)}
{''.join(x_labels)}
<text x="{width/2:.1f}" y="{height-12}" text-anchor="middle" font-size="15" font-weight="bold">Number of Coordinate-Supervision Anchors</text>
<text x="20" y="{height/2:.1f}" text-anchor="middle" font-size="15" font-weight="bold" transform="rotate(-90 20 {height/2:.1f})">MAE (m)</text>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def write_label10_ablation_column(path: Path, summary: list[dict[str, object]]) -> None:
    label10 = next((r for r in summary if r["label_protocol"] == "label_010pct"), None)
    if label10 is None:
        raise RuntimeError("label_010pct is missing from AGGC summary.")

    method_col = "Anchor-Guided Graph + Proposed Learner"
    rows = [
        {"metric": "MAE", "direction": "lower", method_col: label10["MAE_mean"]},
        {"metric": "CDF90", "direction": "lower", method_col: label10["CDF90_mean"]},
        {"metric": "TW", "direction": "higher", method_col: label10["TW_mean"]},
        {"metric": "KS", "direction": "lower", method_col: label10["KS_mean"]},
    ]
    write_csv(path, rows, ["metric", "direction", method_col])


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    result_dir = root / "results" / "aggc"
    all_runs_path = result_dir / "all_runs_results.csv"
    rows = read_rows(all_runs_path)
    summary = recompute_summary(rows)

    summary_fields = [
        "label_protocol",
        "label_mode",
        "label_value",
        "label_count_mean",
        "label_ratio_mean",
        "num_seeds",
    ]
    for metric in METRICS:
        summary_fields.extend([f"{metric}_mean", f"{metric}_std"])

    write_csv(result_dir / "summary_mean_std_recomputed.csv", summary, summary_fields)

    curve_rows = build_curve_rows(summary)
    write_csv(
        result_dir / "aggc_mae_label_curve.csv",
        curve_rows,
        ["label_protocol", "anchor_count", "MAE_mean", "MAE_std"],
    )
    write_svg(result_dir / "aggc_mae_label_curve.svg", curve_rows)
    write_label10_ablation_column(result_dir / "aggc_label10_ablation_best_column.csv", summary)
    print(f"Wrote {result_dir / 'aggc_mae_label_curve.svg'}")


if __name__ == "__main__":
    main()
