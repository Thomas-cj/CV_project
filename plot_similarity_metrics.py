#!/usr/bin/env python3
"""
Plot Grad-CAM (ResNet-18) vs. LeGrad (DeiT-Tiny) cosine similarity and Pearson r
from compare_gradcam_legrad.py outputs (summary_similarity.csv and optional
per_image_similarity.npz).

Generates three subfolders under --output-dir:
  curves/     00_average_all_corruptions + 15 per-corruption plots + 3x5/5x3 grid
              comparing Cosine Similarity vs. Pearson r across Clean and L1-5.
  agreement/  00_average_same_vs_diff + 15 per-corruption plots + grid + gap bars
              comparing same_pred vs. diff_pred (plus same_pred % share strip).
  summary/    category_and_corruption_means, distributions_same_vs_diff (from .npz),
              correctness_4way_breakdown (from .npz), and zero_map_diagnostics.

Usage:
  # Auto-discover summary_similarity.csv and per_image_similarity.npz inside a run dir
  python plot_similarity_metrics.py \
    --input-dir ./outputs/gradcam_vs_legrad_pred \
    --output-dir ./outputs/gradcam_vs_legrad_pred/plots \
    --also-pdf

  # Explicit paths with annotations on individual curves
  python plot_similarity_metrics.py \
    --csv ./outputs/gradcam_vs_legrad_pred/summary_similarity.csv \
    --npz ./outputs/gradcam_vs_legrad_pred/per_image_similarity.npz \
    --output-dir ./outputs/similarity_plots \
    --annotate --also-pdf

  # CSV-only mode (gracefully skips .npz-only panels)
  python plot_similarity_metrics.py \
    --csv ./outputs/gradcam_vs_legrad_pred/summary_similarity.csv \
    --output-dir ./outputs/similarity_plots
"""

import argparse
import csv
import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import numpy as np

CORRUPTION_ORDER: Tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "frosted_glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic",
    "pixelate",
    "jpeg",
)

DISPLAY_NAMES: Dict[str, str] = {
    "gaussian_noise": "Gaussian Noise",
    "shot_noise": "Shot Noise",
    "impulse_noise": "Impulse Noise",
    "defocus_blur": "Defocus Blur",
    "frosted_glass_blur": "Frosted Glass Blur",
    "motion_blur": "Motion Blur",
    "zoom_blur": "Zoom Blur",
    "snow": "Snow",
    "frost": "Frost",
    "fog": "Fog",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "elastic": "Elastic",
    "pixelate": "Pixelate",
    "jpeg": "JPEG",
}

CORRUPTION_CATEGORIES: Dict[str, str] = {
    "gaussian_noise": "noise",
    "shot_noise": "noise",
    "impulse_noise": "noise",
    "defocus_blur": "blur",
    "frosted_glass_blur": "blur",
    "motion_blur": "blur",
    "zoom_blur": "blur",
    "snow": "weather",
    "frost": "weather",
    "fog": "weather",
    "brightness": "weather",
    "contrast": "digital",
    "elastic": "digital",
    "pixelate": "digital",
    "jpeg": "digital",
}

CATEGORY_ORDER: Tuple[str, ...] = ("noise", "blur", "weather", "digital")

CATEGORY_COLORS: Dict[str, str] = {
    "noise": "#c0392b",
    "blur": "#2980b9",
    "weather": "#16a085",
    "digital": "#8e44ad",
}

# Metric palette (matches plot_corruption_metrics.py)
COS_COLOR = "#1f5a99"
PEAR_COLOR = "#d95f02"

# Prediction-agreement palette (distinct from metric hues, colorblind-safe)
SAME_COLOR = "#167c6f"
DIFF_COLOR = "#a83279"

# 4-way correctness palette
CORR4_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("both_correct", "Both Correct", "#1b7837"),
    ("r18_only", "ResNet-18 Only", "#2980b9"),
    ("deit_only", "DeiT-Tiny Only", "#d95f02"),
    ("both_wrong", "Both Wrong", "#7f8c8d"),
)


@dataclass
class MetricDist:
    mean: float = float("nan")
    std: float = float("nan")
    median: float = float("nan")
    q25: float = float("nan")
    q75: float = float("nan")
    n_valid: int = 0


@dataclass
class ConditionRecord:
    condition: str
    corruption: str
    category: str
    level: int  # 0 for clean, 1..5 for corruptions
    n_total: int = 0
    n_zero_resnet: int = 0
    n_zero_deit: int = 0
    resnet_acc_pct: float = float("nan")
    deit_acc_pct: float = float("nan")
    cos_all: MetricDist = field(default_factory=MetricDist)
    pear_all: MetricDist = field(default_factory=MetricDist)
    cos_same: MetricDist = field(default_factory=MetricDist)
    cos_diff: MetricDist = field(default_factory=MetricDist)
    pear_same: MetricDist = field(default_factory=MetricDist)
    pear_diff: MetricDist = field(default_factory=MetricDist)
    cos_both_correct: float = float("nan")
    cos_both_wrong: float = float("nan")
    pear_both_correct: float = float("nan")
    pear_both_wrong: float = float("nan")
    n_same: Optional[int] = None
    n_diff: Optional[int] = None
    same_pct: Optional[float] = None


@dataclass
class SimilarityDataset:
    clean: Optional[ConditionRecord]
    by_corr: Dict[str, List[ConditionRecord]]  # sorted by level 1..5
    records: Dict[str, ConditionRecord]        # keyed by condition name
    has_npz: bool
    npz_data: Optional[Dict[str, np.ndarray]]
    cond_to_npz_idx: Dict[str, int]


def _parse_float(value: Optional[str]) -> float:
    if value is None:
        return float("nan")
    s = value.strip()
    if not s or s == "-":
        return float("nan")
    return float(s)


def _safe_mean(values: List[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def _safe_std(values: List[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(statistics.stdev(finite)) if len(finite) > 1 else 0.0


def _percentile(values: List[float], q: float) -> float:
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return float("nan")
    if len(finite) == 1:
        return finite[0]
    pos = (len(finite) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return finite[lo]
    return finite[lo] + (finite[hi] - finite[lo]) * (pos - lo)


def _array_dist(arr: np.ndarray) -> MetricDist:
    finite = arr[np.isfinite(arr)].astype(np.float64)
    if finite.size == 0:
        return MetricDist()
    q25, med, q75 = np.percentile(finite, [25.0, 50.0, 75.0])
    return MetricDist(
        mean=float(np.mean(finite)),
        std=float(np.std(finite)),
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        n_valid=int(finite.size),
    )


def _load_data(csv_path: str, npz_path: Optional[str]) -> SimilarityDataset:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    records: Dict[str, ConditionRecord] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {
            "condition", "corruption", "category", "level",
            "cos_mean", "pearson_mean", "cos_same_pred", "cos_diff_pred",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

        for row in reader:
            cond = row["condition"].strip()
            corr = row["corruption"].strip()
            cat = row["category"].strip()
            lvl_str = row["level"].strip()

            # Skip pre-aggregated summary rows; we recompute cleanly from pairing rows
            if corr.startswith("mean_") or cond.startswith("mean_"):
                continue

            if corr == "clean":
                level = 0
            else:
                try:
                    level = int(lvl_str)
                except ValueError:
                    continue

            n_total = int(row.get("n_total", 0) or 0)
            n_valid_cos = int(row.get("n_valid_cos", 0) or 0)
            rec = ConditionRecord(
                condition=cond,
                corruption=corr,
                category=cat,
                level=level,
                n_total=n_total,
                n_zero_resnet=int(row.get("n_zero_resnet", 0) or 0),
                n_zero_deit=int(row.get("n_zero_deit", 0) or 0),
                resnet_acc_pct=_parse_float(row.get("resnet_acc_pct")),
                deit_acc_pct=_parse_float(row.get("deit_acc_pct")),
                cos_all=MetricDist(
                    mean=_parse_float(row.get("cos_mean")),
                    std=_parse_float(row.get("cos_std")),
                    median=_parse_float(row.get("cos_median")),
                    q25=_parse_float(row.get("cos_q25")),
                    q75=_parse_float(row.get("cos_q75")),
                    n_valid=n_valid_cos,
                ),
                pear_all=MetricDist(
                    mean=_parse_float(row.get("pearson_mean")),
                    std=_parse_float(row.get("pearson_std")),
                    median=_parse_float(row.get("pearson_median")),
                    n_valid=0,
                ),
                cos_same=MetricDist(mean=_parse_float(row.get("cos_same_pred"))),
                cos_diff=MetricDist(mean=_parse_float(row.get("cos_diff_pred"))),
                cos_both_correct=_parse_float(row.get("cos_both_correct")),
                cos_both_wrong=_parse_float(row.get("cos_both_wrong")),
                pear_both_correct=_parse_float(row.get("pearson_both_correct")),
                pear_both_wrong=_parse_float(row.get("pearson_both_wrong")),
            )
            records[cond] = rec

    npz_data: Optional[Dict[str, np.ndarray]] = None
    cond_to_idx: Dict[str, int] = {}
    has_npz = False

    if npz_path is not None:
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as z:
            required_npz = {"conditions", "gt", "cos_sim", "pearson_r", "r_pred", "d_pred"}
            missing_npz = required_npz - set(z.files)
            if missing_npz:
                raise ValueError(f"{npz_path} is missing required arrays: {sorted(missing_npz)}")
            npz_data = {k: z[k] for k in z.files}
        has_npz = True

        conditions_arr = [str(c) for c in npz_data["conditions"].tolist()]
        cond_to_idx = {name: i for i, name in enumerate(conditions_arr)}
        gt_all = npz_data["gt"].astype(np.int64)

        for cond_name, rec in records.items():
            ci = cond_to_idx.get(cond_name)
            if ci is None:
                continue
            cos = npz_data["cos_sim"][ci]
            pea = npz_data["pearson_r"][ci]
            rp = npz_data["r_pred"][ci].astype(np.int64)
            dp = npz_data["d_pred"][ci].astype(np.int64)

            same = rp == dp
            diff = ~same
            r_ok = rp == gt_all
            d_ok = dp == gt_all
            both_ok = r_ok & d_ok
            both_bad = (~r_ok) & (~d_ok)

            rec.n_total = int(cos.size)
            rec.cos_all = _array_dist(cos)
            rec.pear_all = _array_dist(pea)
            rec.cos_same = _array_dist(cos[same])
            rec.cos_diff = _array_dist(cos[diff])
            rec.pear_same = _array_dist(pea[same])
            rec.pear_diff = _array_dist(pea[diff])
            rec.cos_both_correct = _array_dist(cos[both_ok]).mean
            rec.cos_both_wrong = _array_dist(cos[both_bad]).mean
            rec.pear_both_correct = _array_dist(pea[both_ok]).mean
            rec.pear_both_wrong = _array_dist(pea[both_bad]).mean
            rec.n_same = int(same.sum())
            rec.n_diff = int(diff.sum())
            rec.same_pct = float(same.mean() * 100.0) if same.size else float("nan")

            if "zero_r" in npz_data:
                rec.n_zero_resnet = int(npz_data["zero_r"][ci].sum())
            if "zero_d" in npz_data:
                rec.n_zero_deit = int(npz_data["zero_d"][ci].sum())

    clean = records.get("clean")
    by_corr: Dict[str, List[ConditionRecord]] = {}
    for rec in records.values():
        if rec.corruption != "clean":
            by_corr.setdefault(rec.corruption, []).append(rec)
    for recs in by_corr.values():
        recs.sort(key=lambda r: r.level)

    return SimilarityDataset(
        clean=clean,
        by_corr=by_corr,
        records=records,
        has_npz=has_npz,
        npz_data=npz_data,
        cond_to_npz_idx=cond_to_idx,
    )


def _save_fig(fig: plt.Figure, path_no_ext: str, fmt: str, also_pdf: bool, dpi: int) -> None:
    fig.savefig(f"{path_no_ext}.{fmt}", dpi=dpi, bbox_inches="tight", facecolor="white")
    if also_pdf and fmt.lower() != "pdf":
        fig.savefig(f"{path_no_ext}.pdf", dpi=dpi, bbox_inches="tight", facecolor="white")


def _compute_ylim(values: List[float], auto_ylim: bool, default_lo: float = -0.2) -> Tuple[float, float]:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return default_lo, 1.05
    vmin, vmax = min(finite), max(finite)
    if auto_ylim:
        pad = max(0.05, 0.12 * (vmax - vmin))
        return max(-1.05, vmin - pad), min(1.08, vmax + pad)
    lo = default_lo
    if vmin < lo:
        lo = max(-1.05, math.floor((vmin - 0.05) * 10.0) / 10.0)
    hi = 1.05 if vmax <= 1.0 else min(1.08, vmax + 0.05)
    return lo, hi


def _style_severity_axes(
    ax: plt.Axes,
    include_clean: bool,
    levels: List[int],
    all_ys: List[float],
    auto_ylim: bool,
    default_lo: float = -0.2,
    compact: bool = False,
) -> None:
    y_lo, y_hi = _compute_ylim(all_ys, auto_ylim=auto_ylim, default_lo=default_lo)
    ax.set_ylim(y_lo, y_hi)

    if y_lo < 0.0 < y_hi:
        ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.55, zorder=1)

    if include_clean:
        ticks = [0] + levels
        labels = ["Clean"] + [str(l) for l in levels]
        ax.axvline(0.5, color="#bbbbbb", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_xlim(-0.35, max(levels) + 0.35 if levels else 0.5)
    else:
        ticks = list(levels)
        labels = [str(l) for l in levels]
        ax.set_xlim((min(levels) - 0.3) if levels else 0.7, (max(levels) + 0.3) if levels else 5.3)

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)

    if not auto_ylim and (y_hi - y_lo) >= 0.8:
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))

    ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(labelsize=8.3 if compact else 9.3, colors="#222222")


def _annotate_pair(
    ax: plt.Axes,
    xs: List[int],
    ys_top_pref: List[float],
    ys_bot_pref: List[float],
    color_a: str,
    color_b: str,
    fontsize: float = 7.7,
) -> None:
    y_lo, y_hi = ax.get_ylim()
    span = max(y_hi - y_lo, 0.2)
    for x, ya, yb in zip(xs, ys_top_pref, ys_bot_pref):
        if not (math.isfinite(ya) and math.isfinite(yb)):
            if math.isfinite(ya):
                ax.annotate(f"{ya:.2f}", (x, ya), xytext=(0, 7), textcoords="offset points",
                            ha="center", va="bottom", fontsize=fontsize, color=color_a, fontweight="semibold")
            if math.isfinite(yb):
                ax.annotate(f"{yb:.2f}", (x, yb), xytext=(0, -10), textcoords="offset points",
                            ha="center", va="top", fontsize=fontsize, color=color_b, fontweight="semibold")
            continue

        if ya >= yb:
            off_a, va_a = 7, "bottom"
            off_b, va_b = -10, "top"
        else:
            off_b, va_b = 7, "bottom"
            off_a, va_a = -10, "top"

        if ya > y_hi - 0.08 * span and abs(ya - yb) > 0.1 * span:
            off_a, va_a = -10, "top"
        if yb < y_lo + 0.07 * span and abs(ya - yb) > 0.1 * span:
            off_b, va_b = 7, "bottom"

        ax.annotate(f"{ya:.2f}", (x, ya), xytext=(0, off_a), textcoords="offset points",
                    ha="center", va=va_a, fontsize=fontsize, color=color_a, fontweight="semibold")
        ax.annotate(f"{yb:.2f}", (x, yb), xytext=(0, off_b), textcoords="offset points",
                    ha="center", va=va_b, fontsize=fontsize, color=color_b, fontweight="semibold")


def _present_corruptions(data: SimilarityDataset) -> List[str]:
    ordered = [c for c in CORRUPTION_ORDER if c in data.by_corr]
    extras = sorted(c for c in data.by_corr if c not in CORRUPTION_ORDER)
    return ordered + extras


def _present_levels(data: SimilarityDataset) -> List[int]:
    lvls = sorted({r.level for recs in data.by_corr.values() for r in recs})
    return lvls or [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Section 1: Cosine Similarity vs. Pearson r curves (per corruption + average)
# ---------------------------------------------------------------------------

def _plot_cos_vs_pearson_on_ax(
    ax: plt.Axes,
    recs: List[ConditionRecord],
    clean: Optional[ConditionRecord],
    levels: List[int],
    include_clean: bool,
    auto_ylim: bool,
    per_corr_spread: str,
    show_median: bool,
    annotate: bool,
    compact: bool,
    title: str,
    title_color: str,
    subtitle: Optional[str] = None,
) -> None:
    xs: List[int] = []
    cos_m, cos_lo, cos_hi, cos_med = [], [], [], []
    pear_m, pear_lo, pear_hi, pear_med = [], [], [], []

    ordered = []
    if include_clean and clean is not None:
        ordered.append(clean)
    ordered.extend(recs)

    for r in ordered:
        xs.append(r.level)
        cos_m.append(r.cos_all.mean)
        cos_med.append(r.cos_all.median)
        pear_m.append(r.pear_all.mean)
        pear_med.append(r.pear_all.median)

        if per_corr_spread == "iqr" and math.isfinite(r.cos_all.q25) and math.isfinite(r.cos_all.q75):
            cos_lo.append(r.cos_all.q25)
            cos_hi.append(r.cos_all.q75)
        elif per_corr_spread == "std" and math.isfinite(r.cos_all.std):
            cos_lo.append(r.cos_all.mean - r.cos_all.std)
            cos_hi.append(r.cos_all.mean + r.cos_all.std)
        else:
            cos_lo.append(r.cos_all.mean)
            cos_hi.append(r.cos_all.mean)

        if per_corr_spread == "iqr" and math.isfinite(r.pear_all.q25) and math.isfinite(r.pear_all.q75):
            pear_lo.append(r.pear_all.q25)
            pear_hi.append(r.pear_all.q75)
        elif per_corr_spread == "std" and math.isfinite(r.pear_all.std):
            pear_lo.append(r.pear_all.mean - r.pear_all.std)
            pear_hi.append(r.pear_all.mean + r.pear_all.std)
        else:
            pear_lo.append(r.pear_all.mean)
            pear_hi.append(r.pear_all.mean)

    all_ys = cos_m + pear_m
    if per_corr_spread != "none":
        all_ys += cos_lo + cos_hi + pear_lo + pear_hi
        ax.fill_between(xs, cos_lo, cos_hi, color=COS_COLOR, alpha=0.12, linewidth=0, zorder=1)
        ax.fill_between(xs, pear_lo, pear_hi, color=PEAR_COLOR, alpha=0.12, linewidth=0, zorder=1)

    if include_clean and clean is not None:
        if math.isfinite(clean.cos_all.mean):
            ax.axhline(clean.cos_all.mean, color=COS_COLOR, linestyle=":", linewidth=0.95, alpha=0.45, zorder=1)
        if math.isfinite(clean.pear_all.mean):
            ax.axhline(clean.pear_all.mean, color=PEAR_COLOR, linestyle=":", linewidth=0.95, alpha=0.45, zorder=1)

    lw = 1.7 if compact else 2.3
    ms = 4.5 if compact else 6.0

    ax.plot(xs, cos_m, color=COS_COLOR, linestyle="-", marker="o", linewidth=lw, markersize=ms, zorder=4)
    ax.plot(xs, pear_m, color=PEAR_COLOR, linestyle="--", marker="s", linewidth=lw, markersize=ms, zorder=3)

    if show_median:
        if any(math.isfinite(v) for v in cos_med):
            ax.plot(xs, cos_med, color=COS_COLOR, linestyle=":", marker="^", linewidth=1.1,
                    markersize=3.4 if compact else 4.2, alpha=0.75, zorder=2)
        if any(math.isfinite(v) for v in pear_med):
            ax.plot(xs, pear_med, color=PEAR_COLOR, linestyle=":", marker="v", linewidth=1.1,
                    markersize=3.4 if compact else 4.2, alpha=0.75, zorder=2)

    _style_severity_axes(
        ax, include_clean=include_clean, levels=levels,
        all_ys=all_ys, auto_ylim=auto_ylim, default_lo=-0.2, compact=compact,
    )

    if annotate and not compact:
        _annotate_pair(ax, xs, cos_m, pear_m, COS_COLOR, PEAR_COLOR, fontsize=7.8)

    if compact:
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=title_color, pad=6)
    else:
        ax.set_title(title, fontsize=12.4, fontweight="bold", color="#111111", pad=18 if subtitle else 10)
        if subtitle:
            ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=9.0, fontweight="semibold", color=title_color)


def save_cosine_vs_pearson_plots(
    data: SimilarityDataset,
    out_dir: str,
    include_clean: bool,
    auto_ylim: bool,
    per_corr_spread: str,
    avg_spread: str,
    show_median: bool,
    annotate: bool,
    grid_shape: str,
    skip_individual: bool,
    skip_grid: bool,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    corrs = _present_corruptions(data)
    levels = _present_levels(data)

    spread_label = None
    if per_corr_spread == "iqr":
        spread_label = "Per-image IQR (25th–75th pct.)"
    elif per_corr_spread == "std":
        spread_label = "Per-image ±1 SD"

    def _legend_handles(s_label: Optional[str], include_clean_ref: bool) -> List:
        hs = [
            Line2D([0], [0], color=COS_COLOR, linestyle="-", marker="o", linewidth=2.1, markersize=5.8,
                   label="Cosine Similarity (mean)"),
            Line2D([0], [0], color=PEAR_COLOR, linestyle="--", marker="s", linewidth=2.1, markersize=5.5,
                   label="Pearson r (mean)"),
        ]
        if show_median:
            hs.append(
                Line2D([0], [0], color="#555555", linestyle=":", marker="^", linewidth=1.2, markersize=4.2,
                       label="Median")
            )
        if include_clean_ref:
            hs.append(
                Line2D([0], [0], color="#777777", linestyle=":", linewidth=1.1, alpha=0.7,
                       label="Clean baseline")
            )
        if s_label:
            hs.append(Patch(facecolor="#666666", edgecolor="none", alpha=0.16, label=s_label))
        return hs

    # 1. Averaged curve across all corruptions per severity level
    avg_xs: List[int] = []
    avg_cm, avg_clo, avg_chi = [], [], []
    avg_pm, avg_plo, avg_phi = [], [], []

    if include_clean and data.clean is not None:
        avg_xs.append(0)
        avg_cm.append(data.clean.cos_all.mean)
        avg_clo.append(data.clean.cos_all.mean)
        avg_chi.append(data.clean.cos_all.mean)
        avg_pm.append(data.clean.pear_all.mean)
        avg_plo.append(data.clean.pear_all.mean)
        avg_phi.append(data.clean.pear_all.mean)

    all_non_clean_cos, all_non_clean_pear = [], []
    for lvl in levels:
        c_vals = [r.cos_all.mean for c in corrs for r in data.by_corr[c] if r.level == lvl]
        p_vals = [r.pear_all.mean for c in corrs for r in data.by_corr[c] if r.level == lvl]
        all_non_clean_cos.extend(c_vals)
        all_non_clean_pear.extend(p_vals)
        avg_xs.append(lvl)
        cm, pm = _safe_mean(c_vals), _safe_mean(p_vals)
        avg_cm.append(cm)
        avg_pm.append(pm)
        if avg_spread == "iqr":
            avg_clo.append(_percentile(c_vals, 25.0))
            avg_chi.append(_percentile(c_vals, 75.0))
            avg_plo.append(_percentile(p_vals, 25.0))
            avg_phi.append(_percentile(p_vals, 75.0))
        elif avg_spread == "std":
            cs, ps = _safe_std(c_vals), _safe_std(p_vals)
            avg_clo.append(cm - cs)
            avg_chi.append(cm + cs)
            avg_plo.append(pm - ps)
            avg_phi.append(pm + ps)
        else:
            avg_clo.append(cm)
            avg_chi.append(cm)
            avg_plo.append(pm)
            avg_phi.append(pm)

    fig, ax = plt.subplots(figsize=(7.2, 4.7), facecolor="white")
    all_ys = avg_cm + avg_pm
    if avg_spread != "none":
        all_ys += avg_clo + avg_chi + avg_plo + avg_phi
        ax.fill_between(avg_xs, avg_clo, avg_chi, color=COS_COLOR, alpha=0.14, linewidth=0, zorder=1)
        ax.fill_between(avg_xs, avg_plo, avg_phi, color=PEAR_COLOR, alpha=0.14, linewidth=0, zorder=1)

    if include_clean and data.clean is not None:
        ax.axhline(data.clean.cos_all.mean, color=COS_COLOR, linestyle=":", linewidth=1.0, alpha=0.45, zorder=1)
        ax.axhline(data.clean.pear_all.mean, color=PEAR_COLOR, linestyle=":", linewidth=1.0, alpha=0.45, zorder=1)

    ax.plot(avg_xs, avg_cm, color=COS_COLOR, linestyle="-", marker="o", linewidth=2.4, markersize=6.4, zorder=4)
    ax.plot(avg_xs, avg_pm, color=PEAR_COLOR, linestyle="--", marker="s", linewidth=2.4, markersize=6.2, zorder=3)
    _style_severity_axes(ax, include_clean=include_clean, levels=levels, all_ys=all_ys, auto_ylim=auto_ylim, default_lo=-0.2)
    if annotate:
        _annotate_pair(ax, avg_xs, avg_cm, avg_pm, COS_COLOR, PEAR_COLOR, fontsize=8.0)

    overall_c = _safe_mean(all_non_clean_cos)
    overall_p = _safe_mean(all_non_clean_pear)
    clean_note = (
        f"  •  Clean cos {data.clean.cos_all.mean:.3f} / r {data.clean.pear_all.mean:.3f}"
        if data.clean is not None else ""
    )
    ax.set_title(
        f"Grad-CAM vs. LeGrad — All {len(corrs)} Corruptions (Macro Avg)",
        fontsize=12.4, fontweight="bold", color="#111111", pad=18,
    )
    ax.text(
        0.5, 1.02,
        f"Mean (L1–5): cos {overall_c:.3f}  •  Pearson r {overall_p:.3f}{clean_note}",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=9.0, fontweight="semibold", color="#444444",
    )
    ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
    ax.set_ylabel("Similarity", fontsize=10.5, labelpad=6)

    avg_spread_lbl = {
        "iqr": "IQR across corruptions",
        "std": "±1 SD across corruptions",
        "none": None,
    }[avg_spread]
    hs = [
        Line2D([0], [0], color=COS_COLOR, linestyle="-", marker="o", linewidth=2.2, markersize=5.8,
               label="Cosine Similarity (macro mean)"),
        Line2D([0], [0], color=PEAR_COLOR, linestyle="--", marker="s", linewidth=2.2, markersize=5.5,
               label="Pearson r (macro mean)"),
    ]
    if avg_spread_lbl:
        hs.append(Patch(facecolor="#666666", edgecolor="none", alpha=0.16, label=avg_spread_lbl))
    ax.legend(handles=hs, loc="best", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8)

    fig.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "00_average_all_corruptions"), fmt, also_pdf, dpi)
    plt.close(fig)

    # 2. 15 individual corruption graphs
    if not skip_individual:
        for idx, corr in enumerate(corrs, start=1):
            recs = data.by_corr[corr]
            cat = CORRUPTION_CATEGORIES.get(corr, recs[0].category)
            cat_color = CATEGORY_COLORS.get(cat, "#444444")
            m_cos = _safe_mean([r.cos_all.mean for r in recs])
            m_pea = _safe_mean([r.pear_all.mean for r in recs])
            fig, ax = plt.subplots(figsize=(6.8, 4.4), facecolor="white")
            _plot_cos_vs_pearson_on_ax(
                ax, recs, data.clean, levels,
                include_clean=include_clean,
                auto_ylim=auto_ylim,
                per_corr_spread=per_corr_spread,
                show_median=show_median,
                annotate=annotate,
                compact=False,
                title=f"{DISPLAY_NAMES.get(corr, corr)} — Grad-CAM vs. LeGrad",
                title_color=cat_color,
                subtitle=f"{cat.upper()}  |  Mean (L1–5): cos {m_cos:.3f}  •  Pearson r {m_pea:.3f}",
            )
            ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
            ax.set_ylabel("Similarity", fontsize=10.5, labelpad=6)
            ax.legend(
                handles=_legend_handles(spread_label, include_clean and data.clean is not None),
                loc="best", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.6,
            )
            fig.tight_layout()
            _save_fig(fig, os.path.join(out_dir, f"{idx:02d}_{corr}"), fmt, also_pdf, dpi)
            plt.close(fig)

    # 3. Overview grid (3x5 or 5x3)
    if not skip_grid and corrs:
        nrows, ncols = (3, 5) if grid_shape == "3x5" else (5, 3)
        if len(corrs) < nrows * ncols:
            ncols = min(5, len(corrs))
            nrows = math.ceil(len(corrs) / ncols)
        figsize = (3.5 * ncols, 3.15 * nrows + 1.0)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="white", squeeze=False)
        axes_flat = axes.flatten()

        for i, corr in enumerate(corrs):
            recs = data.by_corr[corr]
            cat = CORRUPTION_CATEGORIES.get(corr, recs[0].category)
            cat_color = CATEGORY_COLORS.get(cat, "#444444")
            ax = axes_flat[i]
            _plot_cos_vs_pearson_on_ax(
                ax, recs, data.clean, levels,
                include_clean=include_clean,
                auto_ylim=auto_ylim,
                per_corr_spread=per_corr_spread,
                show_median=show_median,
                annotate=False,
                compact=True,
                title=f"{DISPLAY_NAMES.get(corr, corr)} [{cat.upper()}]",
                title_color=cat_color,
            )
            r_i, c_i = divmod(i, ncols)
            if c_i == 0:
                ax.set_ylabel("Similarity", fontsize=9.5)
            if r_i == nrows - 1:
                ax.set_xlabel("Severity Level", fontsize=9.5)

        for j in range(len(corrs), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(
            "ResNet-18 Grad-CAM vs. DeiT-Tiny LeGrad — Cosine Similarity & Pearson r",
            fontsize=14.0, fontweight="bold", y=0.985, color="#111111",
        )
        fig.legend(
            handles=_legend_handles(spread_label, include_clean and data.clean is not None),
            loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=False, fontsize=9.6,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
        _save_fig(fig, os.path.join(out_dir, "all_15_corruptions_grid"), fmt, also_pdf, dpi)
        plt.close(fig)

    print(f"Saved Cosine vs. Pearson r plots to: {out_dir}")


# ---------------------------------------------------------------------------
# Section 2: same_pred vs. diff_pred breakdowns
# ---------------------------------------------------------------------------

def _plot_same_diff_on_ax(
    ax: plt.Axes,
    xs: List[int],
    cos_same: List[float],
    cos_diff: List[float],
    pear_same: List[float],
    pear_diff: List[float],
    has_pearson: bool,
    levels: List[int],
    include_clean: bool,
    auto_ylim: bool,
    annotate: bool,
    compact: bool,
    title: str,
    title_color: str,
    subtitle: Optional[str] = None,
) -> None:
    lw = 1.6 if compact else 2.2
    ms = 4.2 if compact else 5.8

    all_ys = cos_same + cos_diff + (pear_same + pear_diff if has_pearson else [])
    ax.plot(xs, cos_same, color=SAME_COLOR, linestyle="-", marker="o", linewidth=lw, markersize=ms, zorder=4)
    ax.plot(xs, cos_diff, color=DIFF_COLOR, linestyle="-", marker="o", linewidth=lw, markersize=ms, zorder=4)

    if has_pearson:
        ax.plot(xs, pear_same, color=SAME_COLOR, linestyle="--", marker="s", linewidth=lw, markersize=ms * 0.92, alpha=0.88, zorder=3)
        ax.plot(xs, pear_diff, color=DIFF_COLOR, linestyle="--", marker="s", linewidth=lw, markersize=ms * 0.92, alpha=0.88, zorder=3)

    _style_severity_axes(
        ax, include_clean=include_clean, levels=levels,
        all_ys=all_ys, auto_ylim=auto_ylim, default_lo=-0.2, compact=compact,
    )
    if annotate and not compact:
        _annotate_pair(ax, xs, cos_same, cos_diff, SAME_COLOR, DIFF_COLOR, fontsize=7.6)

    if compact:
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=title_color, pad=6)
    else:
        ax.set_title(title, fontsize=12.4, fontweight="bold", color="#111111", pad=18 if subtitle else 10)
        if subtitle:
            ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=8.9, fontweight="semibold", color=title_color)


def save_same_vs_diff_plots(
    data: SimilarityDataset,
    out_dir: str,
    include_clean: bool,
    auto_ylim: bool,
    annotate: bool,
    grid_shape: str,
    skip_individual: bool,
    skip_grid: bool,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    corrs = _present_corruptions(data)
    levels = _present_levels(data)
    has_pear = data.has_npz

    def _agreement_handles(include_pear: bool) -> List:
        hs = [
            Line2D([0], [0], color=SAME_COLOR, linestyle="-", marker="o", linewidth=2.2, markersize=5.8,
                   label="Same prediction (cos)"),
            Line2D([0], [0], color=DIFF_COLOR, linestyle="-", marker="o", linewidth=2.2, markersize=5.8,
                   label="Different prediction (cos)"),
        ]
        if include_pear:
            hs.extend([
                Line2D([0], [0], color=SAME_COLOR, linestyle="--", marker="s", linewidth=2.0, markersize=5.2,
                       label="Same prediction (Pearson r)"),
                Line2D([0], [0], color=DIFF_COLOR, linestyle="--", marker="s", linewidth=2.0, markersize=5.2,
                       label="Different prediction (Pearson r)"),
            ])
        return hs

    # 1. Averaged same_pred vs diff_pred figure (with % same_pred strip when .npz available)
    avg_xs: List[int] = []
    cs_avg, cd_avg, ps_avg, pd_avg, same_pct_avg = [], [], [], [], []
    if include_clean and data.clean is not None:
        avg_xs.append(0)
        cs_avg.append(data.clean.cos_same.mean)
        cd_avg.append(data.clean.cos_diff.mean)
        ps_avg.append(data.clean.pear_same.mean)
        pd_avg.append(data.clean.pear_diff.mean)
        same_pct_avg.append(data.clean.same_pct if data.clean.same_pct is not None else float("nan"))

    for lvl in levels:
        recs_l = [r for c in corrs for r in data.by_corr[c] if r.level == lvl]
        avg_xs.append(lvl)
        cs_avg.append(_safe_mean([r.cos_same.mean for r in recs_l]))
        cd_avg.append(_safe_mean([r.cos_diff.mean for r in recs_l]))
        ps_avg.append(_safe_mean([r.pear_same.mean for r in recs_l]))
        pd_avg.append(_safe_mean([r.pear_diff.mean for r in recs_l]))
        same_pct_avg.append(_safe_mean([r.same_pct for r in recs_l if r.same_pct is not None]))

    if has_pear:
        fig = plt.figure(figsize=(11.4, 5.4), facecolor="white")
        gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.15], hspace=0.12, wspace=0.22)
        ax_cos = fig.add_subplot(gs[0, 0])
        ax_pea = fig.add_subplot(gs[0, 1], sharey=ax_cos)
        ax_pct0 = fig.add_subplot(gs[1, 0], sharex=ax_cos)
        ax_pct1 = fig.add_subplot(gs[1, 1], sharex=ax_pea, sharey=ax_pct0)

        shared_ys = cs_avg + cd_avg + ps_avg + pd_avg
        ax_cos.plot(avg_xs, cs_avg, color=SAME_COLOR, linestyle="-", marker="o", linewidth=2.3, markersize=6.2, label="Same prediction")
        ax_cos.plot(avg_xs, cd_avg, color=DIFF_COLOR, linestyle="-", marker="o", linewidth=2.3, markersize=6.2, label="Different prediction")
        ax_cos.fill_between(avg_xs, cd_avg, cs_avg, color="#7f8c8d", alpha=0.10, zorder=1)
        _style_severity_axes(ax_cos, include_clean=include_clean, levels=levels, all_ys=shared_ys, auto_ylim=auto_ylim, default_lo=-0.2)
        ax_cos.set_title("Cosine Similarity", fontsize=11.5, fontweight="bold", pad=8)
        ax_cos.set_ylabel("Similarity", fontsize=10.2)
        if annotate:
            _annotate_pair(ax_cos, avg_xs, cs_avg, cd_avg, SAME_COLOR, DIFF_COLOR, fontsize=7.8)
        ax_cos.tick_params(labelbottom=False)

        ax_pea.plot(avg_xs, ps_avg, color=SAME_COLOR, linestyle="--", marker="s", linewidth=2.3, markersize=5.8, label="Same prediction")
        ax_pea.plot(avg_xs, pd_avg, color=DIFF_COLOR, linestyle="--", marker="s", linewidth=2.3, markersize=5.8, label="Different prediction")
        ax_pea.fill_between(avg_xs, pd_avg, ps_avg, color="#7f8c8d", alpha=0.10, zorder=1)
        _style_severity_axes(ax_pea, include_clean=include_clean, levels=levels, all_ys=shared_ys, auto_ylim=auto_ylim, default_lo=-0.2)
        ax_pea.set_title("Pearson r (Mean-Centered)", fontsize=11.5, fontweight="bold", pad=8)
        if annotate:
            _annotate_pair(ax_pea, avg_xs, ps_avg, pd_avg, SAME_COLOR, DIFF_COLOR, fontsize=7.8)
        ax_pea.tick_params(labelbottom=False)

        for ax_p, show_ylabel in ((ax_pct0, True), (ax_pct1, False)):
            bar_vals = [v if math.isfinite(v) else 0.0 for v in same_pct_avg]
            ax_p.bar(avg_xs, bar_vals, width=0.58, color="#5d6d7e", alpha=0.72, zorder=2)
            for x, v in zip(avg_xs, same_pct_avg):
                if math.isfinite(v):
                    ax_p.text(x, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#222222")
            ax_p.set_ylim(0, 108)
            ax_p.set_yticks([0, 50, 100])
            if include_clean:
                ax_p.axvline(0.5, color="#bbbbbb", linestyle="--", linewidth=0.9, zorder=0)
                ax_p.set_xticks([0] + levels)
                ax_p.set_xticklabels(["Clean"] + [str(l) for l in levels])
            else:
                ax_p.set_xticks(levels)
                ax_p.set_xticklabels([str(l) for l in levels])
            ax_p.grid(axis="y", color="#e0e0e0", linewidth=0.6, zorder=0)
            ax_p.spines["top"].set_visible(False)
            ax_p.spines["right"].set_visible(False)
            ax_p.set_xlabel("Corruption Severity Level", fontsize=10.0)
            if show_ylabel:
                ax_p.set_ylabel("Same pred (%)", fontsize=9.2)
            else:
                ax_p.tick_params(labelleft=False)

        fig.suptitle(
            f"Grad-CAM vs. LeGrad: Same vs. Different Predictions — All {len(corrs)} Corruptions (Macro Avg)",
            fontsize=12.8, fontweight="bold", y=0.99, color="#111111",
        )
        leg_hs = [
            Line2D([0], [0], color=SAME_COLOR, linestyle="-", marker="o", linewidth=2.3, markersize=6.0,
                   label="Same prediction (r_pred == d_pred)"),
            Line2D([0], [0], color=DIFF_COLOR, linestyle="-", marker="o", linewidth=2.3, markersize=6.0,
                   label="Different prediction (r_pred != d_pred)"),
            Patch(facecolor="#5d6d7e", alpha=0.72, label="Agreement share (%)"),
        ]
        fig.legend(handles=leg_hs, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False, fontsize=9.4)
        fig.subplots_adjust(top=0.84, bottom=0.10, left=0.07, right=0.98)
    else:
        fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="white")
        _plot_same_diff_on_ax(
            ax, avg_xs, cs_avg, cd_avg, [], [],
            has_pearson=False, levels=levels, include_clean=include_clean,
            auto_ylim=auto_ylim, annotate=annotate, compact=False,
            title=f"Same vs. Different Predictions (Cosine) — All {len(corrs)} Corruptions",
            title_color="#444444",
            subtitle="Macro average across corruptions (pass --npz to also plot Pearson r and agreement %)",
        )
        ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
        ax.set_ylabel("Cosine Similarity", fontsize=10.5, labelpad=6)
        ax.legend(handles=_agreement_handles(False), loc="best", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8)
        fig.tight_layout()

    _save_fig(fig, os.path.join(out_dir, "00_average_same_vs_diff"), fmt, also_pdf, dpi)
    plt.close(fig)

    # 2. 15 individual same_pred vs diff_pred curves
    if not skip_individual:
        for idx, corr in enumerate(corrs, start=1):
            recs = data.by_corr[corr]
            cat = CORRUPTION_CATEGORIES.get(corr, recs[0].category)
            cat_color = CATEGORY_COLORS.get(cat, "#444444")
            ordered = ([data.clean] if (include_clean and data.clean is not None) else []) + recs
            xs = [r.level for r in ordered]
            cs = [r.cos_same.mean for r in ordered]
            cd = [r.cos_diff.mean for r in ordered]
            ps = [r.pear_same.mean for r in ordered]
            pd = [r.pear_diff.mean for r in ordered]
            gap_c = _safe_mean([r.cos_same.mean - r.cos_diff.mean for r in recs if math.isfinite(r.cos_same.mean) and math.isfinite(r.cos_diff.mean)])
            sub = f"{cat.upper()}  |  Mean L1–5 cosine gap (same − diff): {gap_c:+.3f}"

            if has_pear:
                gap_p = _safe_mean([r.pear_same.mean - r.pear_diff.mean for r in recs if math.isfinite(r.pear_same.mean) and math.isfinite(r.pear_diff.mean)])
                sub += f"  •  Pearson r gap: {gap_p:+.3f}"

            fig, ax = plt.subplots(figsize=(6.8, 4.4), facecolor="white")
            _plot_same_diff_on_ax(
                ax, xs, cs, cd, ps, pd,
                has_pearson=has_pear, levels=levels, include_clean=include_clean,
                auto_ylim=auto_ylim, annotate=annotate, compact=False,
                title=f"{DISPLAY_NAMES.get(corr, corr)} — Same vs. Different Pred",
                title_color=cat_color, subtitle=sub,
            )
            ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
            ax.set_ylabel("Similarity", fontsize=10.5, labelpad=6)
            ax.legend(handles=_agreement_handles(has_pear), loc="best", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.4)
            fig.tight_layout()
            _save_fig(fig, os.path.join(out_dir, f"{idx:02d}_{corr}_same_vs_diff"), fmt, also_pdf, dpi)
            plt.close(fig)

    # 3. Grid of all 15 corruptions (same_pred vs diff_pred)
    if not skip_grid and corrs:
        nrows, ncols = (3, 5) if grid_shape == "3x5" else (5, 3)
        if len(corrs) < nrows * ncols:
            ncols = min(5, len(corrs))
            nrows = math.ceil(len(corrs) / ncols)
        figsize = (3.5 * ncols, 3.15 * nrows + 1.0)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="white", squeeze=False)
        axes_flat = axes.flatten()

        for i, corr in enumerate(corrs):
            recs = data.by_corr[corr]
            cat = CORRUPTION_CATEGORIES.get(corr, recs[0].category)
            cat_color = CATEGORY_COLORS.get(cat, "#444444")
            ordered = ([data.clean] if (include_clean and data.clean is not None) else []) + recs
            ax = axes_flat[i]
            _plot_same_diff_on_ax(
                ax,
                [r.level for r in ordered],
                [r.cos_same.mean for r in ordered],
                [r.cos_diff.mean for r in ordered],
                [r.pear_same.mean for r in ordered],
                [r.pear_diff.mean for r in ordered],
                has_pearson=has_pear,
                levels=levels,
                include_clean=include_clean,
                auto_ylim=auto_ylim,
                annotate=False,
                compact=True,
                title=f"{DISPLAY_NAMES.get(corr, corr)} [{cat.upper()}]",
                title_color=cat_color,
            )
            r_i, c_i = divmod(i, ncols)
            if c_i == 0:
                ax.set_ylabel("Similarity", fontsize=9.5)
            if r_i == nrows - 1:
                ax.set_xlabel("Severity Level", fontsize=9.5)

        for j in range(len(corrs), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(
            "Grad-CAM vs. LeGrad: Same vs. Different Predictions Across Corruptions",
            fontsize=14.0, fontweight="bold", y=0.985, color="#111111",
        )
        fig.legend(
            handles=_agreement_handles(has_pear),
            loc="upper center", bbox_to_anchor=(0.5, 0.945),
            ncol=4 if has_pear else 2, frameon=False, fontsize=9.5,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
        _save_fig(fig, os.path.join(out_dir, "all_15_same_vs_diff_grid"), fmt, also_pdf, dpi)
        plt.close(fig)

    # 4. Horizontal dumbbell/bar comparison across all corruption means & categories
    _save_same_vs_diff_gap_bars(data, corrs, out_dir, has_pear, fmt, also_pdf, dpi)
    print(f"Saved same_pred vs. diff_pred plots to: {out_dir}")


def _save_same_vs_diff_gap_bars(
    data: SimilarityDataset,
    corrs: List[str],
    out_dir: str,
    has_pear: bool,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    labels: List[str] = []
    cs_vals, cd_vals, ps_vals, pd_vals, row_colors = [], [], [], [], []

    def _push(label: str, recs: List[ConditionRecord], color: str) -> None:
        labels.append(label)
        cs_vals.append(_safe_mean([r.cos_same.mean for r in recs]))
        cd_vals.append(_safe_mean([r.cos_diff.mean for r in recs]))
        ps_vals.append(_safe_mean([r.pear_same.mean for r in recs]))
        pd_vals.append(_safe_mean([r.pear_diff.mean for r in recs]))
        row_colors.append(color)

    if data.clean is not None:
        _push("Clean", [data.clean], "#222222")
    for c in corrs:
        cat = CORRUPTION_CATEGORIES.get(c, data.by_corr[c][0].category)
        _push(DISPLAY_NAMES.get(c, c), data.by_corr[c], CATEGORY_COLORS.get(cat, "#444444"))
    for cat in CATEGORY_ORDER:
        recs_cat = [r for c in corrs for r in data.by_corr[c] if CORRUPTION_CATEGORIES.get(c, r.category) == cat]
        if recs_cat:
            _push(f"Cat: {cat.title()}", recs_cat, CATEGORY_COLORS[cat])
    all_recs = [r for c in corrs for r in data.by_corr[c]]
    if all_recs:
        _push(f"All ({len(all_recs)} pairs)", all_recs, "#111111")

    y = np.arange(len(labels))[::-1]
    n_panels = 2 if has_pear else 1
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(6.8 * n_panels, max(5.2, 0.36 * len(labels) + 1.8)),
        sharey=True, facecolor="white", squeeze=False,
    )

    specs = [("Cosine Similarity", cs_vals, cd_vals)]
    if has_pear:
        specs.append(("Pearson r", ps_vals, pd_vals))

    for col_i, (panel_title, s_vals, d_vals) in enumerate(specs):
        ax = axes[0, col_i]
        for yi, sv, dv in zip(y, s_vals, d_vals):
            if math.isfinite(sv) and math.isfinite(dv):
                ax.plot([dv, sv], [yi, yi], color="#b0b0b0", linewidth=2.0, zorder=1)
        ax.scatter(d_vals, y, color=DIFF_COLOR, s=46, marker="s", zorder=3, label="diff_pred")
        ax.scatter(s_vals, y, color=SAME_COLOR, s=50, marker="o", zorder=4, label="same_pred")

        # Annotate signed gap (same - diff) on right side
        finite_all = [v for v in s_vals + d_vals if math.isfinite(v)]
        if finite_all:
            x_min, x_max = min(finite_all), max(finite_all)
            span = max(x_max - x_min, 0.25)
            ax.set_xlim(x_min - 0.08 * span, x_max + 0.26 * span)
            if x_min - 0.08 * span < 0.0 < x_max + 0.26 * span:
                ax.axvline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.5, zorder=0)
            for yi, sv, dv in zip(y, s_vals, d_vals):
                if math.isfinite(sv) and math.isfinite(dv):
                    gap = sv - dv
                    ax.text(
                        max(sv, dv) + 0.03 * span, yi, f"{gap:+.3f}",
                        va="center", ha="left", fontsize=7.5, color="#333333",
                    )

        # Separator lines around Clean and category summaries
        if data.clean is not None:
            ax.axhline(y[0] - 0.5, color="#cccccc", linestyle="--", linewidth=0.8)
        sep_idx = (1 if data.clean is not None else 0) + len(corrs)
        if sep_idx < len(y):
            ax.axhline(y[sep_idx] + 0.5, color="#999999", linestyle="-", linewidth=0.9)

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Mean Similarity (L1–5; right labels = same − diff)", fontsize=9.6)
        ax.grid(axis="x", color="#e0e0e0", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(labels, fontsize=8.8)
    for tick_lbl, col in zip(axes[0, 0].get_yticklabels(), row_colors):
        tick_lbl.set_color(col)
        if tick_lbl.get_text().startswith(("Cat:", "All (", "Clean")):
            tick_lbl.set_fontweight("bold")

    fig.suptitle(
        "Grad-CAM vs. LeGrad: Same-Prediction vs. Different-Prediction Gap",
        fontsize=13.0, fontweight="bold", y=0.99, color="#111111",
    )
    leg_hs = [
        Line2D([0], [0], color=SAME_COLOR, marker="o", linestyle="None", markersize=7, label="Same prediction (mean)"),
        Line2D([0], [0], color=DIFF_COLOR, marker="s", linestyle="None", markersize=6.5, label="Different prediction (mean)"),
    ]
    fig.legend(handles=leg_hs, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    _save_fig(fig, os.path.join(out_dir, "same_vs_diff_gap_bars"), fmt, also_pdf, dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Section 3: Summary bars, .npz distributions, 4-way correctness, diagnostics
# ---------------------------------------------------------------------------

def save_summary_plots(
    data: SimilarityDataset,
    out_dir: str,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    corrs = _present_corruptions(data)

    # 1. Category and per-corruption means (horizontal grouped bars)
    labels, cos_vals, pear_vals, row_colors = [], [], [], []
    if data.clean is not None:
        labels.append("Clean")
        cos_vals.append(data.clean.cos_all.mean)
        pear_vals.append(data.clean.pear_all.mean)
        row_colors.append("#222222")
    for c in corrs:
        cat = CORRUPTION_CATEGORIES.get(c, data.by_corr[c][0].category)
        labels.append(DISPLAY_NAMES.get(c, c))
        cos_vals.append(_safe_mean([r.cos_all.mean for r in data.by_corr[c]]))
        pear_vals.append(_safe_mean([r.pear_all.mean for r in data.by_corr[c]]))
        row_colors.append(CATEGORY_COLORS.get(cat, "#444444"))
    for cat in CATEGORY_ORDER:
        recs_cat = [r for c in corrs for r in data.by_corr[c] if CORRUPTION_CATEGORIES.get(c, r.category) == cat]
        if recs_cat:
            labels.append(f"Cat: {cat.title()}")
            cos_vals.append(_safe_mean([r.cos_all.mean for r in recs_cat]))
            pear_vals.append(_safe_mean([r.pear_all.mean for r in recs_cat]))
            row_colors.append(CATEGORY_COLORS[cat])
    all_recs = [r for c in corrs for r in data.by_corr[c]]
    if all_recs:
        labels.append(f"All ({len(all_recs)} pairs)")
        cos_vals.append(_safe_mean([r.cos_all.mean for r in all_recs]))
        pear_vals.append(_safe_mean([r.pear_all.mean for r in all_recs]))
        row_colors.append("#111111")

    y = np.arange(len(labels))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.6, max(5.8, 0.39 * len(labels) + 1.8)), facecolor="white")
    ax.barh(y + h / 2, cos_vals, height=h, color=COS_COLOR, alpha=0.88, label="Cosine Similarity", zorder=3)
    ax.barh(y - h / 2, pear_vals, height=h, color=PEAR_COLOR, alpha=0.88, label="Pearson r", zorder=3)

    finite_all = [v for v in cos_vals + pear_vals if math.isfinite(v)]
    lo, hi = _compute_ylim(finite_all, auto_ylim=False, default_lo=min(0.0, min(finite_all) - 0.08) if finite_all else 0.0)
    ax.set_xlim(lo, min(1.12, max(1.0, (max(finite_all) if finite_all else 1.0) + 0.14)))
    if lo < 0.0:
        ax.axvline(0.0, color="#444444", linewidth=0.9, zorder=2)
    for yi, cv, pv in zip(y, cos_vals, pear_vals):
        if math.isfinite(cv):
            ax.text(cv + (0.012 if cv >= 0 else -0.012), yi + h / 2, f"{cv:.3f}",
                    va="center", ha="left" if cv >= 0 else "right", fontsize=7.4, color=COS_COLOR)
        if math.isfinite(pv):
            ax.text(pv + (0.012 if pv >= 0 else -0.012), yi - h / 2, f"{pv:.3f}",
                    va="center", ha="left" if pv >= 0 else "right", fontsize=7.4, color=PEAR_COLOR)

    if data.clean is not None:
        ax.axhline(y[0] - 0.5, color="#cccccc", linestyle="--", linewidth=0.8)
    sep_idx = (1 if data.clean is not None else 0) + len(corrs)
    if sep_idx < len(y):
        ax.axhline(y[sep_idx] + 0.5, color="#999999", linestyle="-", linewidth=0.9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.9)
    for tick_lbl, col in zip(ax.get_yticklabels(), row_colors):
        tick_lbl.set_color(col)
        if tick_lbl.get_text().startswith(("Cat:", "All (", "Clean")):
            tick_lbl.set_fontweight("bold")
    ax.set_xlabel("Mean Similarity (L1–5)", fontsize=10.5)
    ax.set_title("Grad-CAM vs. LeGrad — Mean Similarity by Corruption & Category", fontsize=12.6, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=9.0)
    fig.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "category_and_corruption_means"), fmt, also_pdf, dpi)
    plt.close(fig)

    # 2. Diagnostic: % dead / zero attribution maps per condition
    _save_zero_map_diagnostics(data, corrs, out_dir, fmt, also_pdf, dpi)

    # 3. NPZ-exclusive plots: full per-image histograms & 4-way correctness breakdown
    if data.has_npz and data.npz_data is not None:
        _save_distributions_same_vs_diff(data, corrs, out_dir, fmt, also_pdf, dpi)
        _save_correctness_4way(data, corrs, out_dir, fmt, also_pdf, dpi)
    else:
        print("Note: skipping distributions_same_vs_diff and correctness_4way_breakdown (no --npz provided).")

    print(f"Saved summary plots to: {out_dir}")


def _save_zero_map_diagnostics(
    data: SimilarityDataset,
    corrs: List[str],
    out_dir: str,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    levels = _present_levels(data)
    xs = ([0] if data.clean is not None else []) + levels
    zr_pcts, zd_pcts = [], []

    def _zero_rate(recs: List[ConditionRecord], attr: str) -> float:
        tot = sum(r.n_total for r in recs)
        if tot == 0:
            return 0.0
        return 100.0 * sum(getattr(r, attr) for r in recs) / tot

    if data.clean is not None:
        zr_pcts.append(_zero_rate([data.clean], "n_zero_resnet"))
        zd_pcts.append(_zero_rate([data.clean], "n_zero_deit"))
    for lvl in levels:
        recs_l = [r for c in corrs for r in data.by_corr[c] if r.level == lvl]
        zr_pcts.append(_zero_rate(recs_l, "n_zero_resnet"))
        zd_pcts.append(_zero_rate(recs_l, "n_zero_deit"))

    fig, ax = plt.subplots(figsize=(6.8, 3.8), facecolor="white")
    w = 0.34
    x_arr = np.array(xs, dtype=float)
    ax.bar(x_arr - w / 2, zr_pcts, width=w, color="#1f77b4", alpha=0.86, label="ResNet-18 Grad-CAM (zero/flat)")
    ax.bar(x_arr + w / 2, zd_pcts, width=w, color="#d95f02", alpha=0.86, label="DeiT-Tiny LeGrad (zero/flat)")

    ymax = max(max(zr_pcts, default=0.0), max(zd_pcts, default=0.0))
    ax.set_ylim(0, max(1.0, ymax * 1.28))
    for xi, vr, vd in zip(x_arr, zr_pcts, zd_pcts):
        if vr > 0.0:
            ax.text(xi - w / 2, vr + ymax * 0.025, f"{vr:.2f}%", ha="center", va="bottom", fontsize=7.3, color="#1f77b4")
        if vd > 0.0:
            ax.text(xi + w / 2, vd + ymax * 0.025, f"{vd:.2f}%", ha="center", va="bottom", fontsize=7.3, color="#d95f02")

    if data.clean is not None:
        ax.axvline(0.5, color="#bbbbbb", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_xticks([0] + levels)
        ax.set_xticklabels(["Clean"] + [str(l) for l in levels])
    else:
        ax.set_xticks(levels)
        ax.set_xticklabels([str(l) for l in levels])

    ax.set_xlabel("Corruption Severity Level", fontsize=10.2)
    ax.set_ylabel("Dropped Zero/Flat Maps (%)", fontsize=10.2)
    ax.set_title("Excluded Zero/Flat Attribution Maps by Severity", fontsize=11.8, fontweight="bold", pad=10)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.6)
    fig.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "zero_map_diagnostics"), fmt, also_pdf, dpi)
    plt.close(fig)


def _save_distributions_same_vs_diff(
    data: SimilarityDataset,
    corrs: List[str],
    out_dir: str,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    z = data.npz_data
    assert z is not None
    gt = z["gt"].astype(np.int64)
    cos_mat = z["cos_sim"]
    pea_mat = z["pearson_r"]
    rp_mat = z["r_pred"].astype(np.int64)
    dp_mat = z["d_pred"].astype(np.int64)

    groups: List[Tuple[str, List[int], str]] = []
    if data.clean is not None and data.clean.condition in data.cond_to_npz_idx:
        groups.append(("Clean", [data.cond_to_npz_idx[data.clean.condition]], "#222222"))
    for cat in CATEGORY_ORDER:
        idxs = [
            data.cond_to_npz_idx[r.condition]
            for c in corrs for r in data.by_corr[c]
            if CORRUPTION_CATEGORIES.get(c, r.category) == cat and r.condition in data.cond_to_npz_idx
        ]
        if idxs:
            groups.append((cat.title(), idxs, CATEGORY_COLORS[cat]))

    if not groups:
        return

    bins_cos = np.linspace(0.0, 1.0, 41)
    bins_pea = np.linspace(-1.0, 1.0, 49)

    fig, axes = plt.subplots(2, len(groups), figsize=(3.15 * len(groups), 5.9), facecolor="white", squeeze=False)
    for col_i, (g_name, idxs, g_col) in enumerate(groups):
        same_mask = (rp_mat[idxs] == dp_mat[idxs]).ravel()
        diff_mask = ~same_mask
        cos_flat = cos_mat[idxs].ravel()
        pea_flat = pea_mat[idxs].ravel()

        for row_i, (vals_flat, bins, ylabel) in enumerate((
            (cos_flat, bins_cos, "Cosine Similarity"),
            (pea_flat, bins_pea, "Pearson r"),
        )):
            ax = axes[row_i, col_i]
            v_same = vals_flat[same_mask]
            v_same = v_same[np.isfinite(v_same)]
            v_diff = vals_flat[diff_mask]
            v_diff = v_diff[np.isfinite(v_diff)]

            if v_diff.size > 0:
                ax.hist(v_diff, bins=bins, density=True, histtype="stepfilled",
                        color=DIFF_COLOR, alpha=0.35, edgecolor=DIFF_COLOR, linewidth=1.1, label="diff_pred")
                ax.axvline(float(np.median(v_diff)), color=DIFF_COLOR, linestyle="--", linewidth=1.3)
            if v_same.size > 0:
                ax.hist(v_same, bins=bins, density=True, histtype="stepfilled",
                        color=SAME_COLOR, alpha=0.38, edgecolor=SAME_COLOR, linewidth=1.1, label="same_pred")
                ax.axvline(float(np.median(v_same)), color=SAME_COLOR, linestyle="-", linewidth=1.3)

            if row_i == 0:
                pct_same = 100.0 * v_same.size / max(v_same.size + v_diff.size, 1)
                ax.set_title(f"{g_name}\n(same: {pct_same:.1f}%)", fontsize=10.5, fontweight="bold", color=g_col, pad=6)
            if col_i == 0:
                ax.set_ylabel(f"{ylabel}\nDensity", fontsize=9.6)
            if row_i == 1:
                ax.set_xlabel("Similarity Value", fontsize=9.2)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=8.3)
            if row_i == 1:
                ax.axvline(0.0, color="#666666", linewidth=0.7, alpha=0.5, zorder=0)

    # Silence unused gt variable warning; kept available if extending panels
    _ = gt
    fig.suptitle(
        "Per-Image Similarity Distributions: Same vs. Different Predictions (Dashed/Solid = Median)",
        fontsize=12.6, fontweight="bold", y=0.99, color="#111111",
    )
    leg_hs = [
        Patch(facecolor=SAME_COLOR, edgecolor=SAME_COLOR, alpha=0.45, label="Same prediction (r_pred == d_pred)"),
        Patch(facecolor=DIFF_COLOR, edgecolor=DIFF_COLOR, alpha=0.40, label="Different prediction (r_pred != d_pred)"),
    ]
    fig.legend(handles=leg_hs, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False, fontsize=9.4)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    _save_fig(fig, os.path.join(out_dir, "distributions_same_vs_diff"), fmt, also_pdf, dpi)
    plt.close(fig)


def _save_correctness_4way(
    data: SimilarityDataset,
    corrs: List[str],
    out_dir: str,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    z = data.npz_data
    assert z is not None
    gt = z["gt"].astype(np.int64)
    cos_mat = z["cos_sim"]
    pea_mat = z["pearson_r"]
    rp_mat = z["r_pred"].astype(np.int64)
    dp_mat = z["d_pred"].astype(np.int64)

    groups: List[Tuple[str, List[int]]] = []
    if data.clean is not None and data.clean.condition in data.cond_to_npz_idx:
        groups.append(("Clean", [data.cond_to_npz_idx[data.clean.condition]]))
    for cat in CATEGORY_ORDER:
        idxs = [
            data.cond_to_npz_idx[r.condition]
            for c in corrs for r in data.by_corr[c]
            if CORRUPTION_CATEGORIES.get(c, r.category) == cat and r.condition in data.cond_to_npz_idx
        ]
        if idxs:
            groups.append((cat.title(), idxs))
    all_idxs = [
        data.cond_to_npz_idx[r.condition]
        for c in corrs for r in data.by_corr[c]
        if r.condition in data.cond_to_npz_idx
    ]
    if all_idxs:
        groups.append((f"All ({len(all_idxs)})", all_idxs))

    if not groups:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), facecolor="white", sharey=True)
    x = np.arange(len(groups))
    w = 0.19
    all_vals: List[float] = []

    for panel_i, (mat, p_title) in enumerate(((cos_mat, "Cosine Similarity"), (pea_mat, "Pearson r"))):
        ax = axes[panel_i]
        for k_i, (key, label, col) in enumerate(CORR4_SPECS):
            means = []
            for _, idxs in groups:
                r_ok = rp_mat[idxs] == gt[None, :]
                d_ok = dp_mat[idxs] == gt[None, :]
                if key == "both_correct":
                    mask = r_ok & d_ok
                elif key == "r18_only":
                    mask = r_ok & (~d_ok)
                elif key == "deit_only":
                    mask = (~r_ok) & d_ok
                else:
                    mask = (~r_ok) & (~d_ok)
                vals = mat[idxs][mask]
                vals = vals[np.isfinite(vals)]
                means.append(float(np.mean(vals)) if vals.size else float("nan"))
            all_vals.extend(means)
            offset = (k_i - 1.5) * w
            plot_vals = [v if math.isfinite(v) else 0.0 for v in means]
            ax.bar(x + offset, plot_vals, width=w, color=col, alpha=0.88, label=label, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=9.2)
        ax.set_title(p_title, fontsize=11.6, fontweight="bold", pad=8)
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if panel_i == 0:
            ax.set_ylabel("Mean Similarity (Pooled Over Images)", fontsize=10.0)

    y_lo, y_hi = _compute_ylim(all_vals, auto_ylim=False, default_lo=min(0.0, min((v for v in all_vals if math.isfinite(v)), default=0.0) - 0.08))
    for ax in axes:
        ax.set_ylim(y_lo, y_hi)
        if y_lo < 0.0:
            ax.axhline(0.0, color="#555555", linewidth=0.8, zorder=2)

    fig.suptitle(
        "Grad-CAM vs. LeGrad Similarity by 4-Way Model Correctness",
        fontsize=12.8, fontweight="bold", y=0.99, color="#111111",
    )
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles, labels=lbls, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    _save_fig(fig, os.path.join(out_dir, "correctness_4way_breakdown"), fmt, also_pdf, dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot Grad-CAM vs. LeGrad cosine similarity, Pearson r, and same_pred/diff_pred breakdowns."
    )
    p.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Run directory containing summary_similarity.csv and per_image_similarity.npz.",
    )
    p.add_argument("--csv", type=str, default=None, help="Path to summary_similarity.csv.")
    p.add_argument("--npz", type=str, default=None, help="Path to per_image_similarity.npz (optional).")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory (default: <run_dir>/plots).")
    p.add_argument("--no-clean", action="store_true", help="Omit Clean (level 0) anchor point.")
    p.add_argument("--auto-ylim", action="store_true", help="Auto-scale y-axis per plot.")
    p.add_argument("--annotate", action="store_true", help="Annotate numeric values on single-panel curves.")
    p.add_argument(
        "--per-corr-spread",
        choices=("none", "iqr", "std"),
        default="iqr",
        help="Per-image dispersion ribbon on the 15 individual corruption plots (default: iqr).",
    )
    p.add_argument(
        "--avg-spread",
        choices=("none", "iqr", "std"),
        default="iqr",
        help="Across-corruption dispersion ribbon on 00_average_all_corruptions (default: iqr).",
    )
    p.add_argument("--show-median", action="store_true", help="Overlay dotted median curves on Cosine vs. Pearson r plots.")
    p.add_argument("--grid-shape", choices=("3x5", "5x3"), default="3x5", help="Overview grid layout.")
    p.add_argument("--skip-individual", action="store_true", help="Skip the 15+15 individual corruption plots (averages, grids & summaries only).")
    p.add_argument("--skip-grid", action="store_true", help="Skip 3x5/5x3 overview grids.")
    p.add_argument("--format", dest="fmt", choices=("png", "pdf", "svg"), default="png")
    p.add_argument("--also-pdf", action="store_true", help="Also save sibling vector PDF files.")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    csv_path = args.csv
    npz_path = args.npz
    if args.input_dir is not None:
        if csv_path is None:
            csv_path = os.path.join(args.input_dir, "summary_similarity.csv")
        if npz_path is None:
            candidate = os.path.join(args.input_dir, "per_image_similarity.npz")
            if os.path.isfile(candidate):
                npz_path = candidate
    if csv_path is None:
        raise ValueError("Provide either --input-dir or --csv.")

    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(csv_path)), "plots")

    data = _load_data(csv_path, npz_path)
    corrs = _present_corruptions(data)
    levels = _present_levels(data)
    print(
        f"Loaded {len(corrs)} corruptions x {len(levels)} levels "
        f"(clean={'yes' if data.clean else 'no'}, npz={'yes' if data.has_npz else 'no'})"
    )

    # Pearson per-image IQR requires .npz (CSV only stores pearson_mean/std/median)
    per_corr_spread = args.per_corr_spread
    include_clean = not args.no_clean

    save_cosine_vs_pearson_plots(
        data,
        out_dir=os.path.join(out_dir, "curves"),
        include_clean=include_clean,
        auto_ylim=args.auto_ylim,
        per_corr_spread=per_corr_spread,
        avg_spread=args.avg_spread,
        show_median=args.show_median,
        annotate=args.annotate,
        grid_shape=args.grid_shape,
        skip_individual=args.skip_individual,
        skip_grid=args.skip_grid,
        fmt=args.fmt,
        also_pdf=args.also_pdf,
        dpi=args.dpi,
    )

    save_same_vs_diff_plots(
        data,
        out_dir=os.path.join(out_dir, "agreement"),
        include_clean=include_clean,
        auto_ylim=args.auto_ylim,
        annotate=args.annotate,
        grid_shape=args.grid_shape,
        skip_individual=args.skip_individual,
        skip_grid=args.skip_grid,
        fmt=args.fmt,
        also_pdf=args.also_pdf,
        dpi=args.dpi,
    )

    save_summary_plots(
        data,
        out_dir=os.path.join(out_dir, "summary"),
        fmt=args.fmt,
        also_pdf=args.also_pdf,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()