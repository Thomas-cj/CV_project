#!/usr/bin/env python3
"""
Plot 15 graphs (one per corruption) plus an averaged graph across all
corruptions comparing Accuracy (%) and Perturbation Robustness (%) across
severity levels (Clean + 1..5) from eval.py's summary_report.csv file(s).

Usage:
  # Single model (saves 00_average_all_corruptions + 15 PNGs + 3x5 grid)
  python plot_corruption_metrics.py \
    --csv ./outputs/deit_tiny_places365_small_robustness_eval/summary_report.csv \
    --output-dir ./outputs/plots

  # Single model, averaged graph only with +/-1 SD band and vector PDF
  python plot_corruption_metrics.py \
    --csv ./summary_report.csv \
    --output-dir ./outputs/plots \
    --avg-only --avg-spread std --annotate --also-pdf

  # Multiple models: per-model plots AND multi-model overlay plots (incl. averaged)
  python plot_corruption_metrics.py \
    --csv "ResNet-18=./outputs/resnet18_places365_small_robustness_eval/summary_report.csv" \
          "DeiT-Tiny=./outputs/deit_tiny_places365_small_robustness_eval/summary_report.csv" \
    --output-dir ./outputs/plots \
    --layout both \
    --also-pdf
"""

import argparse
import csv
import math
import os
import re
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mticker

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

CATEGORY_COLORS: Dict[str, str] = {
    "noise": "#c0392b",
    "blur": "#2980b9",
    "weather": "#16a085",
    "digital": "#8e44ad",
}

KNOWN_MODEL_NAMES: Dict[str, str] = {
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
    "resnet50": "ResNet-50",
    "deit_tiny": "DeiT-Tiny",
    "deit_small": "DeiT-Small",
    "deit_base": "DeiT-Base",
    "vit_tiny": "ViT-Tiny",
    "vit_small": "ViT-Small",
    "vit_base": "ViT-Base",
}

# Single-model metric palette
ACC_COLOR = "#1f5a99"
ROB_COLOR = "#d95f02"

# Multi-model colorblind-safe palette
MODEL_COLORS: Tuple[str, ...] = (
    "#1f77b4",
    "#d95f02",
    "#2ca02c",
    "#9467bd",
    "#d62728",
    "#8c564b",
    "#17becf",
    "#555555",
)


@dataclass
class SeverityPoint:
    level: int
    accuracy_pct: float
    robust_pct: float
    acc_std_pp: Optional[float] = None
    robust_std_pct: Optional[float] = None


@dataclass
class AveragePoint:
    level: int
    n_corruptions: int
    acc_mean: float
    acc_std: float
    acc_q25: float
    acc_q75: float
    rob_mean: float
    rob_std: float
    rob_q25: float
    rob_q75: float


@dataclass
class ModelSummary:
    slug: str
    display_name: str
    csv_path: str
    clean_acc_pct: Optional[float] = None
    clean_rob_pct: float = 100.0
    series: Dict[str, List[SeverityPoint]] = field(default_factory=dict)
    means: Dict[str, Tuple[float, float]] = field(default_factory=dict)


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "model"


def _prettify_model_id(raw: str) -> str:
    key = raw.strip().lower()
    if key in KNOWN_MODEL_NAMES:
        return KNOWN_MODEL_NAMES[key]
    return raw.replace("_", " ").replace("-", " ").title()


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    s = value.strip()
    if not s or s == "-":
        return None
    return float(s)


def _percentile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated percentile matching numpy.percentile default."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _infer_model_name(csv_path: str, clean_report_file: str) -> str:
    if clean_report_file:
        stem = os.path.basename(clean_report_file)
        stem = re.sub(r"_report\.txt$", "", stem)
        stem = re.sub(r"_places365.*$", "", stem)
        if stem:
            return _prettify_model_id(stem)

    parent = os.path.basename(os.path.dirname(os.path.abspath(csv_path)))
    parent = re.sub(r"_robustness_eval$", "", parent)
    parent = re.sub(r"_places365.*$", "", parent)
    if parent and parent not in (".", "outputs", "data", "plots"):
        return _prettify_model_id(parent)

    base = os.path.splitext(os.path.basename(csv_path))[0]
    return _prettify_model_id(base)


def parse_csv_arg(arg: str) -> Tuple[Optional[str], str]:
    """Accept either 'path/to/summary_report.csv' or 'Label=path/to/summary_report.csv'."""
    if os.path.exists(arg) or "=" not in arg:
        return None, arg
    left, right = arg.split("=", 1)
    if "/" in left or "\\" in left:
        return None, arg
    return left.strip(), right.strip()


def load_summary_csv(label_override: Optional[str], csv_path: str) -> ModelSummary:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    clean_acc: Optional[float] = None
    clean_rob = 100.0
    clean_report_file = ""
    series: Dict[str, List[SeverityPoint]] = {}
    means: Dict[str, Tuple[float, float]] = {}

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"corruption", "level", "accuracy_pct", "perturbation_robustness_pct"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

        for row in reader:
            corr = row["corruption"].strip()
            level_str = row["level"].strip()

            if corr == "clean":
                clean_acc = float(row["accuracy_pct"])
                clean_rob = float(row["perturbation_robustness_pct"])
                clean_report_file = row.get("report_file", "").strip()
                continue

            if corr.startswith("mean_"):
                target = corr[len("mean_"):]
                if target in CORRUPTION_ORDER:
                    means[target] = (
                        float(row["accuracy_pct"]),
                        float(row["perturbation_robustness_pct"]),
                    )
                continue

            try:
                level = int(level_str)
            except ValueError:
                continue

            acc_pct = float(row["accuracy_pct"])
            rob_pct = float(row["perturbation_robustness_pct"])
            acc_std = _parse_float(row.get("acc_std_pp"))
            rob_std_raw = _parse_float(row.get("robustness_std"))
            rob_std_pct = rob_std_raw * 100.0 if rob_std_raw is not None else None

            series.setdefault(corr, []).append(
                SeverityPoint(
                    level=level,
                    accuracy_pct=acc_pct,
                    robust_pct=rob_pct,
                    acc_std_pp=acc_std,
                    robust_std_pct=rob_std_pct,
                )
            )

    for corr, pts in series.items():
        pts.sort(key=lambda p: p.level)
        if corr not in means and pts:
            means[corr] = (
                sum(p.accuracy_pct for p in pts) / len(pts),
                sum(p.robust_pct for p in pts) / len(pts),
            )

    display_name = label_override or _infer_model_name(csv_path, clean_report_file)
    return ModelSummary(
        slug=_slugify(display_name),
        display_name=display_name,
        csv_path=csv_path,
        clean_acc_pct=clean_acc,
        clean_rob_pct=clean_rob,
        series=series,
        means=means,
    )


def compute_averaged_series(
    model: ModelSummary,
) -> Tuple[List[AveragePoint], Tuple[float, float], int]:
    """
    Aggregate Accuracy (%) and Robustness (%) across all corruptions per level.
    Returns (per_level_stats, (overall_acc_mean, overall_rob_mean), num_corruptions).
    """
    corrs = [c for c in CORRUPTION_ORDER if c in model.series]
    if not corrs:
        corrs = sorted(model.series.keys())

    by_level_acc: Dict[int, List[float]] = {}
    by_level_rob: Dict[int, List[float]] = {}
    all_acc: List[float] = []
    all_rob: List[float] = []

    for c in corrs:
        for p in model.series[c]:
            by_level_acc.setdefault(p.level, []).append(p.accuracy_pct)
            by_level_rob.setdefault(p.level, []).append(p.robust_pct)
            all_acc.append(p.accuracy_pct)
            all_rob.append(p.robust_pct)

    avg_points: List[AveragePoint] = []
    counts_seen = set()
    for lvl in sorted(by_level_acc.keys()):
        accs = sorted(by_level_acc[lvl])
        robs = sorted(by_level_rob[lvl])
        counts_seen.add(len(accs))
        avg_points.append(
            AveragePoint(
                level=lvl,
                n_corruptions=len(accs),
                acc_mean=sum(accs) / len(accs),
                acc_std=statistics.stdev(accs) if len(accs) > 1 else 0.0,
                acc_q25=_percentile(accs, 25.0),
                acc_q75=_percentile(accs, 75.0),
                rob_mean=sum(robs) / len(robs),
                rob_std=statistics.stdev(robs) if len(robs) > 1 else 0.0,
                rob_q25=_percentile(robs, 25.0),
                rob_q75=_percentile(robs, 75.0),
            )
        )

    if len(counts_seen) > 1:
        print(
            f"Note: {model.display_name} has unequal corruption counts across levels: "
            f"{ {pt.level: pt.n_corruptions for pt in avg_points} }"
        )

    overall_acc = sum(all_acc) / len(all_acc) if all_acc else 0.0
    overall_rob = sum(all_rob) / len(all_rob) if all_rob else 0.0
    return avg_points, (overall_acc, overall_rob), len(corrs)


def _xy_for_model(
    model: ModelSummary, corr: str, include_clean: bool
) -> Tuple[List[int], List[float], List[float], List[float], List[float]]:
    pts = model.series.get(corr, [])
    xs: List[int] = []
    ys_acc: List[float] = []
    ys_rob: List[float] = []
    e_acc: List[float] = []
    e_rob: List[float] = []

    if include_clean and model.clean_acc_pct is not None:
        xs.append(0)
        ys_acc.append(model.clean_acc_pct)
        ys_rob.append(model.clean_rob_pct)
        e_acc.append(0.0)
        e_rob.append(0.0)

    for p in pts:
        xs.append(p.level)
        ys_acc.append(p.accuracy_pct)
        ys_rob.append(p.robust_pct)
        e_acc.append(p.acc_std_pp if p.acc_std_pp and p.acc_std_pp > 0 else 0.0)
        e_rob.append(p.robust_std_pct if p.robust_std_pct and p.robust_std_pct > 0 else 0.0)

    return xs, ys_acc, ys_rob, e_acc, e_rob


def plot_corruption_on_ax(
    ax: plt.Axes,
    corr: str,
    models: List[ModelSummary],
    include_clean: bool = True,
    auto_ylim: bool = False,
    annotate: bool = False,
    compact: bool = False,
) -> None:
    """Draw one corruption graph (% Accuracy vs. % Robust) on the supplied Axes."""
    single_model = len(models) == 1
    cat = CORRUPTION_CATEGORIES.get(corr, "other")
    cat_color = CATEGORY_COLORS.get(cat, "#444444")
    all_ys: List[float] = []

    if single_model:
        m = models[0]
        xs, ys_acc, ys_rob, e_acc, e_rob = _xy_for_model(m, corr, include_clean)
        all_ys.extend(ys_acc + ys_rob)

        if include_clean and m.clean_acc_pct is not None:
            ax.axhline(
                m.clean_acc_pct,
                color=ACC_COLOR,
                linestyle=":",
                linewidth=1.0,
                alpha=0.45,
                zorder=1,
            )

        ax.fill_between(xs, ys_acc, ys_rob, color="#7f8c8d", alpha=0.10, zorder=1)

        lw = 1.7 if compact else 2.3
        ms = 4.5 if compact else 6.2

        if any(e > 0 for e in e_rob):
            ax.errorbar(
                xs, ys_rob, yerr=e_rob, color=ROB_COLOR, linestyle="--", marker="s",
                linewidth=lw, markersize=ms, capsize=3, elinewidth=1.1,
                label="Robustness (%)", zorder=3,
            )
        else:
            ax.plot(
                xs, ys_rob, color=ROB_COLOR, linestyle="--", marker="s",
                linewidth=lw, markersize=ms, label="Robustness (%)", zorder=3,
            )

        if any(e > 0 for e in e_acc):
            ax.errorbar(
                xs, ys_acc, yerr=e_acc, color=ACC_COLOR, linestyle="-", marker="o",
                linewidth=lw, markersize=ms, capsize=3, elinewidth=1.1,
                label="Accuracy (%)", zorder=4,
            )
        else:
            ax.plot(
                xs, ys_acc, color=ACC_COLOR, linestyle="-", marker="o",
                linewidth=lw, markersize=ms, label="Accuracy (%)", zorder=4,
            )

        if annotate and not compact:
            _annotate_pair_points(ax, xs, ys_acc, ys_rob, fontsize=7.8)
    else:
        lw = 1.6 if compact else 2.1
        ms = 4.0 if compact else 5.5
        for idx, m in enumerate(models):
            color = MODEL_COLORS[idx % len(MODEL_COLORS)]
            xs, ys_acc, ys_rob, e_acc, e_rob = _xy_for_model(m, corr, include_clean)
            if not xs:
                continue
            all_ys.extend(ys_acc + ys_rob)
            if any(e > 0 for e in e_rob):
                ax.errorbar(
                    xs, ys_rob, yerr=e_rob, color=color, linestyle="--", marker="s",
                    linewidth=lw, markersize=ms, capsize=2.5, alpha=0.88, zorder=3,
                )
            else:
                ax.plot(
                    xs, ys_rob, color=color, linestyle="--", marker="s",
                    linewidth=lw, markersize=ms, alpha=0.88, zorder=3,
                )
            if any(e > 0 for e in e_acc):
                ax.errorbar(
                    xs, ys_acc, yerr=e_acc, color=color, linestyle="-", marker="o",
                    linewidth=lw, markersize=ms, capsize=2.5, zorder=4,
                )
            else:
                ax.plot(
                    xs, ys_acc, color=color, linestyle="-", marker="o",
                    linewidth=lw, markersize=ms, zorder=4,
                )

    _style_severity_axes(ax, include_clean=include_clean, auto_ylim=auto_ylim, all_ys=all_ys, compact=compact)

    title_str = DISPLAY_NAMES.get(corr, corr.replace("_", " ").title())
    if compact:
        ax.set_title(
            f"{title_str} [{cat.upper()}]",
            fontsize=10.5,
            fontweight="bold",
            color=cat_color,
            pad=6,
        )
    else:
        if single_model and corr in models[0].means:
            m_acc, m_rob = models[0].means[corr]
            ax.set_title(
                f"{title_str} — {models[0].display_name}",
                fontsize=12.5,
                fontweight="bold",
                color="#111111",
                pad=18,
            )
            ax.text(
                0.5, 1.02,
                f"{cat.upper()}  |  Mean (L1–5): Acc {m_acc:.2f}%  •  Robust {m_rob:.2f}%",
                transform=ax.transAxes,
                ha="center", va="bottom",
                fontsize=9.2, fontweight="semibold", color=cat_color,
            )
        else:
            ax.set_title(
                f"{title_str} [{cat.upper()}]",
                fontsize=12.5,
                fontweight="bold",
                color=cat_color,
                pad=10,
            )


def _annotate_pair_points(
    ax: plt.Axes,
    xs: List[int],
    ys_acc: List[float],
    ys_rob: List[float],
    fontsize: float = 8.0,
) -> None:
    for x, ya, yr in zip(xs, ys_acc, ys_rob):
        if yr >= ya:
            yr_off, yr_va = 8, "bottom"
            ya_off, ya_va = -11, "top"
        else:
            ya_off, ya_va = 8, "bottom"
            yr_off, yr_va = -11, "top"

        # Keep labels inside the [0, 105] axis frame near 0% and 100%
        if yr > 96.0 and abs(yr - ya) > 8.0:
            yr_off, yr_va = -11, "top"
        if ya > 96.0 and abs(ya - yr) > 8.0:
            ya_off, ya_va = -11, "top"
        if min(ya, yr) < 4.5:
            if yr >= ya:
                ya_off, ya_va = (-3, "top") if yr - ya > 8.0 else (18, "bottom")
            else:
                yr_off, yr_va = (-3, "top") if ya - yr > 8.0 else (18, "bottom")

        ax.annotate(
            f"{yr:.1f}%", (x, yr), xytext=(0, yr_off),
            textcoords="offset points", ha="center", va=yr_va,
            fontsize=fontsize, color=ROB_COLOR, fontweight="semibold",
        )
        ax.annotate(
            f"{ya:.1f}%", (x, ya), xytext=(0, ya_off),
            textcoords="offset points", ha="center", va=ya_va,
            fontsize=fontsize, color=ACC_COLOR, fontweight="semibold",
        )


def _style_severity_axes(
    ax: plt.Axes,
    include_clean: bool,
    auto_ylim: bool,
    all_ys: List[float],
    compact: bool = False,
) -> None:
    if include_clean:
        ax.axvline(0.5, color="#bbbbbb", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xticklabels(["Clean", "1", "2", "3", "4", "5"])
        ax.set_xlim(-0.3, 5.3)
    else:
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xticklabels(["1", "2", "3", "4", "5"])
        ax.set_xlim(0.75, 5.25)

    if auto_ylim and all_ys:
        y_min = max(0.0, min(all_ys) - 5.0)
        y_max = min(105.0, max(all_ys) + 8.0)
        ax.set_ylim(y_min, y_max)
    else:
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))

    ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(labelsize=8.5 if compact else 9.5, colors="#222222")


def _extract_avg_arrays(
    model: ModelSummary,
    avg_points: List[AveragePoint],
    include_clean: bool,
    spread_mode: str,
) -> Tuple[List[int], List[float], List[float], List[float], List[float], List[float], List[float]]:
    xs: List[int] = []
    acc_m: List[float] = []
    acc_lo: List[float] = []
    acc_hi: List[float] = []
    rob_m: List[float] = []
    rob_lo: List[float] = []
    rob_hi: List[float] = []

    if include_clean and model.clean_acc_pct is not None:
        xs.append(0)
        acc_m.append(model.clean_acc_pct)
        acc_lo.append(model.clean_acc_pct)
        acc_hi.append(model.clean_acc_pct)
        rob_m.append(model.clean_rob_pct)
        rob_lo.append(model.clean_rob_pct)
        rob_hi.append(model.clean_rob_pct)

    for pt in avg_points:
        xs.append(pt.level)
        acc_m.append(pt.acc_mean)
        rob_m.append(pt.rob_mean)
        if spread_mode == "std":
            acc_lo.append(max(0.0, pt.acc_mean - pt.acc_std))
            acc_hi.append(min(100.0, pt.acc_mean + pt.acc_std))
            rob_lo.append(max(0.0, pt.rob_mean - pt.rob_std))
            rob_hi.append(min(100.0, pt.rob_mean + pt.rob_std))
        elif spread_mode == "iqr":
            acc_lo.append(pt.acc_q25)
            acc_hi.append(pt.acc_q75)
            rob_lo.append(pt.rob_q25)
            rob_hi.append(pt.rob_q75)
        else:
            acc_lo.append(pt.acc_mean)
            acc_hi.append(pt.acc_mean)
            rob_lo.append(pt.rob_mean)
            rob_hi.append(pt.rob_mean)

    return xs, acc_m, acc_lo, acc_hi, rob_m, rob_lo, rob_hi


def _add_legend(
    ax_or_fig,
    models: List[ModelSummary],
    is_figure: bool = False,
    show_clean_in_label: bool = False,
    spread_label: Optional[str] = None,
    loc: str = "best",
) -> None:
    if len(models) == 1:
        handles = [
            Line2D([0], [0], color=ROB_COLOR, linestyle="--", marker="s", linewidth=2.1, markersize=5.8,
                   label="Perturbation Robustness P(f(ε(x))=f(x)) (%)"),
            Line2D([0], [0], color=ACC_COLOR, linestyle="-", marker="o", linewidth=2.1, markersize=6.0,
                   label="Top-1 Accuracy (%)"),
        ]
        if models[0].clean_acc_pct is not None:
            handles.append(
                Line2D([0], [0], color=ACC_COLOR, linestyle=":", linewidth=1.2, alpha=0.6,
                       label=f"Clean Accuracy ({models[0].clean_acc_pct:.2f}%)")
            )
        if spread_label:
            handles.append(
                Patch(facecolor="#666666", edgecolor="none", alpha=0.18, label=spread_label)
            )
    else:
        handles = []
        for i, m in enumerate(models):
            lbl = m.display_name
            if show_clean_in_label and m.clean_acc_pct is not None:
                lbl = f"{m.display_name} (Clean: {m.clean_acc_pct:.2f}%)"
            handles.append(
                Line2D([0], [0], color=MODEL_COLORS[i % len(MODEL_COLORS)], linestyle="-",
                       linewidth=2.4, label=lbl)
            )
        handles.extend([
            Line2D([0], [0], color="#333333", linestyle="-", marker="o",
                   linewidth=1.8, markersize=5.5, label="Accuracy (%)"),
            Line2D([0], [0], color="#333333", linestyle="--", marker="s",
                   linewidth=1.8, markersize=5.2, label="Robustness (%)"),
        ])
        if spread_label:
            handles.append(
                Patch(facecolor="#666666", edgecolor="none", alpha=0.15, label=spread_label)
            )

    if is_figure:
        ax_or_fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
            ncol=min(len(handles), 5), frameon=False, fontsize=9.8,
        )
    else:
        ax_or_fig.legend(
            handles=handles, loc=loc, frameon=True,
            facecolor="white", edgecolor="#dddddd", framealpha=0.92, fontsize=8.8,
        )


def _save_fig(fig: plt.Figure, out_path_no_ext: str, fmt: str, also_pdf: bool, dpi: int) -> None:
    primary = f"{out_path_no_ext}.{fmt}"
    fig.savefig(primary, dpi=dpi, bbox_inches="tight", facecolor="white")
    if also_pdf and fmt.lower() != "pdf":
        fig.savefig(f"{out_path_no_ext}.pdf", dpi=dpi, bbox_inches="tight", facecolor="white")


def save_averaged_graph(
    models: List[ModelSummary],
    out_dir: str,
    include_clean: bool,
    auto_ylim: bool,
    annotate: bool,
    avg_spread: str,
    fmt: str,
    also_pdf: bool,
    dpi: int,
) -> None:
    """Save 00_average_all_corruptions averaging all corruptions per severity level."""
    os.makedirs(out_dir, exist_ok=True)
    single_model = len(models) == 1
    spread_mode = ("iqr" if single_model else "none") if avg_spread == "auto" else avg_spread

    spread_label: Optional[str] = None
    if spread_mode == "iqr":
        spread_label = "25th–75th pct. across corruptions (IQR)"
    elif spread_mode == "std":
        spread_label = "±1 SD across corruptions (clamped 0–100%)"

    fig, ax = plt.subplots(figsize=(7.2, 4.7), facecolor="white")
    all_ys: List[float] = []
    n_corrs_list: List[int] = []
    summary_parts: List[str] = []

    if single_model:
        m = models[0]
        avg_points, (overall_acc, overall_rob), n_corrs = compute_averaged_series(m)
        n_corrs_list.append(n_corrs)
        xs, acc_m, acc_lo, acc_hi, rob_m, rob_lo, rob_hi = _extract_avg_arrays(
            m, avg_points, include_clean, spread_mode
        )
        all_ys.extend(acc_lo + acc_hi + rob_lo + rob_hi)

        if include_clean and m.clean_acc_pct is not None:
            ax.axhline(
                m.clean_acc_pct, color=ACC_COLOR, linestyle=":",
                linewidth=1.0, alpha=0.45, zorder=1,
            )

        if spread_mode != "none":
            ax.fill_between(xs, rob_lo, rob_hi, color=ROB_COLOR, alpha=0.14, linewidth=0, zorder=1)
            ax.fill_between(xs, acc_lo, acc_hi, color=ACC_COLOR, alpha=0.14, linewidth=0, zorder=1)
        else:
            ax.fill_between(xs, acc_m, rob_m, color="#7f8c8d", alpha=0.10, zorder=1)

        ax.plot(
            xs, rob_m, color=ROB_COLOR, linestyle="--", marker="s",
            linewidth=2.4, markersize=6.4, zorder=3,
        )
        ax.plot(
            xs, acc_m, color=ACC_COLOR, linestyle="-", marker="o",
            linewidth=2.4, markersize=6.4, zorder=4,
        )

        if annotate:
            _annotate_pair_points(ax, xs, acc_m, rob_m, fontsize=8.0)

        ax.set_title(
            f"All {n_corrs} Corruptions (Averaged) — {m.display_name}",
            fontsize=12.8, fontweight="bold", color="#111111", pad=18,
        )
        clean_note = f"  •  Clean Acc {m.clean_acc_pct:.2f}%" if m.clean_acc_pct is not None else ""
        ax.text(
            0.5, 1.02,
            f"Mean (L1–5): Acc {overall_acc:.2f}%  •  Robust {overall_rob:.2f}%{clean_note}",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.1, fontweight="semibold", color="#444444",
        )
    else:
        for idx, m in enumerate(models):
            color = MODEL_COLORS[idx % len(MODEL_COLORS)]
            avg_points, (overall_acc, overall_rob), n_corrs = compute_averaged_series(m)
            if not avg_points:
                continue
            n_corrs_list.append(n_corrs)
            summary_parts.append(f"{m.display_name}: Acc {overall_acc:.2f}% / Rob {overall_rob:.2f}%")
            xs, acc_m, acc_lo, acc_hi, rob_m, rob_lo, rob_hi = _extract_avg_arrays(
                m, avg_points, include_clean, spread_mode
            )
            all_ys.extend(acc_lo + acc_hi + rob_lo + rob_hi)

            if spread_mode != "none":
                ax.fill_between(xs, rob_lo, rob_hi, color=color, alpha=0.08, linewidth=0, zorder=1)
                ax.fill_between(xs, acc_lo, acc_hi, color=color, alpha=0.08, linewidth=0, zorder=1)

            ax.plot(
                xs, rob_m, color=color, linestyle="--", marker="s",
                linewidth=2.2, markersize=5.8, alpha=0.9, zorder=3,
            )
            ax.plot(
                xs, acc_m, color=color, linestyle="-", marker="o",
                linewidth=2.2, markersize=5.8, zorder=4,
            )

        n_label = f"{n_corrs_list[0]}" if n_corrs_list and len(set(n_corrs_list)) == 1 else "All"
        names = " vs. ".join(m.display_name for m in models)
        ax.set_title(
            f"All {n_label} Corruptions (Averaged) — {names}",
            fontsize=12.6, fontweight="bold", color="#111111", pad=18,
        )
        subtitle = (
            "  |  ".join(summary_parts)
            if len(summary_parts) <= 2
            else f"Unweighted mean across {n_label} corruptions per severity level"
        )
        ax.text(
            0.5, 1.02, subtitle,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.9, fontweight="semibold", color="#444444",
        )

    _style_severity_axes(ax, include_clean=include_clean, auto_ylim=auto_ylim, all_ys=all_ys, compact=False)
    ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
    ax.set_ylabel("Percentage (%)", fontsize=10.5, labelpad=6)
    _add_legend(
        ax,
        models,
        is_figure=False,
        show_clean_in_label=not single_model,
        spread_label=spread_label,
        loc="best" if auto_ylim else "upper right",
    )

    fig.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "00_average_all_corruptions"), fmt, also_pdf, dpi)
    plt.close(fig)
    print(f"Saved averaged corruption plot to: {os.path.join(out_dir, f'00_average_all_corruptions.{fmt}')}")


def save_15_individual_and_grid(
    models: List[ModelSummary],
    out_dir: str,
    title_suffix: str,
    include_clean: bool,
    auto_ylim: bool,
    annotate: bool,
    fmt: str,
    also_pdf: bool,
    dpi: int,
    grid_shape: str,
    skip_grid: bool,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    present_corrs = [
        c for c in CORRUPTION_ORDER if any(c in m.series for m in models)
    ]

    for idx, corr in enumerate(present_corrs, start=1):
        fig, ax = plt.subplots(figsize=(6.8, 4.4), facecolor="white")
        plot_corruption_on_ax(
            ax, corr, models,
            include_clean=include_clean,
            auto_ylim=auto_ylim,
            annotate=annotate,
            compact=False,
        )
        ax.set_xlabel("Corruption Severity Level", fontsize=10.5, labelpad=6)
        ax.set_ylabel("Percentage (%)", fontsize=10.5, labelpad=6)
        _add_legend(ax, models, is_figure=False, show_clean_in_label=len(models) > 1)
        fig.tight_layout()
        _save_fig(fig, os.path.join(out_dir, f"{idx:02d}_{corr}"), fmt, also_pdf, dpi)
        plt.close(fig)

    if not skip_grid and present_corrs:
        nrows, ncols = (3, 5) if grid_shape == "3x5" else (5, 3)
        figsize = (17.5, 9.6) if grid_shape == "3x5" else (12.0, 15.2)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="white", sharey=not auto_ylim)
        axes_flat = axes.flatten()

        for i, corr in enumerate(present_corrs):
            ax = axes_flat[i]
            plot_corruption_on_ax(
                ax, corr, models,
                include_clean=include_clean,
                auto_ylim=auto_ylim,
                annotate=False,
                compact=True,
            )
            r, c = divmod(i, ncols)
            if c == 0:
                ax.set_ylabel("Percentage (%)", fontsize=9.5)
            if r == nrows - 1:
                ax.set_xlabel("Severity Level", fontsize=9.5)

        for j in range(len(present_corrs), len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(
            f"Accuracy (%) vs. Perturbation Robustness (%) — {title_suffix}",
            fontsize=14.5,
            fontweight="bold",
            y=0.985,
            color="#111111",
        )
        _add_legend(fig, models, is_figure=True, show_clean_in_label=len(models) > 1)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        _save_fig(fig, os.path.join(out_dir, "all_15_corruptions_grid"), fmt, also_pdf, dpi)
        plt.close(fig)

    print(f"Saved {len(present_corrs)} corruption plots" + ("" if skip_grid else " + overview grid") + f" to: {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot 15 graphs + an averaged graph comparing % Accuracy and % Robustness."
    )
    p.add_argument(
        "--csv",
        nargs="+",
        required=True,
        help="One or more summary_report.csv paths (optionally prefixed with 'Label=').",
    )
    p.add_argument(
        "--output-dir",
        default="./outputs/corruption_plots",
        help="Base output directory for generated figures.",
    )
    p.add_argument(
        "--layout",
        choices=("per-model", "overlay", "both"),
        default="both",
        help="per-model: plots inside each model's folder; overlay: multi-model plots; both: all (default).",
    )
    p.add_argument("--no-clean", action="store_true", help="Omit Clean (level 0) anchor point.")
    p.add_argument("--auto-ylim", action="store_true", help="Auto-scale y-axis per plot instead of fixed 0-105%%.")
    p.add_argument("--annotate", action="store_true", help="Annotate numeric values on single-model plots.")
    p.add_argument(
        "--avg-spread",
        choices=("auto", "none", "iqr", "std"),
        default="auto",
        help="Spread shading across corruptions on averaged plot (auto = IQR on single-model, none on overlay).",
    )
    p.add_argument(
        "--avg-only",
        action="store_true",
        help="Generate only the averaged corruption graph(s), skipping the 15 individual plots and grid.",
    )
    p.add_argument("--grid-shape", choices=("3x5", "5x3"), default="3x5", help="Shape of combined overview figure.")
    p.add_argument("--skip-grid", action="store_true", help="Only save individual graphs (no overview grid).")
    p.add_argument("--format", dest="fmt", choices=("png", "pdf", "svg"), default="png", help="Primary output format.")
    p.add_argument("--also-pdf", action="store_true", help="Also save vector PDF alongside non-PDF output.")
    p.add_argument("--dpi", type=int, default=200, help="DPI for raster output (default: 200).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models: List[ModelSummary] = []
    for raw in args.csv:
        label, path = parse_csv_arg(raw)
        models.append(load_summary_csv(label, path))

    print("Loaded models:")
    for m in models:
        clean_str = f"{m.clean_acc_pct:.2f}%" if m.clean_acc_pct is not None else "n/a"
        print(f"  - {m.display_name} ({m.slug}): {len(m.series)} corruptions, clean acc={clean_str}  [{m.csv_path}]")

    # Per-model folders
    if args.layout in ("per-model", "both"):
        for m in models:
            model_dir = os.path.join(args.output_dir, m.slug)
            if not args.avg_only:
                save_15_individual_and_grid(
                    models=[m],
                    out_dir=model_dir,
                    title_suffix=m.display_name,
                    include_clean=not args.no_clean,
                    auto_ylim=args.auto_ylim,
                    annotate=args.annotate,
                    fmt=args.fmt,
                    also_pdf=args.also_pdf,
                    dpi=args.dpi,
                    grid_shape=args.grid_shape,
                    skip_grid=args.skip_grid,
                )
            save_averaged_graph(
                models=[m],
                out_dir=model_dir,
                include_clean=not args.no_clean,
                auto_ylim=args.auto_ylim,
                annotate=args.annotate,
                avg_spread=args.avg_spread,
                fmt=args.fmt,
                also_pdf=args.also_pdf,
                dpi=args.dpi,
            )

    # Multi-model overlay folder (when 2+ CSVs are passed)
    if len(models) > 1 and args.layout in ("overlay", "both"):
        comp_dir = os.path.join(args.output_dir, "comparison")
        names = " vs. ".join(m.display_name for m in models)
        if not args.avg_only:
            save_15_individual_and_grid(
                models=models,
                out_dir=comp_dir,
                title_suffix=names,
                include_clean=not args.no_clean,
                auto_ylim=args.auto_ylim,
                annotate=False,
                fmt=args.fmt,
                also_pdf=args.also_pdf,
                dpi=args.dpi,
                grid_shape=args.grid_shape,
                skip_grid=args.skip_grid,
            )
        save_averaged_graph(
            models=models,
            out_dir=comp_dir,
            include_clean=not args.no_clean,
            auto_ylim=args.auto_ylim,
            annotate=False,
            avg_spread=args.avg_spread,
            fmt=args.fmt,
            also_pdf=args.also_pdf,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()