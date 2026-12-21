from __future__ import annotations

import argparse
import math
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ---------- Config ----------
RESNET_CSV = "resnet18_summary.csv"
DEIT_CSV = "deit_tiny_summary.csv"
GT_SIM_CSV = "summary_similarity.csv"

LEVELS = [1, 5]         # Choose any subset of levels to display, e.g. [1, 2, 3, 4, 5] or [3]
SHARED_AXES = True      # True = identical x/y bounds across all selected levels
USE_GT_CSV_ACC = False  # True = pull resnet_acc_pct/deit_acc_pct from GT_SIM_CSV (avoids cross-run jitter)
SHOW_PLOTS = True       # Set False when running headless / saving files only

# Colorblind-safe Okabe-Ito hex palette (compatible across Matplotlib versions)
CAT_COLORS = {
    "noise": "#D55E00",
    "blur": "#0072B2",
    "weather": "#009E73",
    "digital": "#CC79A7",
}
FALLBACK_COLOR = "#6B7280"

DISPLAY_NAMES = {
    "frosted_glass_blur": "frosted_glass\nblur",
}

TEXT_HALO = [pe.withStroke(linewidth=2.6, foreground="white", alpha=0.88)]

# Hand-tuned (dx, dy, ha, va) offsets in points for L1 + L5 on shared axes; other layouts auto-place
OFFSETS = {
    1: {
        "brightness":         (-14,  12, "right",  "bottom"),
        "jpeg":               ( -4, -30, "center", "top"),
        "pixelate":           (-12,  22, "right",  "bottom"),
        "zoom_blur":          (-16,  18, "right",  "bottom"),
        "defocus_blur":       (-14, -46, "right",  "top"),
        "snow":               (  0, -14, "center", "top"),
        "elastic":            ( 12,   0, "left",   "center"),
        "frost":              (  8, -22, "left",   "top"),
        "contrast":           (  6,  14, "center", "bottom"),
        "fog":                (  8,  16, "left",   "bottom"),
        "gaussian_noise":     ( 12,  10, "left",   "bottom"),
        "shot_noise":         ( 12, -16, "left",   "top"),
        "motion_blur":        ( 12, -12, "left",   "top"),
        "impulse_noise":      (  8, -16, "left",   "top"),
        "frosted_glass_blur": (  0, -16, "center", "top"),
    },
    5: {
        "brightness":         ( 12, -14, "left",   "top"),
        "contrast":           (-18,   0, "right",  "center"),
        "snow":               (-18,  -2, "right",  "center"),
        "fog":                (-20,  16, "right",  "bottom"),
        "zoom_blur":          ( -4,  14, "center", "bottom"),
        "pixelate":           (-12,   0, "right",  "center"),
        "frost":              (-14, -14, "right",  "top"),
        "elastic":            ( 12,  -4, "left",   "center"),
        "jpeg":               ( 12,   6, "left",   "bottom"),
        "defocus_blur":       ( 14,  16, "left",   "bottom"),
        "motion_blur":        ( 18, -14, "left",   "top"),
        "frosted_glass_blur": ( 18,   6, "left",   "bottom"),
        "impulse_noise":      (-28,  -8, "right",  "center"),
        "gaussian_noise":     ( -4, -30, "center", "top"),
        "shot_noise":         ( 34, -20, "left",   "top"),
    },
}


def parse_level(series: pd.Series) -> pd.Series:
    """Parse severity levels like 1, 1.0, '1', or 'L1'; summary/clean rows become NaN."""
    extracted = series.astype(str).str.strip().str.extract(r"^[Ll]?(\d+)(?:\.0+)?$", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _clean_row(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["corruption"].astype(str).str.strip().str.lower() == "clean"]


def load_from_csvs(
    resnet_csv: str,
    deit_csv: str,
    gt_sim_csv: str,
    levels: list[int],
    use_gt_acc: bool,
) -> tuple[pd.DataFrame, float | None, float | None]:
    gt = pd.read_csv(gt_sim_csv)
    gt["corruption"] = gt["corruption"].astype(str).str.strip()
    gt["category"] = gt["category"].astype(str).str.strip().str.lower()
    gt["level_num"] = parse_level(gt["level"])

    gt_clean = _clean_row(gt)
    clean_pearson = float(gt_clean["pearson_mean"].iloc[0]) if not gt_clean.empty else None

    gt_sel = gt[gt["level_num"].isin(levels)].copy()
    gt_sel["level"] = gt_sel["level_num"].astype(int)

    if use_gt_acc:
        clean_delta = (
            float(gt_clean["deit_acc_pct"].iloc[0] - gt_clean["resnet_acc_pct"].iloc[0])
            if not gt_clean.empty
            else None
        )
        df = gt_sel.rename(columns={"resnet_acc_pct": "r18_acc", "deit_acc_pct": "deit_acc"})
    else:
        r18 = pd.read_csv(resnet_csv)
        deit = pd.read_csv(deit_csv)
        for frame in (r18, deit):
            frame["corruption"] = frame["corruption"].astype(str).str.strip()
            frame["level_num"] = parse_level(frame["level"])

        r18_clean = _clean_row(r18)
        deit_clean = _clean_row(deit)
        clean_delta = (
            float(deit_clean["accuracy_pct"].iloc[0] - r18_clean["accuracy_pct"].iloc[0])
            if (not r18_clean.empty and not deit_clean.empty)
            else None
        )

        r18_sel = r18[r18["level_num"].isin(levels)][["corruption", "level_num", "accuracy_pct"]].rename(
            columns={"level_num": "level", "accuracy_pct": "r18_acc"}
        )
        deit_sel = deit[deit["level_num"].isin(levels)][["corruption", "level_num", "accuracy_pct"]].rename(
            columns={"level_num": "level", "accuracy_pct": "deit_acc"}
        )
        r18_sel["level"] = r18_sel["level"].astype(int)
        deit_sel["level"] = deit_sel["level"].astype(int)

        df = gt_sel[["corruption", "category", "level", "pearson_mean", "n_zero_resnet", "n_total"]]
        df = df.merge(r18_sel, on=["corruption", "level"], validate="one_to_one")
        df = df.merge(deit_sel, on=["corruption", "level"], validate="one_to_one")

    available = sorted(gt["level_num"].dropna().astype(int).unique().tolist())
    missing = [lvl for lvl in levels if lvl not in df["level"].unique()]
    if missing:
        raise ValueError(
            f"Requested level(s) {missing} not found in matched CSV rows. "
            f"Available levels in GT CSV: {available}"
        )

    df = df[
        ["corruption", "category", "level", "r18_acc", "deit_acc", "pearson_mean", "n_zero_resnet", "n_total"]
    ].copy()
    df["delta_acc"] = df["deit_acc"] - df["r18_acc"]
    df["zero_pct"] = df["n_zero_resnet"] / df["n_total"] * 100.0
    return df, clean_delta, clean_pearson


def bubble_size(zero_pct):
    return 55.0 + zero_pct * 34.0


def compute_limits(
    df: pd.DataFrame,
    clean_delta: float | None,
    clean_pearson: float | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    xs = df["delta_acc"].tolist() + ([clean_delta] if clean_delta is not None else []) + [0.0]
    ys = df["pearson_mean"].tolist() + ([clean_pearson] if clean_pearson is not None else [])
    x_span = max(max(xs) - min(xs), 1.0)
    y_span = max(max(ys) - min(ys), 0.05)
    return (
        (min(xs) - 0.11 * x_span, max(xs) + 0.11 * x_span),
        (min(ys) - 0.16 * y_span, max(ys) + 0.12 * y_span),
    )


def compute_size_ticks(max_zero_pct: float) -> list[float]:
    if max_zero_pct <= 1.0:
        return [0.1, 0.3, 0.6, 1.0]
    if max_zero_pct <= 5.0:
        return [0.1, 1, 3, 5]
    if max_zero_pct <= 12.0:
        return [0.1, 2, 6, 12]
    return [0.1, 5, 10, max(19, int(round(max_zero_pct)))]


def auto_place_labels(fig, ax, sub: pd.DataFrame) -> None:
    """Greedy non-overlapping label placement in display space for levels without manual offsets."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)

    rows = list(sub.itertuples(index=False))
    pts_disp = [ax.transData.transform((r.delta_acc, r.pearson_mean)) for r in rows]
    radii_px = [math.sqrt(bubble_size(r.zero_pct)) * fig.dpi / 72.0 / 2.0 for r in rows]

    candidates = [
        ( 12,  10, "left",   "bottom"), (-12,  10, "right",  "bottom"),
        ( 12, -10, "left",   "top"),    (-12, -10, "right",  "top"),
        (  0,  15, "center", "bottom"), (  0, -15, "center", "top"),
        ( 18,   0, "left",   "center"), (-18,   0, "right",  "center"),
        ( 24,  22, "left",   "bottom"), (-24,  22, "right",  "bottom"),
        ( 24, -22, "left",   "top"),    (-24, -22, "right",  "top"),
        (  0,  32, "center", "bottom"), (  0, -32, "center", "top"),
        ( 34,   0, "left",   "center"), (-34,   0, "right",  "center"),
        ( 34, -26, "left",   "top"),    (-34, -26, "right",  "top"),
        ( 34,  26, "left",   "bottom"), (-34,  26, "right",  "bottom"),
    ]

    placed_boxes = []
    for idx in np.argsort([-r.zero_pct for r in rows]):
        row = rows[idx]
        label = DISPLAY_NAMES.get(row.corruption, row.corruption)
        best_ann, best_bbox, best_score = None, None, float("inf")

        for dx, dy, ha, va in candidates:
            ann = ax.annotate(
                label,
                xy=(row.delta_acc, row.pearson_mean),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.1,
                color="#1F2937",
                path_effects=TEXT_HALO,
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7, shrinkA=1, shrinkB=4),
                zorder=4,
            )
            bb = ann.get_window_extent(renderer=renderer).expanded(1.06, 1.10)
            score = 0.002 * math.hypot(dx, dy)

            if bb.x0 < ax_bbox.x0: score += 100.0 + (ax_bbox.x0 - bb.x0)
            if bb.x1 > ax_bbox.x1: score += 100.0 + (bb.x1 - ax_bbox.x1)
            if bb.y0 < ax_bbox.y0: score += 100.0 + (ax_bbox.y0 - bb.y0)
            if bb.y1 > ax_bbox.y1: score += 100.0 + (bb.y1 - ax_bbox.y1)

            for prev in placed_boxes:
                if bb.overlaps(prev):
                    ix = max(0.0, min(bb.x1, prev.x1) - max(bb.x0, prev.x0))
                    iy = max(0.0, min(bb.y1, prev.y1) - max(bb.y0, prev.y0))
                    score += 200.0 + ix * iy

            for (px, py), rad in zip(pts_disp, radii_px):
                cx = max(bb.x0, min(px, bb.x1))
                cy = max(bb.y0, min(py, bb.y1))
                dist = math.hypot(px - cx, py - cy)
                if dist < rad + 2.0:
                    score += 120.0 + (rad + 2.0 - dist) * 10.0

            if score < best_score:
                if best_ann is not None:
                    best_ann.remove()
                best_ann, best_bbox, best_score = ann, bb, score
            else:
                ann.remove()

        placed_boxes.append(best_bbox)


def add_reference_guides(
    ax,
    clean_delta: float | None,
    clean_pearson: float | None,
) -> None:
    ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.2, zorder=1)
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]

    if clean_delta is not None:
        ax.axvline(clean_delta, color="#9CA3AF", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(
            clean_delta - 0.008 * x_span,
            ax.get_ylim()[0] + 0.017 * y_span,
            f"clean ΔAcc = {clean_delta:.2f} pp",
            ha="right", va="bottom", fontsize=7.5, color="#6B7280", rotation=90, path_effects=TEXT_HALO,
        )

    if clean_pearson is not None:
        ax.axhline(clean_pearson, color="#6B7280", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(
            ax.get_xlim()[1] - 0.008 * x_span,
            clean_pearson + 0.011 * y_span,
            f"clean GT r = {clean_pearson:.3f}",
            ha="right", va="bottom", fontsize=7.8, color="#4B5563", path_effects=TEXT_HALO,
        )

    ax.text(-0.25, 1.015, "← ResNet-18 higher acc.", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=8.5, color="#4B5563")
    ax.text(0.25, 1.015, "DeiT-Tiny higher acc. →", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8.5, color="#4B5563")


def add_legends(ax, present_cats: list[str], size_ticks: list[float]) -> None:
    cat_handles = [
        Line2D([0], [0], marker="o", color="none", label=cat.capitalize(),
               markerfacecolor=CAT_COLORS.get(cat, FALLBACK_COLOR),
               markeredgecolor="#111827", markeredgewidth=0.6, markersize=8.5)
        for cat in present_cats
    ]
    size_handles = [
        Line2D([0], [0], marker="o", color="none", label=f"{pct:g}%",
               markerfacecolor="none", markeredgecolor="#4B5563", markeredgewidth=1.0,
               markersize=math.sqrt(bubble_size(pct)))
        for pct in size_ticks
    ]

    leg_top = ax.legend(
        handles=cat_handles,
        title="Category",
        title_fontsize=9,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
        labelspacing=0.65,
    )
    ax.add_artist(leg_top)

    ax.legend(
        handles=size_handles,
        title="Dead R18 maps",
        title_fontsize=9,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(1.02, 0.62),
        loc="upper left",
        borderaxespad=0.0,
        labelspacing=2.15,
        handletextpad=1.1,
    )


def style_axes(ax, title: str) -> None:
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=22)
    ax.set_xlabel("ΔAcc: DeiT-Tiny − ResNet-18 (percentage points)", fontsize=10.5, labelpad=8)
    ax.set_ylabel("GT Pearson mean (ResNet-18 Grad-CAM vs. DeiT-Tiny LeGrad)", fontsize=10.5, labelpad=8)
    ax.grid(True, linestyle="-", alpha=0.22, color="#9CA3AF", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_level(
    df: pd.DataFrame,
    level: int,
    save_path: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    size_ticks: list[float],
    clean_delta: float | None,
    clean_pearson: float | None,
    use_manual_offsets: bool,
    close_fig: bool,
) -> None:
    sub = df[df["level"] == level].copy()
    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.subplots_adjust(left=0.09, right=0.81, bottom=0.11, top=0.88)

    present_cats = [c for c in CAT_COLORS if c in sub["category"].unique()]
    extra_cats = sorted(c for c in sub["category"].unique() if c not in CAT_COLORS)
    all_cats = present_cats + extra_cats

    for cat in all_cats:
        part = sub[sub["category"] == cat]
        ax.scatter(
            part["delta_acc"],
            part["pearson_mean"],
            s=bubble_size(part["zero_pct"]),
            c=CAT_COLORS.get(cat, FALLBACK_COLOR),
            alpha=0.84,
            edgecolors="#111827",
            linewidths=0.7,
            zorder=3,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    add_reference_guides(ax, clean_delta, clean_pearson)
    add_legends(ax, all_cats, size_ticks)
    style_axes(ax, f"ViT Advantage (ΔAcc) vs. GT Explanation Alignment — Severity L{level}")

    if use_manual_offsets and level in OFFSETS and set(sub["corruption"]).issubset(OFFSETS[level]):
        offsets = OFFSETS[level]
        for row in sub.itertuples(index=False):
            dx, dy, ha, va = offsets[row.corruption]
            label = DISPLAY_NAMES.get(row.corruption, row.corruption)
            ax.annotate(
                label,
                xy=(row.delta_acc, row.pearson_mean),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.3,
                color="#1F2937",
                path_effects=TEXT_HALO,
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7, shrinkA=1, shrinkB=4),
                zorder=4,
            )
    else:
        auto_place_labels(fig, ax, sub)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    print(f"Saved {save_path}")
    if close_fig:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot ViT advantage (ΔAcc) vs. GT Pearson alignment by severity level."
    )
    parser.add_argument("--levels", type=int, nargs="+", default=LEVELS, help="e.g. --levels 1 3 5")
    parser.add_argument("--resnet-csv", default=RESNET_CSV)
    parser.add_argument("--deit-csv", default=DEIT_CSV)
    parser.add_argument("--gt-csv", default=GT_SIM_CSV)
    parser.add_argument("--use-gt-acc", action="store_true", default=USE_GT_CSV_ACC)
    parser.add_argument("--no-shared-axes", action="store_true", help="Scale each figure independently")
    parser.add_argument("--no-show", action="store_true", help="Save PNGs without opening windows")
    args = parser.parse_args()

    levels = list(dict.fromkeys(args.levels))
    shared_axes = SHARED_AXES and not args.no_shared_axes
    show_plots = SHOW_PLOTS and not args.no_show

    df_all, clean_delta, clean_pearson = load_from_csvs(
        args.resnet_csv, args.deit_csv, args.gt_csv, levels, args.use_gt_acc
    )

    shared_xlim, shared_ylim = compute_limits(df_all, clean_delta, clean_pearson)
    shared_size_ticks = compute_size_ticks(df_all["zero_pct"].max())
    use_manual = shared_axes and {1, 5}.issubset(levels)

    for lvl in levels:
        sub = df_all[df_all["level"] == lvl]
        xlim, ylim = (shared_xlim, shared_ylim) if shared_axes else compute_limits(sub, clean_delta, clean_pearson)
        size_ticks = shared_size_ticks if shared_axes else compute_size_ticks(sub["zero_pct"].max())

        plot_level(
            df_all,
            level=lvl,
            save_path=f"vit_vs_gt_deltaacc_L{lvl}.png",
            xlim=xlim,
            ylim=ylim,
            size_ticks=size_ticks,
            clean_delta=clean_delta,
            clean_pearson=clean_pearson,
            use_manual_offsets=use_manual,
            close_fig=not show_plots,
        )

    if show_plots:
        plt.show()


if __name__ == "__main__":
    main()