import math
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

# ---------- Config ----------
SHARED_AXES = True      # True = identical x/y bounds across L1, L5, and trajectory plots
USE_LOCAL_CSVS = False  # Set True and fill paths below to load directly from your CSVs
USE_GT_CSV_ACC = False  # If USE_LOCAL_CSVS=True, pull resnet_acc_pct/deit_acc_pct from GT CSV

RESNET_CSV = "resnet18_summary.csv"
DEIT_CSV = "deit_tiny_summary.csv"
GT_SIM_CSV = "gt_similarity.csv"

CLEAN_DELTA_ACC = 43.216438 - 48.498630  # -5.28 pp (DeiT - ResNet-18 on clean)
CLEAN_PEARSON_GT = 0.308186

# Colorblind-safe Okabe-Ito hex palette (compatible across Matplotlib versions)
CAT_COLORS = {
    "noise": "#D55E00",
    "blur": "#0072B2",
    "weather": "#009E73",
    "digital": "#CC79A7",
}

DISPLAY_NAMES = {
    "frosted_glass_blur": "frosted_glass\nblur",
}

SHARED_XLIM = (-9.8, 9.2)
SHARED_YLIM = (0.035, 0.385)
TEXT_HALO = [pe.withStroke(linewidth=2.6, foreground="white", alpha=0.88)]


# ---------- Exact L1 & L5 data from your pasted CSVs ----------
# Columns: corruption, category, level, r18_acc, deit_acc, pearson_mean, n_zero_resnet, n_total
INLINE_ROWS = [
    # Level 1
    ("gaussian_noise",     "noise",   1, 30.9753, 31.7918, 0.3083,   20, 36500),
    ("shot_noise",         "noise",   1, 30.5151, 31.0548, 0.3019,   28, 36500),
    ("impulse_noise",      "noise",   1, 23.2658, 26.3836, 0.2956,   57, 36500),
    ("defocus_blur",       "blur",    1, 37.2986, 33.8740, 0.2956,    5, 36500),
    ("frosted_glass_blur", "blur",    1, 25.2521, 32.5699, 0.2777,   45, 36500),
    ("motion_blur",        "blur",    1, 22.5178, 25.1945, 0.2576,   36, 36500),
    ("zoom_blur",          "blur",    1, 31.8356, 28.1589, 0.3456,   10, 36500),
    ("snow",               "weather", 1, 13.8219, 10.5836, 0.2070,  233, 36500),
    ("frost",              "weather", 1, 32.9479, 30.0274, 0.2994,   22, 36500),
    ("fog",                "weather", 1, 23.1342, 22.0849, 0.3169,   19, 36500),
    ("brightness",         "weather", 1, 47.4685, 41.8082, 0.3039,    2, 36500),
    ("contrast",           "digital", 1, 35.1644, 33.1836, 0.3322,   10, 36500),
    ("elastic",            "digital", 1, 22.1425, 19.1288, 0.2366,   72, 36500),
    ("pixelate",           "digital", 1, 47.4795, 43.2548, 0.3116,    3, 36500),
    ("jpeg",               "digital", 1, 45.8740, 41.2877, 0.3046,    3, 36500),
    # Level 5
    ("gaussian_noise",     "noise",   5,  0.6000,  1.1753, 0.0914, 6982, 36500),
    ("shot_noise",         "noise",   5,  0.9671,  1.7096, 0.0928, 5707, 36500),
    ("impulse_noise",      "noise",   5,  0.5863,  1.0849, 0.0902, 6859, 36500),
    ("defocus_blur",       "blur",    5,  4.6877,  6.3068, 0.1555,  532, 36500),
    ("frosted_glass_blur", "blur",    5,  2.6329,  5.7479, 0.1394, 2239, 36500),
    ("motion_blur",        "blur",    5,  2.8822,  4.7781, 0.1331, 2289, 36500),
    ("zoom_blur",          "blur",    5,  9.8137, 10.6986, 0.2480,  360, 36500),
    ("snow",               "weather", 5,  2.3014,  1.4301, 0.1510, 1718, 36500),
    ("frost",              "weather", 5,  4.5726,  5.7589, 0.2104, 1489, 36500),
    ("fog",                "weather", 5,  1.6822,  1.4630, 0.1663, 5102, 36500),
    ("brightness",         "weather", 5, 36.8685, 28.7973, 0.3095,    5, 36500),
    ("contrast",           "digital", 5,  2.6877,  1.1753, 0.1150, 2925, 36500),
    ("elastic",            "digital", 5, 13.8548, 16.8986, 0.2266,  283, 36500),
    ("pixelate",           "digital", 5, 15.5342, 16.6877, 0.2278,  108, 36500),
    ("jpeg",               "digital", 5, 21.3260, 25.2548, 0.2636,  164, 36500),
]


def load_from_csvs(resnet_csv: str, deit_csv: str, gt_sim_csv: str, use_gt_acc: bool) -> pd.DataFrame:
    gt = pd.read_csv(gt_sim_csv)
    gt["level_num"] = pd.to_numeric(gt["level"], errors="coerce")
    gt = gt[gt["level_num"].isin([1, 5])].copy()
    gt["level"] = gt["level_num"].astype(int)

    if use_gt_acc:
        df = gt.rename(columns={"resnet_acc_pct": "r18_acc", "deit_acc_pct": "deit_acc"})
    else:
        r18 = pd.read_csv(resnet_csv)
        deit = pd.read_csv(deit_csv)
        for frame in (r18, deit):
            frame["level_num"] = pd.to_numeric(frame["level"], errors="coerce")
        r18 = r18[r18["level_num"].isin([1, 5])][["corruption", "level_num", "accuracy_pct"]].rename(
            columns={"level_num": "level", "accuracy_pct": "r18_acc"}
        )
        deit = deit[deit["level_num"].isin([1, 5])][["corruption", "level_num", "accuracy_pct"]].rename(
            columns={"level_num": "level", "accuracy_pct": "deit_acc"}
        )
        r18["level"] = r18["level"].astype(int)
        deit["level"] = deit["level"].astype(int)
        df = gt[["corruption", "category", "level", "pearson_mean", "n_zero_resnet", "n_total"]]
        df = df.merge(r18, on=["corruption", "level"]).merge(deit, on=["corruption", "level"])

    return df[["corruption", "category", "level", "r18_acc", "deit_acc", "pearson_mean", "n_zero_resnet", "n_total"]]


if USE_LOCAL_CSVS:
    df_all = load_from_csvs(RESNET_CSV, DEIT_CSV, GT_SIM_CSV, USE_GT_CSV_ACC)
else:
    df_all = pd.DataFrame(
        INLINE_ROWS,
        columns=["corruption", "category", "level", "r18_acc", "deit_acc", "pearson_mean", "n_zero_resnet", "n_total"],
    )

df_all["delta_acc"] = df_all["deit_acc"] - df_all["r18_acc"]
df_all["zero_pct"] = df_all["n_zero_resnet"] / df_all["n_total"] * 100.0


def bubble_size(zero_pct):
    return 55.0 + zero_pct * 34.0


# Hand-tuned (dx, dy, ha, va) offsets in points for individual L1 / L5 plots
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

# Hand-tuned (anchor_level, dx, dy, ha, va) for the L1 -> L5 trajectory plot
TRAJ_LABELS = {
    "brightness":         (5,   0, -14, "center", "top"),
    "pixelate":           (1, -20,  16, "right",  "bottom"),
    "zoom_blur":          (1,  -6,  14, "right",  "bottom"),
    "frost":              (1,  12,  48, "center", "bottom"),
    "fog":                (1,   6,  26, "left",   "bottom"),
    "defocus_blur":       (1, -14, -28, "right",  "top"),
    "elastic":            (1, -16,   0, "right",  "center"),
    "snow":               (1, -16,  -8, "right",  "top"),
    "contrast":           (5, -20,  -2, "right",  "center"),
    "impulse_noise":      (1,  10,  -4, "left",   "center"),
    "jpeg":               (5,  16,  -2, "left",   "center"),
    "frosted_glass_blur": (1,   0, -14, "center", "top"),
    "motion_blur":        (5,  20, -14, "left",   "top"),
    "shot_noise":         (5,  36, -16, "left",   "top"),
    "gaussian_noise":     (5,  -4, -30, "center", "top"),
}

# Subtle curvature separates the two near-vertical noise arrows
TRAJ_CURVATURE = {
    "gaussian_noise": -0.06,  # bows slightly right
    "shot_noise":      0.06,  # bows slightly left
}


def add_reference_guides(ax) -> None:
    ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.2, zorder=1)
    ax.axvline(CLEAN_DELTA_ACC, color="#9CA3AF", linestyle=":", linewidth=1.1, zorder=1)
    ax.axhline(CLEAN_PEARSON_GT, color="#6B7280", linestyle=":", linewidth=1.1, zorder=1)

    x_right = ax.get_xlim()[1]
    ax.text(
        x_right - 0.15, CLEAN_PEARSON_GT + 0.004,
        f"clean GT r = {CLEAN_PEARSON_GT:.3f}",
        ha="right", va="bottom", fontsize=7.8, color="#4B5563", path_effects=TEXT_HALO,
    )
    ax.text(
        CLEAN_DELTA_ACC - 0.15, ax.get_ylim()[0] + 0.006,
        f"clean ΔAcc = {CLEAN_DELTA_ACC:.2f} pp",
        ha="right", va="bottom", fontsize=7.5, color="#6B7280", rotation=90, path_effects=TEXT_HALO,
    )
    ax.text(-0.25, 1.015, "← ResNet-18 higher acc.", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=8.5, color="#4B5563")
    ax.text(0.25, 1.015, "DeiT-Tiny higher acc. →", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8.5, color="#4B5563")


def add_legends(ax, include_trajectory_key: bool = False) -> None:
    cat_handles = [
        Line2D([0], [0], marker="o", color="none", label=cat.capitalize(),
               markerfacecolor=color, markeredgecolor="#111827", markeredgewidth=0.6, markersize=8.5)
        for cat, color in CAT_COLORS.items()
    ]
    if include_trajectory_key:
        cat_handles.extend([
            Line2D([0], [0], color="none", label=" "),
            Line2D([0], [0], color="none", label="Severity shift:"),
            Line2D([0], [0], marker="o", color="none", label="L1 (start)",
                   markerfacecolor="white", markeredgecolor="#4B5563", markeredgewidth=1.6, markersize=7.5),
            Line2D([0], [0], color="#4B5563", linewidth=1.6, label="L1 → L5 path"),
            Line2D([0], [0], marker="o", color="none", label="L5 (end)",
                   markerfacecolor="#4B5563", markeredgecolor="#111827", markeredgewidth=0.7, markersize=8.5),
        ])

    size_handles = [
        Line2D([0], [0], marker="o", color="none", label=f"{pct:g}%",
               markerfacecolor="none", markeredgecolor="#4B5563", markeredgewidth=1.0,
               markersize=math.sqrt(bubble_size(pct)))
        for pct in (0.1, 5, 10, 19)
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
        bbox_to_anchor=(1.02, 0.39 if include_trajectory_key else 0.62),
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


def plot_level(df: pd.DataFrame, level: int, save_path: str) -> None:
    sub = df[df["level"] == level].copy()
    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.subplots_adjust(left=0.09, right=0.81, bottom=0.11, top=0.88)

    for cat, color in CAT_COLORS.items():
        part = sub[sub["category"] == cat]
        ax.scatter(
            part["delta_acc"],
            part["pearson_mean"],
            s=bubble_size(part["zero_pct"]),
            c=color,
            alpha=0.84,
            edgecolors="#111827",
            linewidths=0.7,
            zorder=3,
        )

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

    if SHARED_AXES:
        ax.set_xlim(*SHARED_XLIM)
        ax.set_ylim(*SHARED_YLIM)
    elif level == 1:
        ax.set_xlim(-7.2, 8.8)
        ax.set_ylim(0.175, 0.370)
    else:
        ax.set_xlim(-9.8, 6.2)
        ax.set_ylim(0.035, 0.335)

    add_reference_guides(ax)
    add_legends(ax, include_trajectory_key=False)
    style_axes(ax, f"ViT Advantage (ΔAcc) vs. GT Explanation Alignment — Severity L{level}")

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    print(f"Saved {save_path}")


def plot_trajectories(df: pd.DataFrame, save_path: str) -> None:
    l1 = df[df["level"] == 1][["corruption", "category", "delta_acc", "pearson_mean", "zero_pct"]]
    l5 = df[df["level"] == 5][["corruption", "category", "delta_acc", "pearson_mean", "zero_pct"]]
    merged = l1.merge(l5, on=["corruption", "category"], suffixes=("_1", "_5"), validate="one_to_one")
    assert len(merged) == 15, f"Expected 15 matched L1/L5 corruptions, got {len(merged)}"

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.subplots_adjust(left=0.09, right=0.81, bottom=0.11, top=0.88)
    ax.set_xlim(*SHARED_XLIM)
    ax.set_ylim(*SHARED_YLIM)
    add_reference_guides(ax)

    # Arrows from L1 -> L5 (shrunk to stop right outside each circle border)
    for row in merged.itertuples(index=False):
        color = CAT_COLORS[row.category]
        rad = TRAJ_CURVATURE.get(row.corruption, 0.0)
        shrink_a = math.sqrt(bubble_size(row.zero_pct_1)) / 2.0 + 1.0
        shrink_b = math.sqrt(bubble_size(row.zero_pct_5)) / 2.0 + 1.2

        arrow = FancyArrowPatch(
            posA=(row.delta_acc_1, row.pearson_mean_1),
            posB=(row.delta_acc_5, row.pearson_mean_5),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.55,
            color=color,
            alpha=0.72,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            zorder=2,
        )
        ax.add_patch(arrow)

    # Start markers (L1 hollow) and end markers (L5 filled, sized by dead maps)
    for cat, color in CAT_COLORS.items():
        part = merged[merged["category"] == cat]
        ax.scatter(
            part["delta_acc_1"],
            part["pearson_mean_1"],
            s=bubble_size(part["zero_pct_1"]),
            facecolors="white",
            edgecolors=color,
            linewidths=1.6,
            zorder=3,
        )
        ax.scatter(
            part["delta_acc_5"],
            part["pearson_mean_5"],
            s=bubble_size(part["zero_pct_5"]),
            c=color,
            alpha=0.84,
            edgecolors="#111827",
            linewidths=0.75,
            zorder=4,
        )

    # Single de-conflicted label per corruption
    for row in merged.itertuples(index=False):
        anchor_lvl, dx, dy, ha, va = TRAJ_LABELS[row.corruption]
        if anchor_lvl == 1:
            ax_x, ax_y, z_pct = row.delta_acc_1, row.pearson_mean_1, row.zero_pct_1
        else:
            ax_x, ax_y, z_pct = row.delta_acc_5, row.pearson_mean_5, row.zero_pct_5

        shrink_b = math.sqrt(bubble_size(z_pct)) / 2.0 + 1.5
        label = DISPLAY_NAMES.get(row.corruption, row.corruption)
        ax.annotate(
            label,
            xy=(ax_x, ax_y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.1,
            color="#1F2937",
            path_effects=TEXT_HALO,
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.65, shrinkA=1, shrinkB=shrink_b),
            zorder=5,
        )

    add_legends(ax, include_trajectory_key=True)
    style_axes(ax, "Severity Trajectories (L1 → L5): ΔAcc vs. GT Explanation Alignment")

    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    print(f"Saved {save_path}")


plot_level(df_all, level=1, save_path="vit_vs_gt_deltaacc_L1.png")
plot_level(df_all, level=5, save_path="vit_vs_gt_deltaacc_L5.png")
plot_trajectories(df_all, save_path="vit_vs_gt_deltaacc_L1_to_L5.png")
plt.show()