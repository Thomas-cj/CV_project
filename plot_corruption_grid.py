#!/usr/bin/env python3
"""
Generate a figure showing all 15 ImageNet-C corruptions at severity levels 1-5
applied to a single sample image from the dataset (or a custom image file).

Usage:
  # Default: first validation image, portrait 15x6 grid (great for LaTeX appendix)
  python plot_corruption_grid.py --data-root ./data --output ./outputs/corruption_grid.png

  # Pick a specific sample index or scene class, also export vector PDF
  python plot_corruption_grid.py --class-name mountain --class-offset 3 --also-pdf

  # Landscape 6x15 grid (great for full-width figure* or slides), hide title for LaTeX captions
  python plot_corruption_grid.py --index 42 --layout landscape --no-title --output ./outputs/corruption_grid.pdf

  # Use a custom image file instead of loading Places365
  python plot_corruption_grid.py --image-path ./sample.jpg --output ./outputs/sample_grid.png
"""

import argparse
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
import torchvision.transforms as T
from PIL import Image

from datasets import load_dataset_config
from datasets.places365_small import (
    CORRUPTION_CATEGORIES,
    CORRUPTION_CHOICES,
    build_corruption,
)

DISPLAY_NAMES = {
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

LANDSCAPE_NAMES = {
    "gaussian_noise": "Gaussian\nNoise",
    "shot_noise": "Shot\nNoise",
    "impulse_noise": "Impulse\nNoise",
    "defocus_blur": "Defocus\nBlur",
    "frosted_glass_blur": "Frosted\nGlass Blur",
    "motion_blur": "Motion\nBlur",
    "zoom_blur": "Zoom\nBlur",
    "snow": "Snow",
    "frost": "Frost",
    "fog": "Fog",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "elastic": "Elastic",
    "pixelate": "Pixelate",
    "jpeg": "JPEG",
}

CATEGORY_COLORS = {
    "noise": "#c0392b",
    "blur": "#2980b9",
    "weather": "#16a085",
    "digital": "#8e44ad",
}

LEVELS: Tuple[int, ...] = (1, 2, 3, 4, 5)


def load_clean_sample(args: argparse.Namespace) -> Tuple[torch.Tensor, str]:
    """Return a clean (C, H, W) float tensor in [0, 1] and a short label for it."""
    pre_tf = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(args.image_size),
            T.ToTensor(),
        ]
    )

    if args.image_path is not None:
        with Image.open(args.image_path) as img:
            x_clean = pre_tf(img.convert("RGB"))
        return x_clean, os.path.basename(args.image_path)

    # Omit corruption/level kwargs so clean loading works across dataset modules
    clean_cfg = load_dataset_config(args.dataset, args.data_root, args.image_size)
    test_ds = clean_cfg.test_dataset
    classes = clean_cfg.classes

    # Resolve target dataset index
    if args.class_name is not None:
        target_name = args.class_name.strip().lower()
        matches = [i for i, c in enumerate(classes) if c.lower() == target_name]
        if not matches:
            raise ValueError(f"Class '{args.class_name}' not found in dataset classes.")
        if len(matches) > 1:
            print(
                f"Note: '{args.class_name}' matches multiple class indices {matches}; "
                f"using index {matches[0]} (pass --class-idx to select another)."
            )
        target_cls_idx = matches[0]
        sample_idx = _find_class_sample_index(test_ds, target_cls_idx, args.class_offset)
    elif args.class_idx is not None:
        if not (0 <= args.class_idx < len(classes)):
            raise ValueError(f"--class-idx must be in [0, {len(classes) - 1}], got {args.class_idx}")
        sample_idx = _find_class_sample_index(test_ds, args.class_idx, args.class_offset)
    else:
        if not (0 <= args.index < len(test_ds)):
            raise ValueError(f"--index must be in [0, {len(test_ds) - 1}], got {args.index}")
        sample_idx = args.index

    # Prefer loading the original image directly so it is strictly pre-normalization
    if hasattr(test_ds, "imgs"):
        img_path, target = test_ds.imgs[sample_idx]
        with Image.open(img_path) as img:
            x_clean = pre_tf(img.convert("RGB"))
    else:
        x_norm, target = test_ds[sample_idx]
        mean = torch.tensor(clean_cfg.mean, dtype=x_norm.dtype).view(-1, 1, 1)
        std = torch.tensor(clean_cfg.std, dtype=x_norm.dtype).view(-1, 1, 1)
        x_clean = (x_norm * std + mean).clamp(0.0, 1.0)

    target_int = int(target.item()) if isinstance(target, torch.Tensor) else int(target)
    label = f"{classes[target_int]} (class {target_int}, val idx {sample_idx})"
    return x_clean, label


def _find_class_sample_index(dataset, class_idx: int, offset: int) -> int:
    targets = (
        dataset.targets
        if hasattr(dataset, "targets")
        else [y for _, y in dataset.imgs]
    )
    hits = [i for i, y in enumerate(targets) if int(y) == class_idx]
    if not hits:
        raise ValueError(f"No samples found for class index {class_idx}.")
    if not (0 <= offset < len(hits)):
        raise ValueError(
            f"--class-offset must be in [0, {len(hits) - 1}] for class {class_idx}, got {offset}"
        )
    return hits[offset]


def generate_corrupted_grid(x_clean: torch.Tensor, seed: int) -> List[List[torch.Tensor]]:
    """
    Build a 15 x 5 matrix of corrupted [0, 1] tensors.
    Uses the same RNG seed across levels 1..5 of each corruption so the noise/blur
    pattern stays consistent while severity increases.
    """
    rows: List[List[torch.Tensor]] = []
    for c_idx, corr_name in enumerate(CORRUPTION_CHOICES):
        corr_seed = seed + c_idx * 100
        level_imgs: List[torch.Tensor] = []
        for level in LEVELS:
            torch.manual_seed(corr_seed)
            op = build_corruption(corr_name, level)
            level_imgs.append(op(x_clean.clone()).detach().cpu().clamp(0.0, 1.0))
        rows.append(level_imgs)
    return rows


def to_rgb_array(tensor: torch.Tensor):
    return tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def contiguous_category_runs() -> List[Tuple[str, int, int]]:
    runs: List[Tuple[str, int, int]] = []
    start = 0
    for i in range(1, len(CORRUPTION_CHOICES) + 1):
        prev_cat = CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[i - 1]]
        curr_cat = (
            CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[i]]
            if i < len(CORRUPTION_CHOICES)
            else None
        )
        if curr_cat != prev_cat:
            runs.append((prev_cat, start, i - 1))
            start = i
    return runs


def style_tile_ax(ax: plt.Axes, is_clean: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    color = "#333333" if is_clean else "#cccccc"
    lw = 0.9 if is_clean else 0.5
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


def build_portrait_figure(
    x_clean: torch.Tensor,
    corr_grid: List[List[torch.Tensor]],
    title: str,
    show_title: bool,
) -> plt.Figure:
    """15 rows (corruptions grouped by category) x 6 columns (Clean, Levels 1-5)."""
    tile = 1.35
    cell_gap = 0.06
    cat_gap = 0.22
    clean_gap = 0.18

    left_margin = 2.15
    right_margin = 0.18
    top_margin = 0.48 + (0.38 if show_title else 0.0)
    bottom_margin = 0.18

    n_rows = len(CORRUPTION_CHOICES)
    row_tops: List[float] = []
    y_cursor = 0.0
    for r in range(n_rows):
        if r > 0:
            prev_cat = CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[r - 1]]
            curr_cat = CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[r]]
            y_cursor += cat_gap if curr_cat != prev_cat else cell_gap
        row_tops.append(y_cursor)
        y_cursor += tile

    grid_h = y_cursor
    grid_w = tile + clean_gap + 5 * tile + 4 * cell_gap
    fig_w = left_margin + grid_w + right_margin
    fig_h = top_margin + grid_h + bottom_margin

    x_cols = [left_margin] + [
        left_margin + tile + clean_gap + i * (tile + cell_gap) for i in range(5)
    ]

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    clean_np = to_rgb_array(x_clean)

    # Column headers
    col_headers = ["Clean"] + [f"Level {lvl}" for lvl in LEVELS]
    header_y = (fig_h - top_margin + 0.10) / fig_h
    for c_idx, text in enumerate(col_headers):
        cx = (x_cols[c_idx] + tile * 0.5) / fig_w
        fig.text(
            cx,
            header_y,
            text,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
        )

    # Image tiles + row labels
    for r, corr_name in enumerate(CORRUPTION_CHOICES):
        y_in = fig_h - top_margin - row_tops[r] - tile
        y_norm = y_in / fig_h

        # Clean column
        ax0 = fig.add_axes([x_cols[0] / fig_w, y_norm, tile / fig_w, tile / fig_h])
        ax0.imshow(clean_np)
        style_tile_ax(ax0, is_clean=True)

        # Severity columns 1..5
        for lvl_idx in range(5):
            ax = fig.add_axes(
                [x_cols[lvl_idx + 1] / fig_w, y_norm, tile / fig_w, tile / fig_h]
            )
            ax.imshow(to_rgb_array(corr_grid[r][lvl_idx]))
            style_tile_ax(ax, is_clean=False)

        # Row name label
        fig.text(
            (left_margin - 0.10) / fig_w,
            (y_in + tile * 0.5) / fig_h,
            DISPLAY_NAMES[corr_name],
            ha="right",
            va="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#222222",
        )

    # Category brackets on far left
    bracket_x = 0.40 / fig_w
    cat_label_x = 0.24 / fig_w
    for cat, r_start, r_end in contiguous_category_runs():
        y_top = (fig_h - top_margin - row_tops[r_start] - 0.04) / fig_h
        y_bot = (fig_h - top_margin - row_tops[r_end] - tile + 0.04) / fig_h
        color = CATEGORY_COLORS[cat]
        fig.add_artist(
            Line2D(
                [bracket_x, bracket_x],
                [y_bot, y_top],
                transform=fig.transFigure,
                color=color,
                linewidth=2.4,
                solid_capstyle="round",
            )
        )
        fig.text(
            cat_label_x,
            0.5 * (y_top + y_bot),
            cat.upper(),
            ha="center",
            va="center",
            rotation=90,
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    if show_title:
        fig.text(
            0.5,
            (fig_h - 0.16) / fig_h,
            title,
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
            color="#111111",
        )

    return fig


def build_landscape_figure(
    x_clean: torch.Tensor,
    corr_grid: List[List[torch.Tensor]],
    title: str,
    show_title: bool,
) -> plt.Figure:
    """6 rows (Clean, Levels 1-5) x 15 columns (corruptions grouped by category)."""
    tile = 1.25
    cell_gap = 0.06
    cat_gap = 0.22
    clean_gap = 0.18

    left_margin = 0.95
    right_margin = 0.18
    top_margin = 0.88 + (0.40 if show_title else 0.0)
    bottom_margin = 0.18

    n_cols = len(CORRUPTION_CHOICES)
    col_lefts: List[float] = []
    x_cursor = 0.0
    for c in range(n_cols):
        if c > 0:
            prev_cat = CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[c - 1]]
            curr_cat = CORRUPTION_CATEGORIES[CORRUPTION_CHOICES[c]]
            x_cursor += cat_gap if curr_cat != prev_cat else cell_gap
        col_lefts.append(left_margin + x_cursor)
        x_cursor += tile

    grid_w = x_cursor
    grid_h = tile + clean_gap + 5 * tile + 4 * cell_gap
    fig_w = left_margin + grid_w + right_margin
    fig_h = top_margin + grid_h + bottom_margin

    y_rows = [fig_h - top_margin - tile] + [
        fig_h - top_margin - tile - clean_gap - (i + 1) * tile - i * cell_gap
        for i in range(5)
    ]

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    clean_np = to_rgb_array(x_clean)

    # Row labels
    row_headers = ["Clean"] + [f"Level {lvl}" for lvl in LEVELS]
    for r_idx, text in enumerate(row_headers):
        fig.text(
            (left_margin - 0.10) / fig_w,
            (y_rows[r_idx] + tile * 0.5) / fig_h,
            text,
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#222222",
        )

    # Image tiles + corruption labels
    label_y = (fig_h - top_margin + 0.08) / fig_h
    for c, corr_name in enumerate(CORRUPTION_CHOICES):
        x_norm = col_lefts[c] / fig_w

        # Clean row
        ax0 = fig.add_axes([x_norm, y_rows[0] / fig_h, tile / fig_w, tile / fig_h])
        ax0.imshow(clean_np)
        style_tile_ax(ax0, is_clean=True)

        # Severity rows 1..5
        for lvl_idx in range(5):
            ax = fig.add_axes(
                [x_norm, y_rows[lvl_idx + 1] / fig_h, tile / fig_w, tile / fig_h]
            )
            ax.imshow(to_rgb_array(corr_grid[c][lvl_idx]))
            style_tile_ax(ax, is_clean=False)

        fig.text(
            (col_lefts[c] + tile * 0.5) / fig_w,
            label_y,
            LANDSCAPE_NAMES[corr_name],
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            color="#222222",
            linespacing=1.05,
        )

    # Category brackets along top
    bracket_y = (fig_h - top_margin + 0.56) / fig_h
    cat_text_y = (fig_h - top_margin + 0.62) / fig_h
    for cat, c_start, c_end in contiguous_category_runs():
        x_left = (col_lefts[c_start] + 0.04) / fig_w
        x_right = (col_lefts[c_end] + tile - 0.04) / fig_w
        color = CATEGORY_COLORS[cat]
        fig.add_artist(
            Line2D(
                [x_left, x_right],
                [bracket_y, bracket_y],
                transform=fig.transFigure,
                color=color,
                linewidth=2.4,
                solid_capstyle="round",
            )
        )
        fig.text(
            0.5 * (x_left + x_right),
            cat_text_y,
            cat.upper(),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    if show_title:
        fig.text(
            0.5,
            (fig_h - 0.16) / fig_h,
            title,
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
            color="#111111",
        )

    return fig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot all 15 corruptions across severity levels 1-5 on one sample image."
    )
    p.add_argument("--dataset", default="places365_small", help="Dataset module name")
    p.add_argument("--data-root", default="./data", help="Root directory for dataset")
    p.add_argument("--image-size", type=int, default=224, help="Center crop size (default: 224)")
    p.add_argument("--index", type=int, default=0, help="Validation sample index (default: 0)")
    p.add_argument("--class-name", type=str, default=None, help="Select sample by class name")
    p.add_argument("--class-idx", type=int, default=None, help="Select sample by numeric class index")
    p.add_argument(
        "--class-offset",
        type=int,
        default=0,
        help="Which image inside --class-name/--class-idx to pick (default: 0)",
    )
    p.add_argument(
        "--image-path",
        type=str,
        default=None,
        help="Optional path to a custom image file (bypasses loading the dataset)",
    )
    p.add_argument(
        "--layout",
        choices=("portrait", "landscape"),
        default="portrait",
        help="portrait = 15x6 (appendix/full page), landscape = 6x15 (wide figure/slides)",
    )
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for stochastic corruptions")
    p.add_argument("--dpi", type=int, default=200, help="Output DPI for raster formats (default: 200)")
    p.add_argument("--no-title", action="store_true", help="Omit figure title (useful with LaTeX captions)")
    p.add_argument(
        "--output",
        type=str,
        default="./outputs/places365_corruptions_grid.png",
        help="Output figure path (.png, .pdf, etc.)",
    )
    p.add_argument(
        "--also-pdf",
        action="store_true",
        help="Also save a sibling .pdf alongside a non-PDF --output",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if sum(x is not None for x in (args.image_path, args.class_name, args.class_idx)) > 1:
        raise ValueError("Pass at most one of --image-path, --class-name, or --class-idx.")

    print("Loading clean sample...")
    x_clean, sample_label = load_clean_sample(args)
    print(f"Selected: {sample_label}")

    print("Applying 15 corruptions x 5 severity levels (75 transforms)...")
    corr_grid = generate_corrupted_grid(x_clean, seed=args.seed)

    title = f"15 ImageNet-C Corruptions Across Severity Levels 1–5 — {sample_label}"
    if args.layout == "portrait":
        fig = build_portrait_figure(x_clean, corr_grid, title, show_title=not args.no_title)
    else:
        fig = build_landscape_figure(x_clean, corr_grid, title, show_title=not args.no_title)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to: {args.output}")

    if args.also_pdf and not args.output.lower().endswith(".pdf"):
        pdf_path = os.path.splitext(args.output)[0] + ".pdf"
        fig.savefig(pdf_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved vector PDF to: {pdf_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()