#!/usr/bin/env python3
"""
Plot a stacked 2-panel hairline bar graph comparing clean per-class accuracy
for ResNet-18 (top) and DeiT-Tiny (bottom) using the exact same class order
and no class labels, plus a summary CSV.

Reads either:
1. compare_gradcam_legrad.py outputs (--input-dir or --npz pointing to
     per_image_similarity.npz or shards/clean.npz), OR
2. Model checkpoints directly (--resnet-ckpt and/or --deit-ckpt).

Usage:
  # Fast CPU mode from compare_gradcam_legrad.py outputs (aligned to ResNet-18)
  python plot_clean_accuracy_per_class.py \
    --input-dir ./outputs/gradcam_vs_legrad_pred \
    --output-dir ./outputs/clean_acc_per_class \
    --also-pdf

  # Sort both panels by mean accuracy across both models with thinner hairlines
  python plot_clean_accuracy_per_class.py \
    --npz ./outputs/gradcam_vs_legrad_pred/shards/clean.npz \
    --sort mean \
    --line-width 0.6 \
    --also-pdf

  # Direct inference from checkpoints (no Grad-CAM/LeGrad overhead)
  python plot_clean_accuracy_per_class.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/clean_acc_per_class \
    --also-pdf
"""

import argparse
import csv
import importlib
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_META: Dict[str, Tuple[str, str]] = {
    "resnet18": ("ResNet-18", "#1f77b4"),
    "deit_tiny": ("DeiT-Tiny", "#d95f02"),
}


# ---------------------------------------------------------------------------
# Data loading (.npz mode vs. direct checkpoint inference)
# ---------------------------------------------------------------------------

def _resolve_npz(input_dir: Optional[str], npz_arg: Optional[str]) -> Optional[str]:
    if npz_arg is not None:
        return npz_arg
    if input_dir is None:
        return None
    for rel in ("per_image_similarity.npz", os.path.join("shards", "clean.npz")):
        cand = os.path.join(input_dir, rel)
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Neither per_image_similarity.npz nor shards/clean.npz found in {input_dir}"
    )


def _load_from_npz(npz_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        gt = z["gt"].astype(np.int64)
        if "conditions" in z.files:
            conds = [str(c) for c in z["conditions"].tolist()]
            if "clean" not in conds:
                raise ValueError(f"No 'clean' condition in {npz_path}. Found: {conds[:10]}")
            ci = conds.index("clean")
            preds = {
                "resnet18": z["r_pred"][ci].astype(np.int64),
                "deit_tiny": z["d_pred"][ci].astype(np.int64),
            }
        else:
            preds = {}
            if "r_pred" in z.files:
                preds["resnet18"] = z["r_pred"].astype(np.int64)
            if "d_pred" in z.files:
                preds["deit_tiny"] = z["d_pred"].astype(np.int64)
    if not preds:
        raise ValueError(f"No r_pred/d_pred arrays found in {npz_path}")
    return gt, preds


def _load_state_dict(ckpt_path: str, device):
    import torch

    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def _predict_from_checkpoints(
    dataset_name: str,
    data_root: str,
    ckpt_paths: Dict[str, str],
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[str]]:
    import torch
    from torch.utils.data import DataLoader
    from datasets import load_dataset_config
    from models import get_model_required_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sizes = [get_model_required_size(m) for m in ckpt_paths]
    non_null = {s for s in sizes if s is not None}
    if len(non_null) > 1:
        raise ValueError(f"Conflicting REQUIRED_IMAGE_SIZE values: {dict(zip(ckpt_paths, sizes))}")
    image_size = next(iter(non_null)) if non_null else 224

    cfg = load_dataset_config(dataset_name, data_root, image_size)
    num_classes = len(cfg.classes)
    loader = DataLoader(
        cfg.test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    models_loaded = {}
    for m_name, ckpt_path in ckpt_paths.items():
        mod = importlib.import_module(f"models.{m_name}")
        m = mod.build_model(num_classes=num_classes, image_size=image_size, pretrained=False).model
        m.load_state_dict(_load_state_dict(ckpt_path, device), strict=True)
        m.to(device).eval()
        models_loaded[m_name] = m

    gt_chunks: List[np.ndarray] = []
    pred_chunks: Dict[str, List[np.ndarray]] = {m: [] for m in models_loaded}
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            gt_chunks.append(y.numpy().astype(np.int64))
            for m_name, m in models_loaded.items():
                pred_chunks[m_name].append(m(x).argmax(dim=1).cpu().numpy().astype(np.int64))

    gt = np.concatenate(gt_chunks, axis=0)
    preds = {m_name: np.concatenate(chunks, axis=0) for m_name, chunks in pred_chunks.items()}
    return gt, preds, list(cfg.classes)


def _load_class_names(
    path: Optional[str],
    num_classes: int,
    fallback_names: Optional[List[str]] = None,
) -> List[str]:
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            names = [line.strip().split()[0] for line in f if line.strip()]
        if len(names) >= num_classes:
            return names[:num_classes]
    if fallback_names is not None and len(fallback_names) == num_classes:
        return fallback_names
    return [f"class_{i:03d}" for i in range(num_classes)]


# ---------------------------------------------------------------------------
# Metrics & plotting
# ---------------------------------------------------------------------------

def _per_class_accuracy(
    gt: np.ndarray, pred: np.ndarray, num_classes: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    counts = np.bincount(gt, minlength=num_classes)[:num_classes]
    correct = np.bincount(gt[pred == gt], minlength=num_classes)[:num_classes]
    acc = np.full(num_classes, np.nan, dtype=np.float64)
    nonzero = counts > 0
    acc[nonzero] = (correct[nonzero] / counts[nonzero]) * 100.0
    overall = float((pred == gt).mean() * 100.0) if gt.size else float("nan")
    return acc, counts, overall


def _shared_sort_order(
    acc_map: Dict[str, np.ndarray],
    sort_mode: str,
    plot_keys: List[str],
) -> Tuple[np.ndarray, str]:
    n = acc_map[plot_keys[0]].size
    if sort_mode == "index":
        return np.arange(n, dtype=np.int64), "dataset index order"
    if sort_mode == "mean":
        stacked = np.vstack([acc_map[k] for k in plot_keys])
        with np.errstate(invalid="ignore"):
            mean_vals = np.nanmean(stacked, axis=0)
        vals = np.where(np.isfinite(mean_vals), mean_vals, -1.0)
        return np.argsort(-vals, kind="stable"), "mean accuracy"

    ref_key = "resnet18" if sort_mode == "resnet" else "deit_tiny"
    if ref_key not in acc_map:
        print(f"Note: '{ref_key}' not available for sorting; falling back to '{plot_keys[0]}'.")
        ref_key = plot_keys[0]
    vals = np.where(np.isfinite(acc_map[ref_key]), acc_map[ref_key], -1.0)
    return np.argsort(-vals, kind="stable"), f"{MODEL_META[ref_key][0]} accuracy"


def _print_stats(
    model_key: str,
    acc: np.ndarray,
    overall: float,
    class_names: List[str],
) -> None:
    label = MODEL_META[model_key][0]
    finite_idx = np.where(np.isfinite(acc))[0]
    vals = acc[finite_idx]
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    order = finite_idx[np.argsort(acc[finite_idx])]
    worst = ", ".join(f"{class_names[i]} ({acc[i]:.0f}%)" for i in order[:3])
    best = ", ".join(f"{class_names[i]} ({acc[i]:.0f}%)" for i in order[-3:][::-1])
    print(
        f"{label:<10} overall={overall:5.2f}% | class mean={vals.mean():5.2f}% "
        f"std={vals.std():5.2f}% | min={vals.min():4.1f}% Q25={q25:4.1f}% "
        f"med={med:4.1f}% Q75={q75:4.1f}% max={vals.max():5.1f}%"
    )
    print(f"           bottom-3: {worst}")
    print(f"           top-3:    {best}")


def _plot_stacked_bargraphs(
    plot_keys: List[str],
    acc_map: Dict[str, np.ndarray],
    overall_map: Dict[str, float],
    order: np.ndarray,
    sort_desc: str,
    out_base: str,
    figsize: Tuple[float, float],
    line_width: float,
    also_pdf: bool,
    fmt: str,
    dpi: int,
) -> None:
    n = order.size
    x = np.arange(n)

    fig, axes = plt.subplots(
        nrows=len(plot_keys),
        ncols=1,
        figsize=figsize,
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    axes_list = axes.ravel()

    for idx, (ax, model_key) in enumerate(zip(axes_list, plot_keys)):
        display_name, color = MODEL_META[model_key]
        y = acc_map[model_key][order]
        overall = overall_map[model_key]
        valid = np.isfinite(y)

        lc = ax.vlines(x[valid], 0.0, y[valid], colors=color, linewidth=line_width, zorder=2)
        lc.set_capstyle("butt")

        ax.axhline(
            overall,
            color="#222222",
            linestyle="--",
            linewidth=0.85,
            alpha=0.85,
            zorder=3,
            label=f"Mean: {overall:.2f}%",
        )

        ax.set_xlim(-2, n + 1)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([])
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=7.5, length=2.5, width=0.7, colors="#222222")

        ax.set_ylabel("Clean Acc. (%)", fontsize=8.5, labelpad=3)
        ax.set_title(
            display_name,
            loc="left",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
            pad=5,
        )

        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            borderaxespad=0.15,
            frameon=False,
            fontsize=7.6,
            handlelength=2.0,
        )

        ax.grid(axis="y", color="#e6e6e6", linewidth=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.spines["left"].set_linewidth(0.7)
        ax.spines["bottom"].set_linewidth(0.7)

        if idx == len(plot_keys) - 1:
            panel_note = "same order in both panels, " if len(plot_keys) > 1 else ""
            ax.set_xlabel(
                f"Classes ({panel_note}sorted by {sort_desc}; n = {n})",
                fontsize=8.5,
                labelpad=5,
            )

    fig.tight_layout(pad=0.45, h_pad=1.15)
    fig.savefig(f"{out_base}.{fmt}", dpi=dpi, bbox_inches="tight", facecolor="white")
    if also_pdf and fmt.lower() != "pdf":
        fig.savefig(f"{out_base}.pdf", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_base}.{fmt}" + (" (+ .pdf)" if also_pdf and fmt.lower() != "pdf" else ""))


def _write_csv(
    out_path: str,
    class_names: List[str],
    counts: np.ndarray,
    acc_map: Dict[str, np.ndarray],
) -> None:
    has_r = "resnet18" in acc_map
    has_d = "deit_tiny" in acc_map
    header = ["class_idx", "class_name", "n_images"]
    if has_r:
        header.append("resnet18_acc_pct")
    if has_d:
        header.append("deit_tiny_acc_pct")
    if has_r and has_d:
        header.append("diff_deit_minus_r18")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, name in enumerate(class_names):
            row = [i, name, int(counts[i])]
            if has_r:
                row.append(f"{acc_map['resnet18'][i]:.2f}" if np.isfinite(acc_map["resnet18"][i]) else "")
            if has_d:
                row.append(f"{acc_map['deit_tiny'][i]:.2f}" if np.isfinite(acc_map["deit_tiny"][i]) else "")
            if has_r and has_d:
                if np.isfinite(acc_map["resnet18"][i]) and np.isfinite(acc_map["deit_tiny"][i]):
                    row.append(f"{acc_map['deit_tiny'][i] - acc_map['resnet18'][i]:+.2f}")
                else:
                    row.append("")
            w.writerow(row)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot stacked hairline bar graphs comparing clean accuracy per class across models."
    )
    p.add_argument("--input-dir", default=None, help="Run dir containing per_image_similarity.npz or shards/clean.npz.")
    p.add_argument("--npz", default=None, help="Explicit path to per_image_similarity.npz or shards/clean.npz.")
    p.add_argument("--resnet-ckpt", default=None, help="Optional ResNet-18 checkpoint (used if no --input-dir/--npz).")
    p.add_argument("--deit-ckpt", default=None, help="Optional DeiT-Tiny checkpoint (used if no --input-dir/--npz).")
    p.add_argument("--dataset", default="places365_small")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=None, help="Override class count (inferred if omitted).")
    p.add_argument("--class-names-file", default=None, help="Optional text file with one class name per line.")
    p.add_argument("--output-dir", default="./outputs/clean_acc_per_class")
    p.add_argument(
        "--sort",
        choices=("resnet", "deit", "mean", "index"),
        default="resnet",
        help="Shared class order for both panels: resnet (default), deit, mean, or raw index.",
    )
    p.add_argument("--line-width", type=float, default=0.7, help="Vertical bar line width in points (default: 0.7).")
    p.add_argument("--figsize", nargs=2, type=float, default=[7.16, 3.25], metavar=("W", "H"),
                   help="Stacked figure size in inches (default: 7.16 3.25, IEEEtran text width).")
    p.add_argument("--format", dest="fmt", choices=("png", "pdf", "svg"), default="png")
    p.add_argument("--also-pdf", action="store_true", help="Also save sibling vector PDF.")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    npz_path = _resolve_npz(args.input_dir, args.npz)
    fallback_names: Optional[List[str]] = None

    if npz_path is not None:
        print(f"Loading clean predictions from: {npz_path}")
        gt, preds = _load_from_npz(npz_path)
    else:
        ckpts = {}
        if args.resnet_ckpt:
            ckpts["resnet18"] = args.resnet_ckpt
        if args.deit_ckpt:
            ckpts["deit_tiny"] = args.deit_ckpt
        if not ckpts:
            raise ValueError("Provide --input-dir / --npz, or at least one of --resnet-ckpt / --deit-ckpt.")
        gt, preds, fallback_names = _predict_from_checkpoints(
            args.dataset, args.data_root, ckpts, args.batch_size, args.num_workers
        )

    plot_keys = [k for k in MODEL_META if k in preds]
    inferred_max = max(int(gt.max()), *(int(p.max()) for p in preds.values())) + 1
    num_classes = args.num_classes or (len(fallback_names) if fallback_names else inferred_max)
    class_names = _load_class_names(args.class_names_file, num_classes, fallback_names)

    acc_map: Dict[str, np.ndarray] = {}
    counts: Optional[np.ndarray] = None
    overall_map: Dict[str, float] = {}

    for m_key in plot_keys:
        acc, c, overall = _per_class_accuracy(gt, preds[m_key], num_classes)
        acc_map[m_key] = acc
        overall_map[m_key] = overall
        counts = c
        _print_stats(m_key, acc, overall, class_names)

    assert counts is not None
    if np.unique(counts).size > 1:
        print(f"Note: unequal class counts (min={counts.min()}, max={counts.max()}).")

    order, sort_desc = _shared_sort_order(acc_map, args.sort, plot_keys)
    print(f"Shared class order: {sort_desc} (n={order.size})")

    out_base = os.path.join(args.output_dir, "clean_acc_per_class_comparison")
    _plot_stacked_bargraphs(
        plot_keys=plot_keys,
        acc_map=acc_map,
        overall_map=overall_map,
        order=order,
        sort_desc=sort_desc,
        out_base=out_base,
        figsize=(args.figsize[0], args.figsize[1]),
        line_width=args.line_width,
        also_pdf=args.also_pdf,
        fmt=args.fmt,
        dpi=args.dpi,
    )

    _write_csv(os.path.join(args.output_dir, "clean_accuracy_per_class.csv"), class_names, counts, acc_map)


if __name__ == "__main__":
    main()