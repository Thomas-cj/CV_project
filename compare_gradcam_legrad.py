#!/usr/bin/env python3
"""
Compare ResNet-18 Grad-CAM (utils/gradcam_utils.py math) and DeiT-Tiny LeGrad
(utils/legrad_utils.py math) using cosine similarity and mean-centered Pearson r
across every validation image and all 75 ImageNet-C pairings (+ clean baseline).

Saves resumable per-condition .npz shards, stitches per_image_similarity.npz,
and writes summary_similarity.{csv,txt}.

Usage:
  # 1. Fast smoke test (200 stratified images, 2 corruptions x 2 levels)
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --max-images 200 \
    --corruptions gaussian_noise brightness \
    --levels 1 5 \
    --sample-indices 0 500 1000

  # 2. Full run matching utils/ defaults (pred target + post-upsample min-max norm)
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/gradcam_vs_legrad_pred \
    --batch-size 64 \
    --num-workers 4 \
    --target pred \
    --resume

  # 3. Same run explaining the ground-truth label for both models
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/gradcam_vs_legrad_gt \
    --batch-size 64 \
    --num-workers 4 \
    --target gt \
    --resume
"""

import argparse
import csv
import importlib
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from datasets import load_dataset_config
from datasets.places365_small import CORRUPTION_CATEGORIES, CORRUPTION_CHOICES
from models import get_model_required_size

CORRUPTION_ALIASES: Dict[str, str] = {
    "noise": "gaussian_noise",
    "glass_blur": "frosted_glass_blur",
    "elastic_transform": "elastic",
    "jpeg_compression": "jpeg",
}

TARGET_ALIASES: Dict[str, str] = {
    "pred": "pred",
    "predicted": "pred",
    "gt": "gt",
    "true": "gt",
    "clean_pred": "clean_pred",
}


def _resolve_corruption(name: str) -> str:
    key = name.strip().lower()
    key = CORRUPTION_ALIASES.get(key, key)
    if key not in CORRUPTION_CHOICES:
        raise ValueError(f"Unknown corruption '{name}'. Valid: {list(CORRUPTION_CHOICES)}")
    return key


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def _set_eval_activation_grads_only(model: nn.Module) -> None:
    """
    Freeze parameter gradients so autograd skips unused weight-gradient GEMMs.
    Passing inputs with requires_grad=True keeps all activation/attention grads exact.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def _load_state_dict(ckpt_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def _build_model(
    model_name: str,
    num_classes: int,
    image_size: int,
    ckpt_path: str,
    device: torch.device,
) -> nn.Module:
    mod = importlib.import_module(f"models.{model_name}")
    cfg = mod.build_model(
        num_classes=num_classes,
        image_size=image_size,
        pretrained=False,
    )
    model = cfg.model

    state_dict = _load_state_dict(ckpt_path, device)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    _set_eval_activation_grads_only(model)
    return model


def _minmax_per_sample(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample min-max norm matching utils/*.py; constant maps become exact zeros."""
    flat = x.flatten(1)
    lo = flat.min(dim=1, keepdim=True).values.view(-1, 1, 1, 1)
    hi = flat.max(dim=1, keepdim=True).values.view(-1, 1, 1, 1)
    denom = hi - lo
    out = (x - lo) / (denom + eps)
    return torch.where(denom > eps, out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# Grad-CAM (matches utils/gradcam_utils.py)
# ---------------------------------------------------------------------------

class GradCAMExtractor:
    """Batched Grad-CAM on ResNet-18 model.layer4[-1] using autograd.grad."""

    def __init__(self, model: nn.Module, sim_size: int = 224) -> None:
        self.model = model
        self.sim_size = sim_size
        self.target_layer = model.layer4[-1]
        self._feat: Optional[torch.Tensor] = None
        self._hook = self.target_layer.register_forward_hook(self._save_feat)

    def _save_feat(self, _mod: nn.Module, _inp, out: torch.Tensor) -> None:
        self._feat = out

    def compute(
        self,
        x: torch.Tensor,
        target_mode: str,
        gt_labels: torch.Tensor,
        override_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (maps [B, sim_size, sim_size], pred_classes [B])."""
        self._feat = None
        x_in = x.detach().requires_grad_(True)
        logits = self.model(x_in)
        preds = logits.detach().argmax(dim=1)

        if target_mode == "gt":
            targets = gt_labels
        elif target_mode == "pred":
            targets = preds
        elif target_mode == "clean_pred":
            if override_targets is None:
                raise ValueError("override_targets required for target_mode='clean_pred'")
            targets = override_targets
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")

        feat = self._feat
        if feat is None or not feat.requires_grad:
            raise RuntimeError("Grad-CAM hook did not capture a differentiable feature tensor.")

        # In eval() mode samples are independent -> autograd stops at layer4[-1]
        scores = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        grad = torch.autograd.grad(scores.sum(), feat, retain_graph=False)[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feat.detach()).sum(dim=1, keepdim=True))
        self._feat = None

        if cam.shape[-2:] != (self.sim_size, self.sim_size):
            cam = F.interpolate(
                cam, size=(self.sim_size, self.sim_size), mode="bilinear", align_corners=False
            )
        return cam.squeeze(1), preds

    def close(self) -> None:
        self._hook.remove()


# ---------------------------------------------------------------------------
# LeGrad (matches utils/legrad_utils.py)
# ---------------------------------------------------------------------------

def _parse_layer_spec(spec: str, n_layers: int) -> List[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(n_layers))
    indices: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo = int(lo_s) if lo_s else 0
            hi = int(hi_s) if hi_s else n_layers
            if lo < 0:
                lo += n_layers
            if hi < 0:
                hi += n_layers
            indices.extend(range(max(0, lo), min(n_layers, hi)))
        else:
            idx = int(part)
            if idx < 0:
                idx += n_layers
            if 0 <= idx < n_layers:
                indices.append(idx)
    if not indices:
        raise ValueError(f"Layer spec '{spec}' selected no blocks out of {n_layers}.")
    return sorted(set(indices))


def _infer_prefix_tokens(n_tokens: int, default_prefix: int = 1) -> Tuple[int, int]:
    for p in (default_prefix, 1, 2, 0):
        n_patches = n_tokens - p
        if n_patches > 0:
            g = math.isqrt(n_patches)
            if g * g == n_patches:
                return p, g
    raise ValueError(f"Cannot infer square patch grid from token count {n_tokens}")


class LeGradExtractor:
    """
    Batched LeGrad matching utils/legrad_utils.py:
      patch_scores = mean_{l, h, q} ReLU(d score / d A^l_{h, q, patch_keys})
    averaged across selected blocks and bilinearly upsampled to sim_size x sim_size.
    Uses loop accumulation instead of stacking all [L, B, H, N, N] tensors at once.
    """

    def __init__(
        self,
        model: nn.Module,
        sim_size: int = 224,
        layer_spec: str = "all",
        query_mode: str = "mean",
        layer_norm: str = "final",
        mult_attn: bool = False,
    ) -> None:
        self.model = model
        self.sim_size = sim_size
        self.query_mode = query_mode
        self.layer_norm = layer_norm
        self.mult_attn = mult_attn

        self.blocks = model.blocks
        self.selected_layers = _parse_layer_spec(layer_spec, len(self.blocks))
        self.default_prefix = int(getattr(model, "num_prefix_tokens", 1))
        self._attn_maps: Dict[int, torch.Tensor] = {}
        self._hooks: List = []
        self._saved_fused_flags: List[Tuple[nn.Module, bool]] = []

        for l_idx in self.selected_layers:
            attn_mod = self.blocks[l_idx].attn
            if hasattr(attn_mod, "fused_attn"):
                self._saved_fused_flags.append((attn_mod, bool(attn_mod.fused_attn)))
                attn_mod.fused_attn = False

            def _make_hook(idx: int):
                def _hook(_mod: nn.Module, inp, _out) -> None:
                    self._attn_maps[idx] = inp[0]  # post-softmax (B, H, N_q, N_k)
                return _hook

            self._hooks.append(attn_mod.attn_drop.register_forward_hook(_make_hook(l_idx)))

    def compute(
        self,
        x: torch.Tensor,
        target_mode: str,
        gt_labels: torch.Tensor,
        override_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (maps [B, sim_size, sim_size], pred_classes [B])."""
        self._attn_maps.clear()
        x_in = x.detach().requires_grad_(True)
        logits = self.model(x_in)
        preds = logits.detach().argmax(dim=1)

        if target_mode == "gt":
            targets = gt_labels
        elif target_mode == "pred":
            targets = preds
        elif target_mode == "clean_pred":
            if override_targets is None:
                raise ValueError("override_targets required for target_mode='clean_pred'")
            targets = override_targets
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")

        attn_keys = [i for i in self.selected_layers if i in self._attn_maps]
        if not attn_keys:
            raise RuntimeError(
                "LeGrad hooks captured no attention tensors (check fused_attn / attn_drop)."
            )
        attn_tensors = [self._attn_maps[i] for i in attn_keys]

        scores = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        grads = torch.autograd.grad(scores.sum(), attn_tensors, retain_graph=False)

        agg_map: Optional[torch.Tensor] = None
        for attn, grad in zip(attn_tensors, grads):
            g_det = grad.detach()
            contrib = F.relu(g_det * attn.detach()) if self.mult_attn else F.relu(g_det)
            B, _H, N_k = contrib.shape[0], contrib.shape[1], contrib.shape[-1]
            prefix, grid = _infer_prefix_tokens(N_k, self.default_prefix)

            if self.query_mode == "mean":
                patch_scores = contrib[:, :, :, prefix:].mean(dim=(1, 2))
            elif self.query_mode == "cls":
                patch_scores = contrib[:, :, 0, prefix:].mean(dim=1)
            else:
                raise ValueError(f"Unknown query_mode: {self.query_mode}")

            l_map = patch_scores.view(B, 1, grid, grid)
            if self.layer_norm == "per_layer":
                l_map = _minmax_per_sample(l_map)
            agg_map = l_map if agg_map is None else (agg_map + l_map)

        self._attn_maps.clear()
        agg_map = agg_map / float(len(attn_tensors))

        if agg_map.shape[-2:] != (self.sim_size, self.sim_size):
            agg_map = F.interpolate(
                agg_map, size=(self.sim_size, self.sim_size), mode="bilinear", align_corners=False
            )
        return agg_map.squeeze(1), preds

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        for attn_mod, was_fused in self._saved_fused_flags:
            attn_mod.fused_attn = was_fused


# ---------------------------------------------------------------------------
# Similarity & summary helpers
# ---------------------------------------------------------------------------

def batch_cosine_and_pearson(
    map_r: torch.Tensor,
    map_d: torch.Tensor,
    minmax_before_sim: bool = True,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-image raw cosine similarity and mean-centered cosine similarity
    (Pearson r) between two (B, H, W) upsampled maps. Flat/zero maps yield NaN
    instead of silently polluting averages with 0.0.
    """
    a = map_r.detach().float()
    b = map_d.detach().float()
    if minmax_before_sim:
        a = _minmax_per_sample(a.unsqueeze(1), eps=eps).squeeze(1)
        b = _minmax_per_sample(b.unsqueeze(1), eps=eps).squeeze(1)

    a_flat = a.flatten(1)
    b_flat = b.flatten(1)

    a_norm = a_flat.norm(dim=1)
    b_norm = b_flat.norm(dim=1)
    zero_r = a_norm <= eps
    zero_d = b_norm <= eps
    valid_cos = ~(zero_r | zero_d)

    cos_val = (a_flat * b_flat).sum(dim=1) / (a_norm * b_norm).clamp_min(eps)
    cos_val = torch.where(valid_cos, cos_val, torch.full_like(cos_val, float("nan")))

    a_c = a_flat - a_flat.mean(dim=1, keepdim=True)
    b_c = b_flat - b_flat.mean(dim=1, keepdim=True)
    ac_norm = a_c.norm(dim=1)
    bc_norm = b_c.norm(dim=1)
    valid_p = (ac_norm > eps) & (bc_norm > eps)

    pearson_val = (a_c * b_c).sum(dim=1) / (ac_norm * bc_norm).clamp_min(eps)
    pearson_val = torch.where(valid_p, pearson_val, torch.full_like(pearson_val, float("nan")))

    return cos_val, pearson_val, zero_r, zero_d


def _safe_stat(arr: np.ndarray, fn) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(fn(finite))


def _summarize_shard(data: Dict[str, np.ndarray], meta: dict) -> dict:
    cos = data["cos_sim"].astype(np.float64)
    pea = data["pearson_r"].astype(np.float64)
    gt = data["gt"].astype(np.int64)
    rp = data["r_pred"].astype(np.int64)
    dp = data["d_pred"].astype(np.int64)
    zr = data["zero_r"].astype(bool)
    zd = data["zero_d"].astype(bool)

    r_ok = rp == gt
    d_ok = dp == gt
    both_ok = r_ok & d_ok
    both_bad = (~r_ok) & (~d_ok)
    same_pred = rp == dp
    diff_pred = ~same_pred

    return {
        "condition": meta["condition"],
        "corruption": meta["corruption"],
        "category": meta["category"],
        "level": meta["level"],
        "n_total": int(cos.size),
        "n_valid_cos": int(np.isfinite(cos).sum()),
        "n_zero_resnet": int(zr.sum()),
        "n_zero_deit": int(zd.sum()),
        "resnet_acc_pct": float(r_ok.mean() * 100.0),
        "deit_acc_pct": float(d_ok.mean() * 100.0),
        "cos_mean": _safe_stat(cos, np.mean),
        "cos_std": _safe_stat(cos, np.std),
        "cos_median": _safe_stat(cos, np.median),
        "cos_q25": _safe_stat(cos, lambda v: np.percentile(v, 25)),
        "cos_q75": _safe_stat(cos, lambda v: np.percentile(v, 75)),
        "pearson_mean": _safe_stat(pea, np.mean),
        "pearson_std": _safe_stat(pea, np.std),
        "pearson_median": _safe_stat(pea, np.median),
        "cos_both_correct": _safe_stat(cos[both_ok], np.mean),
        "cos_both_wrong": _safe_stat(cos[both_bad], np.mean),
        "cos_same_pred": _safe_stat(cos[same_pred], np.mean),
        "cos_diff_pred": _safe_stat(cos[diff_pred], np.mean),
        "pearson_both_correct": _safe_stat(pea[both_ok], np.mean),
        "pearson_both_wrong": _safe_stat(pea[both_bad], np.mean),
    }


def _save_sample_grid(
    out_path: str,
    img_tensor: torch.Tensor,
    map_r: torch.Tensor,
    map_d: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = torch.tensor(mean, dtype=img_tensor.dtype).view(-1, 1, 1)
    s = torch.tensor(std, dtype=img_tensor.dtype).view(-1, 1, 1)
    img_np = (img_tensor.cpu() * s + m).clamp(0.0, 1.0).permute(1, 2, 0).numpy()

    def _norm01(t: torch.Tensor) -> np.ndarray:
        arr = t.detach().cpu().float().numpy()
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo + 1e-8) if hi - lo > 1e-8 else np.zeros_like(arr)

    rn = _norm01(map_r)
    dn = _norm01(map_d)
    diff = rn - dn

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), facecolor="white")
    axes[0].imshow(img_np)
    axes[0].set_title("Input")
    axes[1].imshow(img_np)
    axes[1].imshow(rn, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("ResNet-18 Grad-CAM")
    axes[2].imshow(img_np)
    axes[2].imshow(dn, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title("DeiT-Tiny LeGrad")
    im = axes[3].imshow(diff, cmap="coolwarm", vmin=-1, vmax=1)
    axes[3].set_title("Grad-CAM − LeGrad")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _aggregate_rows(rows: List[dict]) -> List[dict]:
    """Append per-corruption means, category means, and mean_all_75 (excluding clean)."""
    summary_rows = list(rows)
    non_clean = [r for r in rows if r["corruption"] != "clean"]
    if not non_clean:
        return summary_rows

    avg_keys = [
        "resnet_acc_pct", "deit_acc_pct",
        "cos_mean", "cos_std", "cos_median", "cos_q25", "cos_q75",
        "pearson_mean", "pearson_std", "pearson_median",
        "cos_both_correct", "cos_both_wrong", "cos_same_pred", "cos_diff_pred",
        "pearson_both_correct", "pearson_both_wrong",
    ]

    def _mean_block(label: str, corr: str, cat: str, subset: List[dict]) -> dict:
        out = {
            "condition": label,
            "corruption": corr,
            "category": cat,
            "level": "-",
            "n_total": int(sum(r["n_total"] for r in subset)),
            "n_valid_cos": int(sum(r["n_valid_cos"] for r in subset)),
            "n_zero_resnet": int(sum(r["n_zero_resnet"] for r in subset)),
            "n_zero_deit": int(sum(r["n_zero_deit"] for r in subset)),
        }
        for k in avg_keys:
            vals = np.array([r[k] for r in subset], dtype=np.float64)
            out[k] = _safe_stat(vals, np.mean)
        return out

    seen_corrs = [c for c in CORRUPTION_CHOICES if any(r["corruption"] == c for r in non_clean)]
    for c in seen_corrs:
        sub = [r for r in non_clean if r["corruption"] == c]
        summary_rows.append(_mean_block(f"mean_{c}", f"mean_{c}", CORRUPTION_CATEGORIES[c], sub))

    for cat in ("noise", "blur", "weather", "digital"):
        sub = [r for r in non_clean if r["category"] == cat]
        if sub:
            summary_rows.append(_mean_block(f"mean_cat_{cat}", f"mean_cat_{cat}", cat, sub))

    summary_rows.append(_mean_block(f"mean_all_{len(non_clean)}", f"mean_all_{len(non_clean)}", "all", non_clean))
    return summary_rows


def _write_summary_files(out_dir: str, summary_rows: List[dict]) -> None:
    if not summary_rows:
        return
    csv_path = os.path.join(out_dir, "summary_similarity.csv")
    fieldnames = list(summary_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    txt_path = os.path.join(out_dir, "summary_similarity.txt")
    header = (
        f"{'condition':<26} {'cat':<8} {'lvl':>3} {'R18%':>6} {'DeiT%':>6} "
        f"{'cos_mean':>9} {'cos_med':>8} {'pear_r':>8} {'same_cos':>9} {'diff_cos':>9} {'zeroR/D':>9}"
    )
    lines = [header, "-" * len(header)]
    for r in summary_rows:
        lines.append(
            f"{r['condition']:<26} {r['category']:<8} {str(r['level']):>3} "
            f"{r['resnet_acc_pct']:6.2f} {r['deit_acc_pct']:6.2f} "
            f"{r['cos_mean']:9.4f} {r['cos_median']:8.4f} {r['pearson_mean']:8.4f} "
            f"{r['cos_same_pred']:9.4f} {r['cos_diff_pred']:9.4f} "
            f"{r['n_zero_resnet']:>4}/{r['n_zero_deit']:<4}"
        )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {csv_path}\nWrote {txt_path}")


def _stitch_npz_and_csv(
    out_dir: str,
    shard_paths: List[Tuple[dict, str]],
    sample_indices: np.ndarray,
    write_csv: bool,
) -> None:
    cond_names = np.array([m["condition"] for m, _ in shard_paths])
    corrs = np.array([m["corruption"] for m, _ in shard_paths])
    cats = np.array([m["category"] for m, _ in shard_paths])
    levels = np.array([str(m["level"]) for m, _ in shard_paths])

    cos_all, pea_all, rp_all, dp_all, zr_all, zd_all = [], [], [], [], [], []
    gt_ref: Optional[np.ndarray] = None
    for _, sp in shard_paths:
        z = np.load(sp)
        cos_all.append(z["cos_sim"].astype(np.float32))
        pea_all.append(z["pearson_r"].astype(np.float32))
        rp_all.append(z["r_pred"].astype(np.int16))
        dp_all.append(z["d_pred"].astype(np.int16))
        zr_all.append(z["zero_r"].astype(bool))
        zd_all.append(z["zero_d"].astype(bool))
        if gt_ref is None:
            gt_ref = z["gt"].astype(np.int16)

    npz_path = os.path.join(out_dir, "per_image_similarity.npz")
    np.savez_compressed(
        npz_path,
        conditions=cond_names,
        corruptions=corrs,
        categories=cats,
        levels=levels,
        sample_indices=sample_indices.astype(np.int32),
        gt=gt_ref,
        cos_sim=np.stack(cos_all, axis=0),
        pearson_r=np.stack(pea_all, axis=0),
        r_pred=np.stack(rp_all, axis=0),
        d_pred=np.stack(dp_all, axis=0),
        zero_r=np.stack(zr_all, axis=0),
        zero_d=np.stack(zd_all, axis=0),
    )
    print(f"Wrote combined per-image archive: {npz_path}  (shape={len(cond_names)} x {len(sample_indices)})")

    if write_csv:
        csv_path = os.path.join(out_dir, "per_image_similarity.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "condition", "corruption", "category", "level", "sample_idx",
                "gt", "resnet_pred", "deit_pred", "cos_sim", "pearson_r",
                "zero_resnet", "zero_deit",
            ])
            for ci, (meta, _) in enumerate(shard_paths):
                for pos in range(len(sample_indices)):
                    w.writerow([
                        meta["condition"], meta["corruption"], meta["category"], meta["level"],
                        int(sample_indices[pos]), int(gt_ref[pos]),
                        int(rp_all[ci][pos]), int(dp_all[ci][pos]),
                        f"{cos_all[ci][pos]:.6f}", f"{pea_all[ci][pos]:.6f}",
                        int(zr_all[ci][pos]), int(zd_all[ci][pos]),
                    ])
        print(f"Wrote flat per-image CSV: {csv_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare ResNet-18 Grad-CAM and DeiT-Tiny LeGrad via cosine similarity across all 75 corruptions."
    )
    p.add_argument("--resnet-ckpt", required=True, help="Path to ResNet-18 checkpoint (.pth)")
    p.add_argument("--deit-ckpt", required=True, help="Path to DeiT-Tiny checkpoint (.pth)")
    p.add_argument("--dataset", default="places365_small")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", default="./outputs/gradcam_vs_legrad")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--sim-size", type=int, default=224, help="Common spatial resolution for comparison (default: 224)")
    p.add_argument(
        "--target",
        choices=("pred", "predicted", "gt", "true", "clean_pred"),
        default="pred",
        help="Class logit to differentiate: 'pred'/'predicted' (matches utils/ default), 'gt'/'true', or 'clean_pred'.",
    )
    p.add_argument("--legrad-layers", default="all", help="Blocks for LeGrad: 'all', '6:12', '-1', or '8,9,10,11'")
    p.add_argument("--legrad-query-mode", choices=("mean", "cls"), default="mean")
    p.add_argument("--legrad-layer-norm", choices=("final", "per_layer"), default="final")
    p.add_argument("--legrad-mult-attn", action="store_true", help="Multiply ReLU(grad) by A (Attention Grad-CAM variant)")
    p.add_argument(
        "--no-minmax",
        action="store_true",
        help="Disable per-map [0,1] min-max norm before cosine similarity (on by default to match utils/*.py).",
    )
    p.add_argument("--corruptions", nargs="+", default=["all"], help="'all' or list of corruption names/aliases")
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--max-images", type=int, default=None, help="Optional stratified subset size for quick testing")
    p.add_argument("--sample-indices", nargs="*", type=int, default=[], help="Original val indices to export as PNG panels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Skip conditions that already have a saved shard in output-dir/shards")
    p.add_argument("--write-per-image-csv", action="store_true", help="Also write flat per_image_similarity.csv (large!)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target_mode = TARGET_ALIASES[args.target]
    minmax_before_sim = not args.no_minmax
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ResNet-18 sets REQUIRED_IMAGE_SIZE = None (flexible), DeiT-Tiny sets 224
    sz_r = get_model_required_size("resnet18")
    sz_d = get_model_required_size("deit_tiny")
    if sz_r is not None and sz_d is not None and sz_r != sz_d:
        raise ValueError(f"Input size mismatch: resnet18={sz_r}, deit_tiny={sz_d}")
    image_size = sz_d if sz_d is not None else (sz_r if sz_r is not None else 224)

    if len(args.corruptions) == 1 and args.corruptions[0].lower() == "all":
        corr_list = list(CORRUPTION_CHOICES)
    else:
        corr_list = [_resolve_corruption(c) for c in args.corruptions]

    os.makedirs(os.path.join(args.output_dir, "shards"), exist_ok=True)

    clean_cfg = load_dataset_config(args.dataset, args.data_root, image_size)
    num_classes = len(clean_cfg.classes)
    full_len = len(clean_cfg.test_dataset)

    if args.max_images is not None and args.max_images < full_len:
        sample_indices = np.linspace(0, full_len - 1, args.max_images, dtype=np.int64)
    else:
        sample_indices = np.arange(full_len, dtype=np.int64)
    sample_idx_set = set(int(i) for i in args.sample_indices)
    n_samples = len(sample_indices)

    print(f"Device: {device} | Image size: {image_size} | Sim grid: {args.sim_size}x{args.sim_size}")
    print(
        f"Samples: {n_samples} / {full_len} | Target: {target_mode} | "
        f"Min-max norm: {minmax_before_sim} | Corruptions: {len(corr_list)} x {len(args.levels)} levels"
    )

    resnet = _build_model("resnet18", num_classes, image_size, args.resnet_ckpt, device)
    deit = _build_model("deit_tiny", num_classes, image_size, args.deit_ckpt, device)
    gradcam = GradCAMExtractor(resnet, sim_size=args.sim_size)
    legrad = LeGradExtractor(
        deit,
        sim_size=args.sim_size,
        layer_spec=args.legrad_layers,
        query_mode=args.legrad_query_mode,
        layer_norm=args.legrad_layer_norm,
        mult_attn=args.legrad_mult_attn,
    )

    conditions: List[dict] = [
        {"condition": "clean", "corruption": "clean", "category": "clean", "level": "-"}
    ]
    for c in corr_list:
        for lvl in args.levels:
            conditions.append({
                "condition": f"{c}{lvl}",
                "corruption": c,
                "category": CORRUPTION_CATEGORIES[c],
                "level": int(lvl),
            })

    summary_rows: List[dict] = []
    shard_records: List[Tuple[dict, str]] = []
    clean_r_pred: Optional[torch.Tensor] = None
    clean_d_pred: Optional[torch.Tensor] = None

    run_cfg = vars(args).copy()
    run_cfg["resolved_target"] = target_mode
    run_cfg["minmax_before_sim"] = minmax_before_sim
    run_cfg["image_size"] = image_size
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2)

    try:
        for cond_idx, meta in enumerate(conditions):
            cond_name = meta["condition"]
            shard_path = os.path.join(args.output_dir, "shards", f"{cond_name}.npz")

            if args.resume and os.path.isfile(shard_path):
                z = np.load(shard_path)
                if len(z["cos_sim"]) == n_samples:
                    data = {k: z[k] for k in z.files}
                    if cond_name == "clean":
                        clean_r_pred = torch.from_numpy(data["r_pred"].astype(np.int64))
                        clean_d_pred = torch.from_numpy(data["d_pred"].astype(np.int64))
                    row = _summarize_shard(data, meta)
                    summary_rows.append(row)
                    shard_records.append((meta, shard_path))
                    print(
                        f"[{cond_idx + 1:2d}/{len(conditions)}] {cond_name:<24} (resumed) "
                        f"cos={row['cos_mean']:.4f}  r={row['pearson_mean']:.4f}"
                    )
                    continue

            t0 = time.time()
            if cond_name == "clean":
                ds = clean_cfg.test_dataset
            else:
                cfg = load_dataset_config(
                    args.dataset, args.data_root, image_size,
                    corruption=meta["corruption"], level=meta["level"],
                )
                ds = cfg.test_dataset

            if len(ds) != full_len:
                raise RuntimeError(f"Dataset size mismatch on {cond_name}: {len(ds)} vs {full_len}")
            eval_ds = Subset(ds, sample_indices.tolist()) if n_samples < full_len else ds

            cond_seed = args.seed + cond_idx * 1000
            torch.manual_seed(cond_seed)
            loader = DataLoader(
                eval_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                worker_init_fn=_seed_worker,
                generator=torch.Generator().manual_seed(cond_seed),
            )

            cos_buf = np.empty(n_samples, dtype=np.float32)
            pea_buf = np.empty(n_samples, dtype=np.float32)
            gt_buf = np.empty(n_samples, dtype=np.int16)
            rp_buf = np.empty(n_samples, dtype=np.int16)
            dp_buf = np.empty(n_samples, dtype=np.int16)
            zr_buf = np.empty(n_samples, dtype=bool)
            zd_buf = np.empty(n_samples, dtype=bool)

            pos = 0
            for x, y in loader:
                bsz = x.size(0)
                x = x.to(device, non_blocking=True)
                y_dev = y.to(device, non_blocking=True)

                r_override = (
                    clean_r_pred[pos : pos + bsz].to(device)
                    if (target_mode == "clean_pred" and cond_name != "clean")
                    else None
                )
                d_override = (
                    clean_d_pred[pos : pos + bsz].to(device)
                    if (target_mode == "clean_pred" and cond_name != "clean")
                    else None
                )
                t_mode = "pred" if (target_mode == "clean_pred" and cond_name == "clean") else target_mode

                map_r, r_pred = gradcam.compute(x, t_mode, y_dev, override_targets=r_override)
                map_d, d_pred = legrad.compute(x, t_mode, y_dev, override_targets=d_override)

                cos_v, pea_v, zr, zd = batch_cosine_and_pearson(
                    map_r, map_d, minmax_before_sim=minmax_before_sim
                )

                cos_buf[pos : pos + bsz] = cos_v.cpu().numpy()
                pea_buf[pos : pos + bsz] = pea_v.cpu().numpy()
                gt_buf[pos : pos + bsz] = y.numpy().astype(np.int16)
                rp_buf[pos : pos + bsz] = r_pred.cpu().numpy().astype(np.int16)
                dp_buf[pos : pos + bsz] = d_pred.cpu().numpy().astype(np.int16)
                zr_buf[pos : pos + bsz] = zr.cpu().numpy()
                zd_buf[pos : pos + bsz] = zd.cpu().numpy()

                if sample_idx_set:
                    for b in range(bsz):
                        orig_idx = int(sample_indices[pos + b])
                        if orig_idx in sample_idx_set:
                            out_png = os.path.join(
                                args.output_dir, "sample_grids", f"idx_{orig_idx}", f"{cond_name}.png"
                            )
                            _save_sample_grid(
                                out_png,
                                x[b].detach(),
                                map_r[b],
                                map_d[b],
                                clean_cfg.mean,
                                clean_cfg.std,
                                (
                                    f"{cond_name} | idx={orig_idx} | gt={int(gt_buf[pos + b])} "
                                    f"R18={int(rp_buf[pos + b])} DeiT={int(dp_buf[pos + b])} | "
                                    f"cos={cos_buf[pos + b]:.3f}  r={pea_buf[pos + b]:.3f}"
                                ),
                            )

                pos += bsz

            if cond_name == "clean":
                clean_r_pred = torch.from_numpy(rp_buf.astype(np.int64))
                clean_d_pred = torch.from_numpy(dp_buf.astype(np.int64))

            shard_data = {
                "cos_sim": cos_buf,
                "pearson_r": pea_buf,
                "gt": gt_buf,
                "r_pred": rp_buf,
                "d_pred": dp_buf,
                "zero_r": zr_buf,
                "zero_d": zd_buf,
            }
            np.savez_compressed(shard_path, **shard_data)
            row = _summarize_shard(shard_data, meta)
            summary_rows.append(row)
            shard_records.append((meta, shard_path))

            dt = time.time() - t0
            print(
                f"[{cond_idx + 1:2d}/{len(conditions)}] {cond_name:<24} "
                f"R18={row['resnet_acc_pct']:5.2f}% DeiT={row['deit_acc_pct']:5.2f}% "
                f"cos={row['cos_mean']:.4f}  r={row['pearson_mean']:.4f}  "
                f"zero(R/D)={row['n_zero_resnet']}/{row['n_zero_deit']}  ({dt:.1f}s)"
            )
    finally:
        gradcam.close()
        legrad.close()

    all_rows = _aggregate_rows(summary_rows)
    _write_summary_files(args.output_dir, all_rows)
    _stitch_npz_and_csv(args.output_dir, shard_records, sample_indices, write_csv=args.write_per_image_csv)


if __name__ == "__main__":
    main()