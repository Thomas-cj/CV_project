#!/usr/bin/env python3
"""
Fast RTX 5080-optimized comparison of ResNet-18 Grad-CAM
(utils/gradcam_utils.py math) and DeiT-Tiny LeGrad (utils/legrad_utils.py math)
using cosine similarity and mean-centered Pearson r across the clean validation
set and all 75 ImageNet-C pairings.

Key optimizations (mathematically equivalent to the original script):
  1. BF16 autocast + TF32 + cuDNN benchmark (with --precision fp32 option).
  2. Closed-form ResNet-18 Grad-CAM (zero backward pass; falls back to autograd
     automatically if model.fc is not a plain Linear layer after GAP).
  3. Streaming LeGrad backward hook (aggregates & frees each block's attention
     gradient immediately instead of holding all 12 [B, H, N, N] grads at once,
     and skips patch_embed + blocks before the first selected LeGrad layer).
  4. Exact float64 Gram-matrix bilinear similarity at native 7x7 / 14x14 sizes
     (avoids allocating 224x224 tensors on every batch; optional --exact-224-sim).
  5. GPU-resident condition buffers (one D2H transfer per condition instead of
     7 blocking syncs per batch) + CUDA-event vs. DataLoader-wait profiling.
  6. Optional --corruption-max-images to keep all 36,500 clean images while
     stratifying the 75 corruptions.

Saves resumable per-condition .npz shards, stitches per_image_similarity.npz,
and writes summary_similarity.{csv,txt}.

Usage:
  # 1. Fast smoke test + automatic math equivalence check vs. original formula
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --max-images 200 \
    --corruptions gaussian_noise brightness \
    --levels 1 5 \
    --sample-indices 0 500 1000 \
    --verify

  # 2. Full run on RTX 5080 (all 36,500 images x 76 conditions)
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/gradcam_vs_legrad_pred \
    --batch-size 128 \
    --num-workers 8 \
    --target pred \
    --verify \
    --resume

  # 3. Full clean (36,500) + stratified corruptions (10/class = 3,650)
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/gradcam_vs_legrad_pred_strat \
    --batch-size 128 \
    --num-workers 8 \
    --corruption-max-images 3650 \
    --target pred \
    --resume

  # 4. Same run explaining the ground-truth label for both models
  python compare_gradcam_legrad.py \
    --resnet-ckpt ./outputs/resnet18_places365_small/resnet18_places365_small_finetuned.pth \
    --deit-ckpt   ./outputs/deit_tiny_places365_small/deit_tiny_places365_small_finetuned.pth \
    --data-root ./data \
    --output-dir ./outputs/gradcam_vs_legrad_gt \
    --batch-size 128 \
    --num-workers 8 \
    --target gt \
    --resume
"""

import argparse
import contextlib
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


# ---------------------------------------------------------------------------
# Environment / precision helpers
# ---------------------------------------------------------------------------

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


def _configure_device(precision: str) -> Tuple[torch.device, Optional[torch.dtype], str]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        if precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            return device, None, "fp32"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if precision == "auto":
            if torch.cuda.is_bf16_supported():
                return device, torch.bfloat16, "bf16"
            return device, torch.float16, "fp16"
        if precision == "bf16":
            return device, torch.bfloat16, "bf16"
        if precision == "fp16":
            return device, torch.float16, "fp16"
        raise ValueError(f"Unsupported precision: {precision}")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        if precision in ("auto", "fp16"):
            return device, torch.float16, "fp16"
        if precision == "bf16":
            return device, torch.bfloat16, "bf16"
        return device, None, "fp32"

    if precision != "fp32" and precision != "auto":
        print(f"Note: CPU selected; using fp32 instead of '{precision}'.")
    return torch.device("cpu"), None, "fp32"


def _amp_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def _set_eval_activation_grads_only(model: nn.Module) -> None:
    """
    Freeze parameter gradients so autograd skips unused weight-gradient GEMMs.
    Passing inputs/tokens with requires_grad=True keeps activation/attention grads exact.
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


def _select_targets(
    preds: torch.Tensor,
    target_mode: str,
    gt_labels: torch.Tensor,
    override_targets: Optional[torch.Tensor],
) -> torch.Tensor:
    if target_mode == "gt":
        return gt_labels
    if target_mode == "pred":
        return preds
    if target_mode == "clean_pred":
        if override_targets is None:
            raise ValueError("override_targets required for target_mode='clean_pred'")
        return override_targets
    raise ValueError(f"Unknown target_mode: {target_mode}")


# ---------------------------------------------------------------------------
# Grad-CAM: exact closed-form (zero backward) + autograd reference fallback
# ---------------------------------------------------------------------------

def _can_use_fast_gradcam(model: nn.Module) -> bool:
    return (
        hasattr(model, "layer4")
        and isinstance(getattr(model, "fc", None), nn.Linear)
        and isinstance(getattr(model, "avgpool", None), nn.AdaptiveAvgPool2d)
    )


class FastGradCAMExtractor:
    """
    Exact zero-backward Grad-CAM for ResNet-18 (layer4[-1] -> GAP -> Linear).
    In eval() mode, d(score_k) / d(feat_{c,h,w}) = fc.weight[k, c] / (H * W).
    Returns native (B, H, W) maps (7x7 for 224x224 inputs).
    """

    def __init__(self, model: nn.Module) -> None:
        if not _can_use_fast_gradcam(model):
            raise TypeError("FastGradCAMExtractor requires ResNet with layer4, AdaptiveAvgPool2d, and Linear fc.")
        self.model = model
        self.fc_weight = model.fc.weight.detach().float().contiguous()
        self.target_layer = model.layer4[-1]
        self.enabled = True
        self._feat: Optional[torch.Tensor] = None
        self._hook = self.target_layer.register_forward_hook(self._save_feat)

    def _save_feat(self, _mod: nn.Module, _inp, out: torch.Tensor) -> None:
        if self.enabled:
            self._feat = out

    @torch.no_grad()
    def compute(
        self,
        x: torch.Tensor,
        target_mode: str,
        gt_labels: torch.Tensor,
        override_targets: Optional[torch.Tensor] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._feat = None
        with _amp_ctx(x.device, amp_dtype):
            logits = self.model(x)
        preds = logits.argmax(dim=1)
        targets = _select_targets(preds, target_mode, gt_labels, override_targets)

        feat = self._feat
        self._feat = None
        if feat is None or feat.ndim != 4:
            raise RuntimeError("FastGradCAM hook did not capture a 4D feature tensor.")

        w = self.fc_weight[targets]  # (B, C) float32
        feat_f = feat.float()
        B, C, H, W = feat_f.shape
        if w.shape[1] != C:
            raise RuntimeError(f"Channel mismatch between fc.weight ({w.shape[1]}) and layer4[-1] ({C}).")

        cam = torch.bmm(w.unsqueeze(1), feat_f.reshape(B, C, H * W)).view(B, H, W)
        cam = F.relu_(cam) * (1.0 / float(H * W))
        return cam, preds

    def close(self) -> None:
        self._hook.remove()


class ReferenceGradCAMExtractor:
    """Original autograd.grad Grad-CAM on model.layer4[-1] (used for fallback & --verify)."""

    def __init__(self, model: nn.Module, sim_size: Optional[int] = None) -> None:
        self.model = model
        self.sim_size = sim_size
        self.target_layer = model.layer4[-1]
        self.enabled = True
        self._feat: Optional[torch.Tensor] = None
        self._hook = self.target_layer.register_forward_hook(self._save_feat)

    def _save_feat(self, _mod: nn.Module, _inp, out: torch.Tensor) -> None:
        if self.enabled:
            self._feat = out

    def compute(
        self,
        x: torch.Tensor,
        target_mode: str,
        gt_labels: torch.Tensor,
        override_targets: Optional[torch.Tensor] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._feat = None
        x_in = x.detach().requires_grad_(True)
        with _amp_ctx(x.device, amp_dtype):
            logits = self.model(x_in)
        preds = logits.detach().argmax(dim=1)
        targets = _select_targets(preds, target_mode, gt_labels, override_targets)

        feat = self._feat
        self._feat = None
        if feat is None or not feat.requires_grad:
            raise RuntimeError("Grad-CAM hook did not capture a differentiable feature tensor.")

        scores = logits.float().gather(1, targets.unsqueeze(1)).squeeze(1)
        grad = torch.autograd.grad(scores.sum(), feat, retain_graph=False)[0].detach().float()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feat.detach().float()).sum(dim=1, keepdim=True))

        if self.sim_size is not None and cam.shape[-2:] != (self.sim_size, self.sim_size):
            cam = F.interpolate(
                cam, size=(self.sim_size, self.sim_size), mode="bilinear", align_corners=False
            )
        return cam.squeeze(1), preds

    def close(self) -> None:
        self._hook.remove()


# ---------------------------------------------------------------------------
# LeGrad: streaming backward-hook accumulation + reference for --verify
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


class FastLeGradExtractor:
    """
    Exact streaming LeGrad matching utils/legrad_utils.py:
      patch_scores = mean_{l, h, q} ReLU(d score / d A^l_{h, q, patch_keys})
    Accumulates and frees each block's attention gradient immediately inside
    backward(), and runs patch_embed + blocks before the first selected layer
    under torch.no_grad(). Returns native (B, grid, grid) maps (14x14 for ViT-16).
    """

    def __init__(
        self,
        model: nn.Module,
        layer_spec: str = "all",
        query_mode: str = "mean",
        layer_norm: str = "final",
        mult_attn: bool = False,
    ) -> None:
        self.model = model
        self.query_mode = query_mode
        self.layer_norm = layer_norm
        self.mult_attn = mult_attn
        self.enabled = True

        self.blocks = model.blocks
        self.selected_layers = _parse_layer_spec(layer_spec, len(self.blocks))
        self.first_layer = self.selected_layers[0]
        self.default_prefix = int(getattr(model, "num_prefix_tokens", 1))
        self._can_skip_patch = (
            isinstance(self.blocks, (nn.Sequential, nn.ModuleList))
            and all(hasattr(model, a) for a in ("patch_embed", "_pos_embed", "blocks", "norm", "forward_head"))
        )

        self._agg: Optional[torch.Tensor] = None
        self._count = 0
        self._hooks: List = []
        self._bwd_handles: List = []
        self._saved_fused_flags: List[Tuple[nn.Module, bool]] = []

        for l_idx in self.selected_layers:
            attn_mod = self.blocks[l_idx].attn
            if hasattr(attn_mod, "fused_attn"):
                self._saved_fused_flags.append((attn_mod, bool(attn_mod.fused_attn)))
                attn_mod.fused_attn = False
            self._hooks.append(attn_mod.attn_drop.register_forward_hook(self._make_fwd_hook()))

    def _make_fwd_hook(self):
        def _fwd(_mod: nn.Module, inp, _out) -> None:
            if not self.enabled:
                return
            attn = inp[0]
            if not attn.requires_grad:
                return
            attn_ref = [attn.detach()] if self.mult_attn else None

            def _bwd(grad: torch.Tensor) -> None:
                if attn_ref is not None:
                    contrib = F.relu(grad.detach() * attn_ref[0])
                    attn_ref[0] = None
                else:
                    contrib = F.relu(grad.detach())

                B, _, N_k = contrib.shape[0], contrib.shape[1], contrib.shape[-1]
                prefix, grid = _infer_prefix_tokens(N_k, self.default_prefix)

                if self.query_mode == "mean":
                    patch_scores = contrib[:, :, :, prefix:].mean(dim=(1, 2), dtype=torch.float32)
                elif self.query_mode == "cls":
                    patch_scores = contrib[:, :, 0, prefix:].mean(dim=1, dtype=torch.float32)
                else:
                    raise ValueError(f"Unknown query_mode: {self.query_mode}")

                l_map = patch_scores.view(B, 1, grid, grid)
                if self.layer_norm == "per_layer":
                    l_map = _minmax_per_sample(l_map)
                self._agg = l_map if self._agg is None else (self._agg + l_map)
                self._count += 1

            self._bwd_handles.append(attn.register_hook(_bwd))

        return _fwd

    def compute(
        self,
        x: torch.Tensor,
        target_mode: str,
        gt_labels: torch.Tensor,
        override_targets: Optional[torch.Tensor] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._agg = None
        self._count = 0
        self._bwd_handles.clear()

        try:
            if self._can_skip_patch:
                with torch.no_grad(), _amp_ctx(x.device, amp_dtype):
                    tokens = self.model._pos_embed(self.model.patch_embed(x))
                    if hasattr(self.model, "patch_drop"):
                        tokens = self.model.patch_drop(tokens)
                    if hasattr(self.model, "norm_pre"):
                        tokens = self.model.norm_pre(tokens)
                    for l_idx in range(self.first_layer):
                        tokens = self.blocks[l_idx](tokens)
                tokens = tokens.detach().requires_grad_(True)
                with _amp_ctx(x.device, amp_dtype):
                    for l_idx in range(self.first_layer, len(self.blocks)):
                        tokens = self.blocks[l_idx](tokens)
                    logits = self.model.forward_head(self.model.norm(tokens))
            else:
                x_in = x.detach().requires_grad_(True)
                with _amp_ctx(x.device, amp_dtype):
                    logits = self.model(x_in)

            preds = logits.detach().argmax(dim=1)
            targets = _select_targets(preds, target_mode, gt_labels, override_targets)

            logits.float().gather(1, targets.unsqueeze(1)).sum().backward()

            if self._count == 0 or self._agg is None:
                raise RuntimeError(
                    "LeGrad hooks captured no attention gradients (check fused_attn / attn_drop)."
                )
            out = (self._agg / float(self._count)).squeeze(1)
            return out, preds
        finally:
            for h in self._bwd_handles:
                h.remove()
            self._bwd_handles.clear()
            self._agg = None
            self._count = 0

    def close(self) -> None:
        for h in self._bwd_handles:
            h.remove()
        self._bwd_handles.clear()
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for attn_mod, was_fused in self._saved_fused_flags:
            attn_mod.fused_attn = was_fused
        self._saved_fused_flags.clear()


def _compute_reference_legrad(
    model: nn.Module,
    x: torch.Tensor,
    target_mode: str,
    gt_labels: torch.Tensor,
    override_targets: Optional[torch.Tensor],
    selected_layers: List[int],
    query_mode: str,
    layer_norm: str,
    mult_attn: bool,
    sim_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Original autograd.grad LeGrad in fp32 (called only during --verify)."""
    default_prefix = int(getattr(model, "num_prefix_tokens", 1))
    attn_maps: Dict[int, torch.Tensor] = {}
    hooks = []
    try:
        for l_idx in selected_layers:
            def _make_hook(idx: int):
                def _hook(_mod: nn.Module, inp, _out) -> None:
                    attn_maps[idx] = inp[0]
                return _hook
            hooks.append(model.blocks[l_idx].attn.attn_drop.register_forward_hook(_make_hook(l_idx)))

        x_in = x.detach().requires_grad_(True)
        logits = model(x_in)
        preds = logits.detach().argmax(dim=1)
        targets = _select_targets(preds, target_mode, gt_labels, override_targets)

        attn_keys = [i for i in selected_layers if i in attn_maps]
        attn_tensors = [attn_maps[i] for i in attn_keys]
        scores = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        grads = torch.autograd.grad(scores.sum(), attn_tensors, retain_graph=False)

        agg_map: Optional[torch.Tensor] = None
        for attn, grad in zip(attn_tensors, grads):
            g_det = grad.detach()
            contrib = F.relu(g_det * attn.detach()) if mult_attn else F.relu(g_det)
            B, _, N_k = contrib.shape[0], contrib.shape[1], contrib.shape[-1]
            prefix, grid = _infer_prefix_tokens(N_k, default_prefix)
            if query_mode == "mean":
                patch_scores = contrib[:, :, :, prefix:].mean(dim=(1, 2))
            else:
                patch_scores = contrib[:, :, 0, prefix:].mean(dim=1)
            l_map = patch_scores.view(B, 1, grid, grid)
            if layer_norm == "per_layer":
                l_map = _minmax_per_sample(l_map)
            agg_map = l_map if agg_map is None else (agg_map + l_map)
        agg_map = agg_map / float(len(attn_tensors))
        if agg_map.shape[-2:] != (sim_size, sim_size):
            agg_map = F.interpolate(
                agg_map, size=(sim_size, sim_size), mode="bilinear", align_corners=False
            )
        return agg_map.squeeze(1), preds
    finally:
        for h in hooks:
            h.remove()


# ---------------------------------------------------------------------------
# Similarity (exact Gram-matrix bilinear vs. literal 224x224 reference)
# ---------------------------------------------------------------------------

class GramSimilarity:
    """
    Computes exact bilinear-upsampled cosine similarity and mean-centered
    Pearson r directly from native (r_size x r_size) and (d_size x d_size) maps
    via precomputed Gram matrices:
        Ur^T Ur,  Ud^T Ud,  Ur^T Ud   (and centered counterparts).
    Uses float64 on CUDA (RTX 5080) to eliminate catastrophic cancellation.
    """

    def __init__(
        self, r_size: int, d_size: int, sim_size: int, device: torch.device, eps: float = 1e-8
    ) -> None:
        self.eps = eps
        self.r_size = r_size
        self.d_size = d_size
        self.sim_size = sim_size
        self.dtype = torch.float64 if device.type == "cuda" else torch.float32
        n_pix = float(sim_size * sim_size)

        def _up_mat(in_s: int) -> torch.Tensor:
            eye = torch.eye(in_s * in_s, dtype=torch.float64).view(in_s * in_s, 1, in_s, in_s)
            up = F.interpolate(eye, size=(sim_size, sim_size), mode="bilinear", align_corners=False)
            return up.view(in_s * in_s, sim_size * sim_size).T  # (sim^2, in_s^2)

        Ur = _up_mat(r_size)
        Ud = _up_mat(d_size)
        mr = Ur.mean(dim=0)
        md = Ud.mean(dim=0)
        Grr = Ur.T @ Ur
        Gdd = Ud.T @ Ud
        Grd = Ur.T @ Ud

        # Subtract means in float64 before moving to device
        self.Grr = Grr.to(device=device, dtype=self.dtype)
        self.Gdd = Gdd.to(device=device, dtype=self.dtype)
        self.Grd = Grd.to(device=device, dtype=self.dtype)
        self.Crr = (Grr - n_pix * torch.outer(mr, mr)).to(device=device, dtype=self.dtype)
        self.Cdd = (Gdd - n_pix * torch.outer(md, md)).to(device=device, dtype=self.dtype)
        self.Crd = (Grd - n_pix * torch.outer(mr, md)).to(device=device, dtype=self.dtype)

    @torch.no_grad()
    def __call__(
        self, map_r: torch.Tensor, map_d: torch.Tensor, minmax_before_sim: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = map_r.detach().to(dtype=self.dtype)
        v = map_d.detach().to(dtype=self.dtype)
        if minmax_before_sim:
            u = _minmax_per_sample(u.unsqueeze(1), eps=self.eps).squeeze(1)
            v = _minmax_per_sample(v.unsqueeze(1), eps=self.eps).squeeze(1)

        u_flat = u.flatten(1)
        v_flat = v.flatten(1)
        u_span = u_flat.amax(dim=1) - u_flat.amin(dim=1)
        v_span = v_flat.amax(dim=1) - v_flat.amin(dim=1)

        nr = ((u_flat @ self.Grr) * u_flat).sum(dim=1).clamp_min(0.0).sqrt()
        nd = ((v_flat @ self.Gdd) * v_flat).sum(dim=1).clamp_min(0.0).sqrt()
        zero_r = nr <= self.eps
        zero_d = nd <= self.eps
        valid_cos = ~(zero_r | zero_d)

        cos_val = ((u_flat @ self.Grd) * v_flat).sum(dim=1) / (nr * nd).clamp_min(self.eps)
        cos_val = torch.where(valid_cos, cos_val, torch.full_like(cos_val, float("nan")))

        vr = ((u_flat @ self.Crr) * u_flat).sum(dim=1).clamp_min(0.0).sqrt()
        vd = ((v_flat @ self.Cdd) * v_flat).sum(dim=1).clamp_min(0.0).sqrt()
        valid_p = (u_span > self.eps) & (v_span > self.eps) & (vr > self.eps) & (vd > self.eps)

        pearson_val = ((u_flat @ self.Crd) * v_flat).sum(dim=1) / (vr * vd).clamp_min(self.eps)
        pearson_val = torch.where(valid_p, pearson_val, torch.full_like(pearson_val, float("nan")))

        return cos_val.float(), pearson_val.float(), zero_r, zero_d


def reference_cosine_and_pearson(
    map_r: torch.Tensor,
    map_d: torch.Tensor,
    sim_size: int,
    minmax_before_sim: bool = True,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Literal upsampled 224x224 cosine similarity and Pearson r (used by --exact-224-sim & --verify)."""
    a = map_r.detach().float()
    b = map_d.detach().float()
    if a.shape[-2:] != (sim_size, sim_size):
        a = F.interpolate(
            a.unsqueeze(1), size=(sim_size, sim_size), mode="bilinear", align_corners=False
        ).squeeze(1)
    if b.shape[-2:] != (sim_size, sim_size):
        b = F.interpolate(
            b.unsqueeze(1), size=(sim_size, sim_size), mode="bilinear", align_corners=False
        ).squeeze(1)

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


def _run_self_verify(
    x: torch.Tensor,
    y_dev: torch.Tensor,
    target_mode: str,
    resnet: nn.Module,
    deit: nn.Module,
    gradcam,
    legrad: FastLeGradExtractor,
    fast_map_r: torch.Tensor,
    fast_r_pred: torch.Tensor,
    fast_map_d: torch.Tensor,
    fast_d_pred: torch.Tensor,
    fast_cos: torch.Tensor,
    fast_pea: torch.Tensor,
    fast_zr: torch.Tensor,
    fast_zd: torch.Tensor,
    args: argparse.Namespace,
    minmax_before_sim: bool,
    precision_name: str,
) -> None:
    """Compare fast path against original fp32 autograd + 224x224 similarity on batch 0."""
    gradcam.enabled = False
    legrad.enabled = False
    ref_gc = ReferenceGradCAMExtractor(resnet, sim_size=args.sim_size)
    try:
        ref_map_r, ref_r_pred = ref_gc.compute(x.float(), target_mode, y_dev, override_targets=None, amp_dtype=None)
        ref_map_d, ref_d_pred = _compute_reference_legrad(
            deit,
            x.float(),
            target_mode,
            y_dev,
            override_targets=None,
            selected_layers=legrad.selected_layers,
            query_mode=args.legrad_query_mode,
            layer_norm=args.legrad_layer_norm,
            mult_attn=args.legrad_mult_attn,
            sim_size=args.sim_size,
        )
        ref_cos, ref_pea, ref_zr, ref_zd = reference_cosine_and_pearson(
            ref_map_r, ref_map_d, args.sim_size, minmax_before_sim=minmax_before_sim
        )
    finally:
        ref_gc.close()
        gradcam.enabled = True
        legrad.enabled = True

    def _diff_stats(a_t: torch.Tensor, b_t: torch.Tensor) -> str:
        a = a_t.detach().cpu().numpy()
        b = b_t.detach().cpu().numpy()
        both = np.isfinite(a) & np.isfinite(b)
        mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
        if not both.any():
            return f"n_finite=0, finite_mismatch={mismatch}"
        d = np.abs(a[both] - b[both])
        return f"max_abs={d.max():.2e}, mean_abs={d.mean():.2e}, finite_mismatch={mismatch}"

    r_match = int((fast_r_pred == ref_r_pred).sum().item())
    d_match = int((fast_d_pred == ref_d_pred).sum().item())
    zr_diff = int((fast_zr != ref_zr).sum().item())
    zd_diff = int((fast_zd != ref_zd).sum().item())
    bsz = x.size(0)
    print(
        f"[verify vs fp32 ref | fast={precision_name}] "
        f"pred match: R18={r_match}/{bsz}, DeiT={d_match}/{bsz} | "
        f"zero mismatches: R={zr_diff}, D={zd_diff}"
    )
    print(f"  cos_sim:   {_diff_stats(fast_cos, ref_cos)}")
    print(f"  pearson_r: {_diff_stats(fast_pea, ref_pea)}")


# ---------------------------------------------------------------------------
# Summary & artifact helpers
# ---------------------------------------------------------------------------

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

    m = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
    img_np = (img_tensor.detach().cpu().float() * s + m).clamp(0.0, 1.0).permute(1, 2, 0).numpy()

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
        f"{'condition':<26} {'cat':<8} {'lvl':>3} {'n':>6} {'R18%':>6} {'DeiT%':>6} "
        f"{'cos_mean':>9} {'cos_med':>8} {'pear_r':>8} {'same_cos':>9} {'diff_cos':>9} {'zeroR/D':>9}"
    )
    lines = [header, "-" * len(header)]
    for r in summary_rows:
        lines.append(
            f"{r['condition']:<26} {r['category']:<8} {str(r['level']):>3} {r['n_total']:>6} "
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
    corr_sample_indices: np.ndarray,
    corr_pos: np.ndarray,
    n_clean: int,
    write_csv: bool,
) -> None:
    cond_names = np.array([m["condition"] for m, _ in shard_paths])
    corrs = np.array([m["corruption"] for m, _ in shard_paths])
    cats = np.array([m["category"] for m, _ in shard_paths])
    levels = np.array([str(m["level"]) for m, _ in shard_paths])
    n_corr = len(corr_sample_indices)
    slice_clean = n_corr < n_clean

    cos_all, pea_all, rp_all, dp_all, zr_all, zd_all = [], [], [], [], [], []
    gt_ref: Optional[np.ndarray] = None
    for meta, sp in shard_paths:
        with np.load(sp) as z:
            take = corr_pos if (meta["condition"] == "clean" and slice_clean) else slice(None)
            cos_all.append(z["cos_sim"][take].astype(np.float32))
            pea_all.append(z["pearson_r"][take].astype(np.float32))
            rp_all.append(z["r_pred"][take].astype(np.int16))
            dp_all.append(z["d_pred"][take].astype(np.int16))
            zr_all.append(z["zero_r"][take].astype(bool))
            zd_all.append(z["zero_d"][take].astype(bool))
            if gt_ref is None:
                gt_ref = z["gt"][take].astype(np.int16)

    assert gt_ref is not None
    npz_path = os.path.join(out_dir, "per_image_similarity.npz")
    np.savez_compressed(
        npz_path,
        conditions=cond_names,
        corruptions=corrs,
        categories=cats,
        levels=levels,
        sample_indices=corr_sample_indices.astype(np.int32),
        gt=gt_ref,
        cos_sim=np.stack(cos_all, axis=0),
        pearson_r=np.stack(pea_all, axis=0),
        r_pred=np.stack(rp_all, axis=0),
        d_pred=np.stack(dp_all, axis=0),
        zero_r=np.stack(zr_all, axis=0),
        zero_d=np.stack(zd_all, axis=0),
    )
    print(f"Wrote combined per-image archive: {npz_path}  (shape={len(cond_names)} x {n_corr})")
    if slice_clean:
        print(
            f"Note: clean shard retains all {n_clean} images at "
            f"{os.path.join(out_dir, 'shards', 'clean.npz')}; stitched archive slices clean to {n_corr}."
        )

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
                for pos in range(n_corr):
                    w.writerow([
                        meta["condition"], meta["corruption"], meta["category"], meta["level"],
                        int(corr_sample_indices[pos]), int(gt_ref[pos]),
                        int(rp_all[ci][pos]), int(dp_all[ci][pos]),
                        f"{cos_all[ci][pos]:.6f}", f"{pea_all[ci][pos]:.6f}",
                        int(zr_all[ci][pos]), int(zd_all[ci][pos]),
                    ])
        print(f"Wrote flat per-image CSV: {csv_path}")


# ---------------------------------------------------------------------------
# CLI & main loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast comparison of ResNet-18 Grad-CAM and DeiT-Tiny LeGrad across all 75 corruptions."
    )
    p.add_argument("--resnet-ckpt", required=True, help="Path to ResNet-18 checkpoint (.pth)")
    p.add_argument("--deit-ckpt", required=True, help="Path to DeiT-Tiny checkpoint (.pth)")
    p.add_argument("--dataset", default="places365_small")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", default="./outputs/gradcam_vs_legrad")
    p.add_argument("--batch-size", type=int, default=128, help="Batch size (128-256 fits easily on an RTX 5080)")
    p.add_argument("--num-workers", type=int, default=8, help="DataLoader workers (match CPU cores for corruptions)")
    p.add_argument("--prefetch-factor", type=int, default=4, help="Batches prefetched per worker when num-workers > 0")
    p.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Compute precision ('auto' picks bf16 on RTX 5080; 'fp32' disables autocast and TF32).",
    )
    p.add_argument("--sim-size", type=int, default=224, help="Common spatial resolution for comparison (default: 224)")
    p.add_argument(
        "--exact-224-sim",
        action="store_true",
        help="Force literal 224x224 bilinear upsampling instead of exact Gram-matrix similarity.",
    )
    p.add_argument(
        "--target",
        choices=("pred", "predicted", "gt", "true", "clean_pred"),
        default="pred",
        help="Class logit to differentiate: 'pred'/'predicted', 'gt'/'true', or 'clean_pred'.",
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
    p.add_argument("--max-images", type=int, default=None, help="Optional stratified subset size for ALL conditions")
    p.add_argument(
        "--corruption-max-images",
        type=int,
        default=None,
        help="Optional stratified subset size for corruptions only (keeps full clean shard for exact class plots).",
    )
    p.add_argument("--sample-indices", nargs="*", type=int, default=[], help="Original val indices to export as PNG panels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Skip conditions with a matching saved shard in output-dir/shards")
    p.add_argument("--verify", action="store_true", help="Verify fast path vs. original fp32 autograd + 224x224 sim on batch 0")
    p.add_argument("--write-per-image-csv", action="store_true", help="Also write flat per_image_similarity.csv (large!)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target_mode = TARGET_ALIASES[args.target]
    minmax_before_sim = not args.no_minmax
    device, amp_dtype, precision_name = _configure_device(args.precision)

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
        clean_indices = np.linspace(0, full_len - 1, args.max_images, dtype=np.int64)
    else:
        clean_indices = np.arange(full_len, dtype=np.int64)
    n_clean = len(clean_indices)

    if args.corruption_max_images is not None and args.corruption_max_images < n_clean:
        corr_pos = np.linspace(0, n_clean - 1, args.corruption_max_images, dtype=np.int64)
    else:
        corr_pos = np.arange(n_clean, dtype=np.int64)
    corr_indices = clean_indices[corr_pos]
    n_corr = len(corr_indices)

    sample_idx_set = set(int(i) for i in args.sample_indices)
    clean_save_mask = np.array([int(i) in sample_idx_set for i in clean_indices], dtype=bool)
    corr_save_mask = clean_save_mask[corr_pos]

    gpu_label = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"Device: {gpu_label} | Precision: {precision_name} | Image: {image_size} | Sim: {args.sim_size}x{args.sim_size}")
    print(
        f"Clean: {n_clean}/{full_len} | Corruptions: {n_corr}/{full_len} x "
        f"{len(corr_list)} x {len(args.levels)} levels | Target: {target_mode} | "
        f"Min-max: {minmax_before_sim} | Sim engine: {'224x224' if args.exact_224_sim else 'Gram'}"
    )

    resnet = _build_model("resnet18", num_classes, image_size, args.resnet_ckpt, device)
    deit = _build_model("deit_tiny", num_classes, image_size, args.deit_ckpt, device)

    use_fast_gradcam = _can_use_fast_gradcam(resnet)
    if use_fast_gradcam:
        gradcam = FastGradCAMExtractor(resnet)
        print("Grad-CAM: exact zero-backward closed form")
    else:
        gradcam = ReferenceGradCAMExtractor(resnet, sim_size=None)
        print("Grad-CAM: model lacks standard avgpool->Linear head; using autograd fallback")

    legrad = FastLeGradExtractor(
        deit,
        layer_spec=args.legrad_layers,
        query_mode=args.legrad_query_mode,
        layer_norm=args.legrad_layer_norm,
        mult_attn=args.legrad_mult_attn,
    )
    print(
        f"LeGrad: streaming backward hooks on layers {legrad.selected_layers} "
        f"(skip early blocks: {legrad._can_skip_patch}, first_layer={legrad.first_layer})"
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
    clean_r_pred_corr: Optional[torch.Tensor] = None
    clean_d_pred_corr: Optional[torch.Tensor] = None
    gram_sim: Optional[GramSimilarity] = None
    verified = False
    warned_cpu_bound = False

    run_cfg = vars(args).copy()
    run_cfg["resolved_target"] = target_mode
    run_cfg["minmax_before_sim"] = minmax_before_sim
    run_cfg["precision_resolved"] = precision_name
    run_cfg["image_size"] = image_size
    run_cfg["n_clean"] = n_clean
    run_cfg["n_corruption"] = n_corr
    run_cfg["fast_gradcam_enabled"] = use_fast_gradcam
    run_cfg["sim_engine"] = "exact_224" if args.exact_224_sim else "gram"
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2)

    use_cuda_events = device.type == "cuda"

    try:
        for cond_idx, meta in enumerate(conditions):
            cond_name = meta["condition"]
            is_clean = cond_name == "clean"
            cond_indices = clean_indices if is_clean else corr_indices
            cond_save_mask = clean_save_mask if is_clean else corr_save_mask
            n_cond = n_clean if is_clean else n_corr
            shard_path = os.path.join(args.output_dir, "shards", f"{cond_name}.npz")

            if args.resume and os.path.isfile(shard_path):
                with np.load(shard_path) as z:
                    if len(z["cos_sim"]) == n_cond:
                        data = {k: z[k] for k in z.files}
                    else:
                        data = None
                if data is not None:
                    if is_clean:
                        clean_r_pred_corr = torch.from_numpy(data["r_pred"][corr_pos].astype(np.int64)).to(device)
                        clean_d_pred_corr = torch.from_numpy(data["d_pred"][corr_pos].astype(np.int64)).to(device)
                    row = _summarize_shard(data, meta)
                    summary_rows.append(row)
                    shard_records.append((meta, shard_path))
                    print(
                        f"[{cond_idx + 1:2d}/{len(conditions)}] {cond_name:<24} (resumed, n={n_cond}) "
                        f"cos={row['cos_mean']:.4f}  r={row['pearson_mean']:.4f}"
                    )
                    continue

            t_start = time.perf_counter()
            if is_clean:
                ds = clean_cfg.test_dataset
            else:
                cfg = load_dataset_config(
                    args.dataset, args.data_root, image_size,
                    corruption=meta["corruption"], level=meta["level"],
                )
                ds = cfg.test_dataset

            if len(ds) != full_len:
                raise RuntimeError(f"Dataset size mismatch on {cond_name}: {len(ds)} vs {full_len}")
            eval_ds = Subset(ds, cond_indices.tolist()) if n_cond < full_len else ds

            cond_seed = args.seed + cond_idx * 1000
            torch.manual_seed(cond_seed)
            loader_kwargs = dict(
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                worker_init_fn=_seed_worker,
                generator=torch.Generator().manual_seed(cond_seed),
            )
            if args.num_workers > 0:
                loader_kwargs["prefetch_factor"] = args.prefetch_factor
            loader = DataLoader(eval_ds, **loader_kwargs)

            cos_dev = torch.empty(n_cond, dtype=torch.float32, device=device)
            pea_dev = torch.empty(n_cond, dtype=torch.float32, device=device)
            rp_dev = torch.empty(n_cond, dtype=torch.int16, device=device)
            dp_dev = torch.empty(n_cond, dtype=torch.int16, device=device)
            zr_dev = torch.empty(n_cond, dtype=torch.bool, device=device)
            zd_dev = torch.empty(n_cond, dtype=torch.bool, device=device)
            gt_buf = np.empty(n_cond, dtype=np.int16)

            events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
            data_wait = 0.0
            pos = 0
            it = iter(loader)

            while True:
                td0 = time.perf_counter()
                try:
                    x, y = next(it)
                except StopIteration:
                    break
                data_wait += time.perf_counter() - td0

                bsz = x.size(0)
                if use_cuda_events:
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()

                x = x.to(device, non_blocking=True)
                y_dev = y.to(device, non_blocking=True)

                r_override = (
                    clean_r_pred_corr[pos : pos + bsz]
                    if (target_mode == "clean_pred" and not is_clean and clean_r_pred_corr is not None)
                    else None
                )
                d_override = (
                    clean_d_pred_corr[pos : pos + bsz]
                    if (target_mode == "clean_pred" and not is_clean and clean_d_pred_corr is not None)
                    else None
                )
                t_mode = "pred" if (target_mode == "clean_pred" and is_clean) else target_mode

                map_r, r_pred = gradcam.compute(
                    x, t_mode, y_dev, override_targets=r_override, amp_dtype=amp_dtype
                )
                map_d, d_pred = legrad.compute(
                    x, t_mode, y_dev, override_targets=d_override, amp_dtype=amp_dtype
                )

                if args.exact_224_sim:
                    cos_v, pea_v, zr, zd = reference_cosine_and_pearson(
                        map_r, map_d, args.sim_size, minmax_before_sim=minmax_before_sim
                    )
                else:
                    if (
                        gram_sim is None
                        or gram_sim.r_size != map_r.shape[-1]
                        or gram_sim.d_size != map_d.shape[-1]
                    ):
                        gram_sim = GramSimilarity(
                            map_r.shape[-1], map_d.shape[-1], args.sim_size, device
                        )
                    cos_v, pea_v, zr, zd = gram_sim(
                        map_r, map_d, minmax_before_sim=minmax_before_sim
                    )

                if args.verify and not verified:
                    _run_self_verify(
                        x, y_dev, t_mode, resnet, deit, gradcam, legrad,
                        map_r, r_pred, map_d, d_pred, cos_v, pea_v, zr, zd,
                        args, minmax_before_sim, precision_name,
                    )
                    verified = True

                cos_dev[pos : pos + bsz] = cos_v
                pea_dev[pos : pos + bsz] = pea_v
                rp_dev[pos : pos + bsz] = r_pred.to(torch.int16)
                dp_dev[pos : pos + bsz] = d_pred.to(torch.int16)
                zr_dev[pos : pos + bsz] = zr
                zd_dev[pos : pos + bsz] = zd
                gt_buf[pos : pos + bsz] = y.numpy().astype(np.int16)

                if use_cuda_events:
                    ev_e.record()
                    events.append((ev_s, ev_e))

                if sample_idx_set and cond_save_mask[pos : pos + bsz].any():
                    batch_mask = cond_save_mask[pos : pos + bsz]
                    for b in range(bsz):
                        if not batch_mask[b]:
                            continue
                        orig_idx = int(cond_indices[pos + b])
                        mr_up = F.interpolate(
                            map_r[b : b + 1].unsqueeze(1).float(),
                            size=(args.sim_size, args.sim_size),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze()
                        md_up = F.interpolate(
                            map_d[b : b + 1].unsqueeze(1).float(),
                            size=(args.sim_size, args.sim_size),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze()
                        out_png = os.path.join(
                            args.output_dir, "sample_grids", f"idx_{orig_idx}", f"{cond_name}.png"
                        )
                        _save_sample_grid(
                            out_png,
                            x[b].detach(),
                            mr_up,
                            md_up,
                            clean_cfg.mean,
                            clean_cfg.std,
                            (
                                f"{cond_name} | idx={orig_idx} | gt={int(gt_buf[pos + b])} "
                                f"R18={int(r_pred[b].item())} DeiT={int(d_pred[b].item())} | "
                                f"cos={float(cos_v[b].item()):.3f}  r={float(pea_v[b].item()):.3f}"
                            ),
                        )

                pos += bsz

            if use_cuda_events:
                torch.cuda.synchronize()
                gpu_s = sum(s.elapsed_time(e) for s, e in events) / 1000.0
            else:
                gpu_s = 0.0

            cos_buf = cos_dev.cpu().numpy()
            pea_buf = pea_dev.cpu().numpy()
            rp_buf = rp_dev.cpu().numpy()
            dp_buf = dp_dev.cpu().numpy()
            zr_buf = zr_dev.cpu().numpy()
            zd_buf = zd_dev.cpu().numpy()

            if is_clean:
                clean_r_pred_corr = torch.from_numpy(rp_buf[corr_pos].astype(np.int64)).to(device)
                clean_d_pred_corr = torch.from_numpy(dp_buf[corr_pos].astype(np.int64)).to(device)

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

            dt = time.perf_counter() - t_start
            timing = f"dt={dt:.1f}s data={data_wait:.1f}s gpu={gpu_s:.1f}s" if use_cuda_events else f"dt={dt:.1f}s"
            print(
                f"[{cond_idx + 1:2d}/{len(conditions)}] {cond_name:<24} "
                f"R18={row['resnet_acc_pct']:5.2f}% DeiT={row['deit_acc_pct']:5.2f}% "
                f"cos={row['cos_mean']:.4f}  r={row['pearson_mean']:.4f}  "
                f"zero(R/D)={row['n_zero_resnet']}/{row['n_zero_deit']}  ({timing})"
            )

            if use_cuda_events and (not is_clean) and (not warned_cpu_bound) and dt > 5.0 and data_wait > 0.65 * dt:
                print(
                    f"  [!] DataLoader CPU wait ({data_wait:.1f}s) dominates wall time ({dt:.1f}s) vs. "
                    f"RTX 5080 ({gpu_s:.1f}s). Raise --num-workers, use --corruption-max-images, "
                    "or port datasets/places365_small.py corruptions to GPU."
                )
                warned_cpu_bound = True
    finally:
        gradcam.close()
        legrad.close()

    all_rows = _aggregate_rows(summary_rows)
    _write_summary_files(args.output_dir, all_rows)
    _stitch_npz_and_csv(
        args.output_dir,
        shard_records,
        corr_indices,
        corr_pos,
        n_clean,
        write_csv=args.write_per_image_csv,
    )


if __name__ == "__main__":
    main()