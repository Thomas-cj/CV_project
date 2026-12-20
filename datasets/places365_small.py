import io
import math
import os
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

from .base import DatasetConfig

_BOX_RESAMPLE = getattr(Image, "Resampling", Image).BOX

# Canonical 15 corruptions in ImageNet-C order
CORRUPTION_CHOICES: Tuple[str, ...] = (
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

CORRUPTION_ALIASES: Dict[str, str] = {
    "noise": "gaussian_noise",
    "glass_blur": "frosted_glass_blur",
    "elastic_transform": "elastic",
    "jpeg_compression": "jpeg",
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

# Corruptions that consume randomness (used to decide multi-trial Monte Carlo eval)
STOCHASTIC_CORRUPTIONS = frozenset(
    {
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "frosted_glass_blur",
        "motion_blur",
        "snow",
        "frost",
        "fog",
        "elastic",
    }
)

# ---------------------------------------------------------------------------
# Severity tables (Levels 1 -> 5, following ImageNet-C conventions)
# ---------------------------------------------------------------------------

GAUSSIAN_NOISE_LEVELS: Dict[int, float] = {1: 0.08, 2: 0.12, 3: 0.18, 4: 0.26, 5: 0.38}
SHOT_NOISE_LEVELS: Dict[int, float] = {1: 60.0, 2: 25.0, 3: 12.0, 4: 5.0, 5: 3.0}
IMPULSE_NOISE_LEVELS: Dict[int, float] = {1: 0.03, 2: 0.06, 3: 0.09, 4: 0.17, 5: 0.27}

# (disk_radius, alias_blur_sigma)
DEFOCUS_BLUR_LEVELS: Dict[int, Tuple[int, float]] = {
    1: (3, 0.1),
    2: (4, 0.5),
    3: (6, 0.5),
    4: (8, 0.5),
    5: (10, 0.5),
}

# (gaussian_sigma, max_delta, iterations)
FROSTED_GLASS_BLUR_LEVELS: Dict[int, Tuple[float, int, int]] = {
    1: (0.7, 1, 2),
    2: (0.9, 2, 1),
    3: (1.0, 2, 3),
    4: (1.1, 3, 2),
    5: (1.5, 4, 2),
}

# (radius, sigma)
MOTION_BLUR_LEVELS: Dict[int, Tuple[int, float]] = {
    1: (10, 3.0),
    2: (15, 5.0),
    3: (15, 8.0),
    4: (15, 12.0),
    5: (20, 15.0),
}

# Zoom factor sequences (1.0 baseline image is always included inside the transform)
ZOOM_BLUR_LEVELS: Dict[int, Tuple[float, ...]] = {
    1: tuple(1.0 + 0.01 * i for i in range(1, 11)),   # 1.01 .. 1.10
    2: tuple(1.0 + 0.01 * i for i in range(1, 16)),   # 1.01 .. 1.15
    3: tuple(1.0 + 0.02 * i for i in range(1, 11)),   # 1.02 .. 1.20
    4: tuple(1.0 + 0.02 * i for i in range(1, 13)),   # 1.02 .. 1.24
    5: tuple(1.0 + 0.03 * i for i in range(1, 11)),   # 1.03 .. 1.30
}

# (loc, scale, zoom, thresh, motion_radius, motion_sigma, mix_weight)
SNOW_LEVELS: Dict[int, Tuple[float, float, float, float, int, float, float]] = {
    1: (0.10, 0.3, 3.0, 0.50, 10, 4.0, 0.80),
    2: (0.20, 0.3, 2.0, 0.50, 12, 6.0, 0.70),
    3: (0.55, 0.3, 4.0, 0.90, 12, 8.0, 0.70),
    4: (0.55, 0.3, 4.5, 0.85, 12, 12.0, 0.65),
    5: (0.55, 0.3, 2.5, 0.85, 12, 12.0, 0.55),
}

# (image_weight, frost_weight)
FROST_LEVELS: Dict[int, Tuple[float, float]] = {
    1: (1.00, 0.40),
    2: (0.80, 0.60),
    3: (0.70, 0.70),
    4: (0.65, 0.70),
    5: (0.60, 0.75),
}

# (fog_scale, wibble_decay)
FOG_LEVELS: Dict[int, Tuple[float, float]] = {
    1: (1.5, 2.0),
    2: (2.0, 2.0),
    3: (2.5, 1.7),
    4: (2.5, 1.5),
    5: (3.0, 1.4),
}

# Preserves your existing torchvision adjust_brightness multipliers (1.0 = unchanged)
BRIGHTNESS_LEVELS: Dict[int, float] = {1: 1.2, 2: 1.4, 3: 1.6, 4: 1.8, 5: 2.0}

# Contrast multipliers toward per-channel mean
CONTRAST_LEVELS: Dict[int, float] = {1: 0.40, 2: 0.30, 3: 0.20, 4: 0.10, 5: 0.05}

# (alpha, sigma, affine_amp) defined at 224x224 (canonical ImageNet-C 244 reference factor)
ELASTIC_LEVELS: Dict[int, Tuple[float, float, float]] = {
    1: (244.0 * 2.0, 244.0 * 0.7, 244.0 * 0.1),
    2: (244.0 * 2.0, 244.0 * 0.08, 244.0 * 0.2),
    3: (244.0 * 0.05, 244.0 * 0.01, 244.0 * 0.02),
    4: (244.0 * 0.07, 244.0 * 0.01, 244.0 * 0.02),
    5: (244.0 * 0.12, 244.0 * 0.01, 244.0 * 0.02),
}

PIXELATE_LEVELS: Dict[int, float] = {1: 0.60, 2: 0.50, 3: 0.40, 4: 0.30, 5: 0.25}
JPEG_LEVELS: Dict[int, int] = {1: 25, 2: 18, 3: 15, 4: 10, 5: 7}


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------

def _to_grayscale(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 3:
        return (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
    return x.mean(dim=0, keepdim=True)


def _conv2d_per_channel(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Replicate-padded per-channel 2D correlation (uses FFT automatically for large kernels)."""
    C, H, W = x.shape
    kH, kW = kernel.shape
    pad_l = kW // 2
    pad_r = kW - 1 - pad_l
    pad_t = kH // 2
    pad_b = kH - 1 - pad_t
    k = kernel.to(device=x.device, dtype=x.dtype)

    if kH * kW <= 121:
        x_pad = F.pad(x.unsqueeze(0), (pad_l, pad_r, pad_t, pad_b), mode="replicate")
        weight = k.view(1, 1, kH, kW).repeat(C, 1, 1, 1)
        return F.conv2d(x_pad, weight, groups=C).squeeze(0)

    work_dtype = torch.float32 if x.dtype not in (torch.float32, torch.float64) else x.dtype
    x_pad = F.pad(
        x.to(work_dtype).unsqueeze(0), (pad_l, pad_r, pad_t, pad_b), mode="replicate"
    ).squeeze(0)
    pH, pW = x_pad.shape[1], x_pad.shape[2]
    k_pad = torch.zeros((pH, pW), device=x.device, dtype=work_dtype)
    k_pad[:kH, :kW] = torch.flip(k.to(work_dtype), dims=(0, 1))
    k_pad = torch.roll(k_pad, shifts=(-pad_b, -pad_r), dims=(0, 1))
    out = torch.fft.irfft2(
        torch.fft.rfft2(x_pad) * torch.fft.rfft2(k_pad).unsqueeze(0),
        s=(pH, pW),
    )
    return out[:, pad_t : pad_t + H, pad_l : pad_l + W].to(x.dtype)


def _gaussian_blur_tensor(
    x: torch.Tensor, sigma: float, max_radius: Optional[int] = None
) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    if max_radius is not None:
        radius = min(radius, max(1, int(max_radius)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    out = _conv2d_per_channel(x, k1d.view(1, -1))
    return _conv2d_per_channel(out, k1d.view(-1, 1))


def _motion_blur_tensor(
    x: torch.Tensor, radius: int, sigma: float, angle_deg: float
) -> torch.Tensor:
    r = max(1, int(radius))
    theta = angle_deg * math.pi / 180.0
    coords = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    d_par = xx * cos_t + yy * sin_t
    d_perp = -xx * sin_t + yy * cos_t
    line_mask = torch.exp(-0.5 * (d_perp / 0.7) ** 2)
    along = torch.exp(-0.5 * (d_par / max(sigma, 1e-6)) ** 2)
    dist_mask = (d_par.abs() <= r).to(x.dtype)
    kernel = line_mask * along * dist_mask
    kernel = kernel / kernel.sum().clamp_min(1e-8)
    return _conv2d_per_channel(x, kernel)


def _plasma_fractal(
    mapsize: int, wibbledecay: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Vectorized diamond-square plasma fractal normalized to [0, 1]."""
    arr = torch.ones((mapsize, mapsize), device=device, dtype=dtype)
    stepsize = mapsize
    wibble = 100.0
    while stepsize >= 2:
        half = stepsize // 2
        c00 = arr[0:mapsize:stepsize, 0:mapsize:stepsize]
        c01 = torch.roll(c00, shifts=-1, dims=1)
        c10 = torch.roll(c00, shifts=-1, dims=0)
        c11 = torch.roll(c01, shifts=-1, dims=0)

        mean_sq = 0.25 * (c00 + c01 + c10 + c11)
        arr[half:mapsize:stepsize, half:mapsize:stepsize] = (
            mean_sq + (torch.rand_like(mean_sq) * 2.0 - 1.0) * wibble
        )

        sq = arr[half:mapsize:stepsize, half:mapsize:stepsize]
        mean_da = 0.25 * (c00 + c01 + sq + torch.roll(sq, shifts=1, dims=0))
        arr[0:mapsize:stepsize, half:mapsize:stepsize] = (
            mean_da + (torch.rand_like(mean_da) * 2.0 - 1.0) * wibble
        )

        mean_db = 0.25 * (c00 + c10 + sq + torch.roll(sq, shifts=1, dims=1))
        arr[half:mapsize:stepsize, 0:mapsize:stepsize] = (
            mean_db + (torch.rand_like(mean_db) * 2.0 - 1.0) * wibble
        )

        stepsize = half
        wibble /= wibbledecay

    arr = arr - arr.min()
    return arr / arr.max().clamp_min(1e-8)


# ---------------------------------------------------------------------------
# All 15 corruption transforms (input/output: float tensor (C, H, W) in [0, 1])
# ---------------------------------------------------------------------------

class GaussianNoise:
    """Adds zero-mean Gaussian noise to a [0, 1] tensor and clamps back to [0, 1]."""

    def __init__(self, std: float):
        self.std = float(std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(std={self.std})"


class ShotNoise:
    """Applies Poisson shot noise scaled by `scale` to a [0, 1] tensor."""

    def __init__(self, scale: float):
        self.scale = float(scale)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        rates = tensor.clamp(0.0, 1.0) * self.scale
        return (torch.poisson(rates) / self.scale).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(scale={self.scale})"


class ImpulseNoise:
    """Applies per-element salt-and-pepper noise to a [0, 1] tensor."""

    def __init__(self, amount: float):
        self.amount = float(amount)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clamp(0.0, 1.0).clone()
        rnd = torch.rand_like(out)
        half = 0.5 * self.amount
        out[rnd < half] = 0.0
        out[rnd > (1.0 - half)] = 1.0
        return out

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(amount={self.amount})"


class DefocusBlur:
    """Convolves each channel with a smoothed circular disk kernel."""

    def __init__(self, radius: int, alias_blur: float):
        self.radius = int(radius)
        self.alias_blur = float(alias_blur)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        pad = max(1, int(math.ceil(3.0 * self.alias_blur)))
        half = self.radius + pad
        coords = torch.arange(-half, half + 1, device=tensor.device, dtype=tensor.dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        disk = (xx ** 2 + yy ** 2 <= self.radius ** 2).to(tensor.dtype)
        disk = disk / disk.sum().clamp_min(1e-8)
        kernel = _gaussian_blur_tensor(disk.unsqueeze(0), self.alias_blur).squeeze(0)
        kernel = kernel / kernel.sum().clamp_min(1e-8)
        return _conv2d_per_channel(tensor.clamp(0.0, 1.0), kernel).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(radius={self.radius}, alias_blur={self.alias_blur})"


class FrostedGlassBlur:
    """Blurs, applies vectorized local random pixel jitter, then blurs again."""

    def __init__(self, sigma: float, max_delta: int, iterations: int):
        self.sigma = float(sigma)
        self.max_delta = int(max_delta)
        self.iterations = int(iterations)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = _gaussian_blur_tensor(tensor.clamp(0.0, 1.0), self.sigma)
        _, H, W = out.shape
        d = max(0, self.max_delta)
        if d > 0 and self.iterations > 0:
            ys = torch.arange(H, device=out.device).view(H, 1)
            xs = torch.arange(W, device=out.device).view(1, W)
            for _ in range(self.iterations):
                dy = torch.randint(-d, d + 1, (H, W), device=out.device)
                dx = torch.randint(-d, d + 1, (H, W), device=out.device)
                ny = (ys + dy).clamp(0, H - 1)
                nx = (xs + dx).clamp(0, W - 1)
                out = out[:, ny, nx]
        return _gaussian_blur_tensor(out, self.sigma).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(sigma={self.sigma}, "
            f"max_delta={self.max_delta}, iterations={self.iterations})"
        )


class MotionBlur:
    """Applies directional linear motion blur with a random angle in [-45, 45] deg."""

    def __init__(self, radius: int, sigma: float):
        self.radius = int(radius)
        self.sigma = float(sigma)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        angle_deg = torch.rand(1, device=tensor.device).item() * 90.0 - 45.0
        return _motion_blur_tensor(
            tensor.clamp(0.0, 1.0), self.radius, self.sigma, angle_deg
        ).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(radius={self.radius}, sigma={self.sigma})"


class ZoomBlur:
    """Averages progressively center-zoomed versions of the image."""

    def __init__(self, zoom_factors: Tuple[float, ...]):
        self.zoom_factors = tuple(float(z) for z in zoom_factors)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        _, H, W = x.shape
        by = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)
        bx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(by, bx, indexing="ij")
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)
        x_bat = x.unsqueeze(0)
        acc = x.clone()
        for z in self.zoom_factors:
            zoomed = F.grid_sample(
                x_bat,
                base_grid / z,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0)
            acc = acc + zoomed
        return (acc / (len(self.zoom_factors) + 1)).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(steps={len(self.zoom_factors)}, max={max(self.zoom_factors):.2f})"


class Snow:
    """Adds clumped, motion-blurred falling snow streaks over a desaturated scene."""

    def __init__(
        self,
        loc: float,
        scale: float,
        zoom: float,
        thresh: float,
        motion_radius: int,
        motion_sigma: float,
        mix_weight: float,
    ):
        self.loc = float(loc)
        self.scale = float(scale)
        self.zoom = float(zoom)
        self.thresh = float(thresh)
        self.motion_radius = int(motion_radius)
        self.motion_sigma = float(motion_sigma)
        self.mix_weight = float(mix_weight)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        _, H, W = x.shape
        gh = max(2, int(math.ceil(H / self.zoom)))
        gw = max(2, int(math.ceil(W / self.zoom)))
        coarse = torch.randn((1, 1, gh, gw), device=x.device, dtype=x.dtype)
        layer = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False).squeeze(0)
        # Restore target N(loc, scale) spread after bicubic smoothing before thresholding
        layer = (layer - layer.mean()) / layer.std().clamp_min(1e-6)
        layer = (layer * self.scale + self.loc).clamp(0.0, 1.0)
        layer = torch.where(layer >= self.thresh, layer, torch.zeros_like(layer))

        angle_deg = -135.0 + torch.rand(1, device=x.device).item() * 90.0
        layer = _motion_blur_tensor(layer, self.motion_radius, self.motion_sigma, angle_deg)
        snow_mask = (layer + layer.flip(dims=(1, 2))).clamp(0.0, 1.0)

        gray = _to_grayscale(x)
        base = self.mix_weight * x + (1.0 - self.mix_weight) * torch.maximum(x, gray * 1.5 + 0.5)
        return (base + snow_mask).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(loc={self.loc}, zoom={self.zoom}, thresh={self.thresh})"


class Frost:
    """Blends a procedural multi-octave ridged crystalline frost overlay."""

    def __init__(self, img_weight: float, frost_weight: float):
        self.img_weight = float(img_weight)
        self.frost_weight = float(frost_weight)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        C, H, W = x.shape
        acc = torch.zeros((1, H, W), device=x.device, dtype=x.dtype)
        for grid_sz, w in ((6, 0.40), (14, 0.30), (36, 0.20), (84, 0.10)):
            gh = max(2, min(H, grid_sz))
            gw = max(2, min(W, grid_sz))
            n = torch.rand((1, 1, gh, gw), device=x.device, dtype=x.dtype)
            up = F.interpolate(
                n, size=(H, W), mode="bicubic", align_corners=False
            ).squeeze(0).clamp(0.0, 1.0)
            ridged = 1.0 - (2.0 * up - 1.0).abs()
            acc = acc + w * (ridged ** 2)
        frost = acc + torch.rand((1, H, W), device=x.device, dtype=x.dtype) * 0.15
        f_min = frost.min()
        frost = (frost - f_min) / (frost.max() - f_min).clamp_min(1e-6)
        if C == 3:
            tint = torch.tensor([0.88, 0.94, 1.0], device=x.device, dtype=x.dtype).view(3, 1, 1)
            frost = frost * tint
        return (self.img_weight * x + self.frost_weight * frost).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(img_weight={self.img_weight}, frost_weight={self.frost_weight})"


class Fog:
    """Blends diamond-square plasma fractal fog into a [0, 1] tensor."""

    def __init__(self, scale: float, wibble_decay: float):
        self.scale = float(scale)
        self.wibble_decay = float(wibble_decay)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        _, H, W = x.shape
        mapsize = 1 << max(1, (max(H, W) - 1).bit_length())
        fog = _plasma_fractal(mapsize, self.wibble_decay, x.device, x.dtype)[:H, :W].unsqueeze(0)
        max_val = x.max()
        out = (x + self.scale * fog) * (max_val / (max_val + self.scale).clamp_min(1e-8))
        return out.clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(scale={self.scale}, wibble_decay={self.wibble_decay})"


class AdjustBrightness:
    """Scales brightness of a [0, 1] tensor and clamps back to [0, 1]."""

    def __init__(self, factor: float):
        self.factor = float(factor)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return TF.adjust_brightness(tensor, self.factor)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(factor={self.factor})"


class AdjustContrast:
    """Scales deviation from each channel's spatial mean."""

    def __init__(self, factor: float):
        self.factor = float(factor)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        means = x.mean(dim=(1, 2), keepdim=True)
        return ((x - means) * self.factor + means).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(factor={self.factor})"


class ElasticTransform:
    """Combined random affine + Gaussian-smoothed elastic displacement warp."""

    def __init__(self, alpha: float, sigma: float, affine_amp: float):
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.affine_amp = float(affine_amp)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        _, H, W = x.shape
        scale_ref = max(H, W) / 224.0
        alpha = self.alpha * scale_ref
        sigma = self.sigma * scale_ref
        affine_amp = self.affine_amp * scale_ref

        cy, cx = H // 2, W // 2
        sq = max(1, min(H, W) // 3)
        pts1 = torch.tensor(
            [[cx - sq, cy - sq], [cx + sq, cy - sq], [cx - sq, cy + sq]],
            device=x.device,
            dtype=x.dtype,
        )
        pts2 = pts1 + (torch.rand_like(pts1) * 2.0 - 1.0) * affine_amp
        ones = torch.ones((3, 1), device=x.device, dtype=x.dtype)
        coeffs = torch.linalg.solve(torch.cat([pts1, ones], dim=1), pts2)

        py = torch.arange(H, device=x.device, dtype=x.dtype)
        px = torch.arange(W, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(py, px, indexing="ij")

        x_s = coeffs[0, 0] * xx + coeffs[1, 0] * yy + coeffs[2, 0]
        y_s = coeffs[0, 1] * xx + coeffs[1, 1] * yy + coeffs[2, 1]

        rand_field = torch.rand((2, H, W), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        disp = _gaussian_blur_tensor(rand_field, sigma, max_radius=max(H, W)) * alpha
        y_s = y_s + disp[0]
        x_s = x_s + disp[1]

        gx = 2.0 * x_s / max(W - 1, 1) - 1.0
        gy = 2.0 * y_s / max(H - 1, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        return (
            F.grid_sample(
                x.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=True,
            )
            .squeeze(0)
            .clamp(0.0, 1.0)
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(alpha={self.alpha}, "
            f"sigma={self.sigma}, affine_amp={self.affine_amp})"
        )


class Pixelate:
    """Downsamples and upsamples using BOX filtering (matching ImageNet-C)."""

    def __init__(self, scale: float):
        self.scale = float(scale)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        _, H, W = x.shape
        small_w = max(1, int(W * self.scale))
        small_h = max(1, int(H * self.scale))
        pil = TF.to_pil_image(x)
        pil = pil.resize((small_w, small_h), _BOX_RESAMPLE)
        pil = pil.resize((W, H), _BOX_RESAMPLE)
        return TF.to_tensor(pil).to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(scale={self.scale})"


class JPEGCompression:
    """Encodes and decodes a [0, 1] tensor in-memory as JPEG at `quality`."""

    def __init__(self, quality: int):
        self.quality = int(quality)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.clamp(0.0, 1.0)
        pil = TF.to_pil_image(x)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = TF.to_tensor(decoded.convert(pil.mode))
        return out.to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(quality={self.quality})"


# ---------------------------------------------------------------------------
# Factory & dataset loader
# ---------------------------------------------------------------------------

def normalize_corruption_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = CORRUPTION_ALIASES.get(key, key)
    if key not in CORRUPTION_CHOICES:
        raise ValueError(
            f"Unknown corruption '{name}'. Expected one of {list(CORRUPTION_CHOICES)} "
            f"(aliases: {sorted(CORRUPTION_ALIASES)})."
        )
    return key


def build_corruption(name: str, level: int) -> Callable[[torch.Tensor], torch.Tensor]:
    if level not in (1, 2, 3, 4, 5):
        raise ValueError(f"level must be in [1, 2, 3, 4, 5], got {level}")
    canonical = normalize_corruption_name(name)

    if canonical == "gaussian_noise":
        return GaussianNoise(GAUSSIAN_NOISE_LEVELS[level])
    if canonical == "shot_noise":
        return ShotNoise(SHOT_NOISE_LEVELS[level])
    if canonical == "impulse_noise":
        return ImpulseNoise(IMPULSE_NOISE_LEVELS[level])
    if canonical == "defocus_blur":
        return DefocusBlur(*DEFOCUS_BLUR_LEVELS[level])
    if canonical == "frosted_glass_blur":
        return FrostedGlassBlur(*FROSTED_GLASS_BLUR_LEVELS[level])
    if canonical == "motion_blur":
        return MotionBlur(*MOTION_BLUR_LEVELS[level])
    if canonical == "zoom_blur":
        return ZoomBlur(ZOOM_BLUR_LEVELS[level])
    if canonical == "snow":
        return Snow(*SNOW_LEVELS[level])
    if canonical == "frost":
        return Frost(*FROST_LEVELS[level])
    if canonical == "fog":
        return Fog(*FOG_LEVELS[level])
    if canonical == "brightness":
        return AdjustBrightness(BRIGHTNESS_LEVELS[level])
    if canonical == "contrast":
        return AdjustContrast(CONTRAST_LEVELS[level])
    if canonical == "elastic":
        return ElasticTransform(*ELASTIC_LEVELS[level])
    if canonical == "pixelate":
        return Pixelate(PIXELATE_LEVELS[level])
    if canonical == "jpeg":
        return JPEGCompression(JPEG_LEVELS[level])
    raise ValueError(f"Unhandled corruption: {canonical}")


def get_dataset(
    data_root: str = "./data",
    image_size: Optional[int] = None,
    corruption: Optional[str] = None,
    level: Optional[int] = None,
    noise_level: Optional[int] = None,
    brightness_level: Optional[int] = None,
    **kw,
) -> DatasetConfig:
    mean, std, sz = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), image_size or 224
    norm = [T.ToTensor(), T.Normalize(mean, std)]

    corruption_ops = []
    name_parts = ["places365_small"]

    use_unified = corruption is not None and corruption.strip().lower() != "none"
    if use_unified:
        if noise_level is not None or brightness_level is not None:
            raise ValueError(
                "Pass either (corruption, level) or legacy (noise_level/brightness_level), not both."
            )
        if level is None:
            raise ValueError(f"level (1-5) is required when corruption='{corruption}'.")
        canonical = normalize_corruption_name(corruption)
        corruption_ops.append(build_corruption(canonical, level))
        name_parts.append(f"{canonical}{level}")
    else:
        if level is not None:
            raise ValueError("level can only be used when corruption is specified (not 'none').")
        # Legacy compatibility: exposure/brightness before sensor noise in [0, 1] space
        if brightness_level is not None:
            if brightness_level not in BRIGHTNESS_LEVELS:
                raise ValueError(
                    f"brightness_level must be in {sorted(BRIGHTNESS_LEVELS)} or None, got {brightness_level}"
                )
            corruption_ops.append(AdjustBrightness(BRIGHTNESS_LEVELS[brightness_level]))
            name_parts.append(f"brightness{brightness_level}")

        if noise_level is not None:
            if noise_level not in GAUSSIAN_NOISE_LEVELS:
                raise ValueError(
                    f"noise_level must be in {sorted(GAUSSIAN_NOISE_LEVELS)} or None, got {noise_level}"
                )
            corruption_ops.append(GaussianNoise(GAUSSIAN_NOISE_LEVELS[noise_level]))
            name_parts.append(f"noise{noise_level}")

    train_tf = T.Compose([T.RandomResizedCrop(sz), T.RandomHorizontalFlip(), *norm])
    test_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(sz),
        T.ToTensor(),
        *corruption_ops,
        T.Normalize(mean, std),
    ])

    dl_train = not os.path.exists(os.path.join(data_root, "data_256_standard"))
    dl_val = not os.path.exists(os.path.join(data_root, "val_256"))

    train_ds = torchvision.datasets.Places365(
        data_root, split="train-standard", small=True, download=dl_train, transform=train_tf
    )
    test_ds = torchvision.datasets.Places365(
        data_root, split="val", small=True, download=dl_val, transform=test_tf
    )

    classes = [c.rsplit("/", 1)[-1] for c in test_ds.classes]
    test_ds.classes = classes
    if not hasattr(test_ds, "targets"):
        test_ds.targets = [y for _, y in test_ds.imgs]

    name = "_".join(name_parts)
    return DatasetConfig(name, train_ds, test_ds, classes, len(classes), sz, mean, std, batch_size=64)