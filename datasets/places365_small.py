import os
from typing import Optional
import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from .base import DatasetConfig


# Severity 1 (small) -> 5 (high), matching ImageNet-C Gaussian noise stds on [0, 1] tensors
GAUSSIAN_NOISE_LEVELS = {
    1: 0.08,
    2: 0.12,
    3: 0.18,
    4: 0.26,
    5: 0.38,
}

# Severity 1 (low) -> 5 (high) brightness multipliers via torchvision adjust_brightness (1.0 = unchanged)
# For dark-to-bright instead of increasing brightening, swap to e.g. {1: 0.25, 2: 0.5, 3: 1.0, 4: 1.5, 5: 2.0}
# BRIGHTNESS_LEVELS = {
#     1: 1.2,
#     2: 1.4,
#     3: 1.6,
#     4: 1.8,
#     5: 2.0,
# }

BRIGHTNESS_LEVELS = {
    1: 0.25,
    2: 0.5,
    3: 1.0,
    4: 1.5,
    5: 2.0,
}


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


class AdjustBrightness:
    """Scales brightness of a [0, 1] tensor and clamps back to [0, 1]."""

    def __init__(self, factor: float):
        self.factor = float(factor)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return TF.adjust_brightness(tensor, self.factor)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(factor={self.factor})"


def get_dataset(
    data_root: str = "./data",
    image_size: Optional[int] = None,
    noise_level: Optional[int] = None,
    brightness_level: Optional[int] = None,
    **kw,
) -> DatasetConfig:
    mean, std, sz = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), image_size or 224
    norm = [T.ToTensor(), T.Normalize(mean, std)]

    corruption_ops = []
    name_parts = ["places365_small"]

    # Apply exposure/brightness before sensor noise, both in [0, 1] space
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