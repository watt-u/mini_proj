from __future__ import annotations

from typing import Sequence

from torchvision import transforms
from torchvision.transforms import InterpolationMode


DEFAULT_GRAYSCALE_MEAN = 0.5056
DEFAULT_GRAYSCALE_STD = 0.2520


def _expand_channels(values: Sequence[float]) -> list[float]:
    if len(values) == 1:
        return [float(values[0])] * 3
    return [float(value) for value in values]


def _normalize(mean: Sequence[float], std: Sequence[float]) -> transforms.Normalize:
    return transforms.Normalize(mean=_expand_channels(mean), std=_expand_channels(std))


def build_train_transform(image_size: int, mean: Sequence[float], std: Sequence[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.1), interpolation=InterpolationMode.BILINEAR),
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=7, translate=(0.03, 0.03), scale=(0.95, 1.05), fill=0),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: tensor.repeat(3, 1, 1)),
            _normalize(mean=mean, std=std),
        ]
    )


def build_eval_transform(image_size: int, mean: Sequence[float], std: Sequence[float]) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.1), interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: tensor.repeat(3, 1, 1)),
            _normalize(mean=mean, std=std),
        ]
    )
