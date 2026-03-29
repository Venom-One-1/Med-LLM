from __future__ import annotations

import math
import random
from dataclasses import dataclass

from PIL import Image
from PIL import ImageEnhance


def ensure_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def crop_black_border(image: Image.Image, threshold: int = 10, expand_ratio: float = 0.01) -> Image.Image:
    image = ensure_rgb(image)
    gray = image.convert("L")
    mask = gray.point(lambda px: 255 if px > threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return image

    left, top, right, bottom = bbox
    pad_x = math.floor((right - left) * expand_ratio)
    pad_y = math.floor((bottom - top) * expand_ratio)
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(image.width, right + pad_x)
    bottom = min(image.height, bottom + pad_y)
    return image.crop((left, top, right, bottom))


def resize_longest_edge(image: Image.Image, target_size: int) -> Image.Image:
    image = ensure_rgb(image)
    width, height = image.size
    scale = target_size / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, resample=Image.Resampling.BICUBIC)


def pad_to_square(image: Image.Image, size: int, fill: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    canvas = Image.new("RGB", (size, size), fill)
    offset_x = (size - image.width) // 2
    offset_y = (size - image.height) // 2
    canvas.paste(image, (offset_x, offset_y))
    return canvas


@dataclass
class FundusAugmentConfig:
    crop_black_border: bool = True
    horizontal_flip_prob: float = 0.5
    rotation_degrees: float = 7.0
    brightness_jitter: float = 0.08
    contrast_jitter: float = 0.08


class FundusTrainTransform:
    def __init__(self, image_size: int, config: FundusAugmentConfig) -> None:
        self.image_size = image_size
        self.config = config

    def __call__(self, image: Image.Image) -> Image.Image:
        image = ensure_rgb(image)
        if self.config.crop_black_border:
            image = crop_black_border(image)
        image = resize_longest_edge(image, self.image_size)
        image = self._light_augment(image)
        image = pad_to_square(image, self.image_size)
        return image

    def _light_augment(self, image: Image.Image) -> Image.Image:
        if random.random() < self.config.horizontal_flip_prob:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if self.config.rotation_degrees > 0:
            angle = random.uniform(-self.config.rotation_degrees, self.config.rotation_degrees)
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))

        if self.config.brightness_jitter > 0:
            factor = 1.0 + random.uniform(-self.config.brightness_jitter, self.config.brightness_jitter)
            image = ImageEnhance.Brightness(image).enhance(factor)

        if self.config.contrast_jitter > 0:
            factor = 1.0 + random.uniform(-self.config.contrast_jitter, self.config.contrast_jitter)
            image = ImageEnhance.Contrast(image).enhance(factor)

        return image


class FundusEvalTransform:
    def __init__(self, image_size: int, crop_black_border_enabled: bool = True) -> None:
        self.image_size = image_size
        self.crop_black_border_enabled = crop_black_border_enabled

    def __call__(self, image: Image.Image) -> Image.Image:
        image = ensure_rgb(image)
        if self.crop_black_border_enabled:
            image = crop_black_border(image)
        image = resize_longest_edge(image, self.image_size)
        image = pad_to_square(image, self.image_size)
        return image
