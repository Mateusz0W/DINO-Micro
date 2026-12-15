from __future__ import annotations

import math
import random

import torch
from PIL import Image
from torchvision import transforms

Box = tuple[int, int, int, int]  # x, y, width, height

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FRAGMENT_SCALE = (0.45, 0.75)
WHOLE_SCALE = (1.05, 1.25)


def _clip_boxes(boxes: list[Box], image_w: int, image_h: int) -> list[Box]:
    clipped: list[Box] = []
    for x, y, w, h in boxes:
        x1 = min(max(x, 0), image_w - 1)
        y1 = min(max(y, 0), image_h - 1)
        x2 = min(max(x + w, 0), image_w)
        y2 = min(max(y + h, 0), image_h)
        if x2 - x1 > 1 and y2 - y1 > 1:
            clipped.append((x1, y1, x2 - x1, y2 - y1))
    return clipped


def _size_from_area(image_w: int, image_h: int, scale: tuple[float, float]) -> tuple[int, int]:
    target = random.uniform(scale[0], scale[1]) * image_w * image_h
    aspect = math.exp(random.uniform(math.log(0.75), math.log(4 / 3)))
    crop_w = int(round(math.sqrt(target * aspect)))
    crop_h = int(round(math.sqrt(target / aspect)))
    return min(max(crop_w, 2), image_w), min(max(crop_h, 2), image_h)


def _window_covering(
    image_w: int, image_h: int, crop_w: int, crop_h: int, px: float, py: float
) -> tuple[int, int, int, int]:
    """Losowe okno crop_w x crop_h, które na pewno zawiera piksel (px, py)."""
    crop_w = min(crop_w, image_w)
    crop_h = min(crop_h, image_h)
    ix = min(max(int(math.floor(px)), 0), image_w - 1)
    iy = min(max(int(math.floor(py)), 0), image_h - 1)
    left_lo = max(0, ix - crop_w + 1)
    left_hi = min(image_w - crop_w, ix)
    top_lo = max(0, iy - crop_h + 1)
    top_hi = min(image_h - crop_h, iy)
    left = random.randint(left_lo, left_hi)
    top = random.randint(top_lo, top_hi)
    return left, top, left + crop_w, top + crop_h


def _random_window(image_w: int, image_h: int, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    left = random.randint(0, image_w - crop_w)
    top = random.randint(0, image_h - crop_h)
    return left, top, left + crop_w, top + crop_h


def _window_around(
    image_w: int, image_h: int, crop_w: int, crop_h: int, cx: float, cy: float
) -> tuple[int, int, int, int]:
    crop_w = min(max(crop_w, 2), image_w)
    crop_h = min(max(crop_h, 2), image_h)
    left = int(round(cx - crop_w / 2))
    top = int(round(cy - crop_h / 2))
    left = min(max(left, 0), image_w - crop_w)
    top = min(max(top, 0), image_h - crop_h)
    return left, top, left + crop_w, top + crop_h


def _local_window(image_w: int, image_h: int, box: Box) -> tuple[int, int, int, int]:
    x, y, w, h = box
    long_side = max(w, h)
    scale = random.uniform(*(FRAGMENT_SCALE if random.random() < 0.5 else WHOLE_SCALE))
    side = max(16.0, scale * long_side)
    aspect = math.exp(random.uniform(math.log(0.75), math.log(4 / 3)))
    crop_w = int(round(side * math.sqrt(aspect)))
    crop_h = int(round(side / math.sqrt(aspect)))
    cx = x + w * (0.5 + random.uniform(-0.1, 0.1))
    cy = y + h * (0.5 + random.uniform(-0.1, 0.1))
    return _window_around(image_w, image_h, crop_w, crop_h, cx, cy)


class RandomRot90:
    """Losowa rotacja o 0/90/180/270 stopni (mikroskopia jest niezmiennicza na obrót)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        k = random.randint(0, 3)
        return img if k == 0 else img.rotate(90 * k, expand=True)


def _photo(blur_p: float, geometric: bool = True) -> transforms.Compose:
    """Augmentacje fotometryczne dopasowane do mikroskopii w jasnym polu.

    Zmiany względem v1:
      * + RandomVerticalFlip i RandomRot90 (pełna grupa D4),
      * - RandomSolarize (brak sensu fizycznego dla obrazów mikroskopowych),
      * hue 0.1 -> 0.02 (kolor bywa cechą dyskryminującą: chloroplasty, barwniki),
      * RandomGrayscale 0.2 -> 0.1.
    """
    steps: list = []
    if geometric:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRot90(),
        ]
    steps += [
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.02)], p=0.8
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=blur_p),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


class CellMultiCrop:
    """Multi-crop świadomy adnotacji: crop-y globalne/lokalne obejmują ten sam obiekt (box)."""

    def __init__(
        self,
        global_size: int = 224,
        local_size: int = 96,
        n_local: int = 8,
        global_scale: tuple[float, float] = (0.4, 1.0),
    ) -> None:
        self.global_size = global_size
        self.local_size = local_size
        self.n_local = n_local
        self.global_scale = global_scale
        self.global_photo = (_photo(blur_p=1.0), _photo(blur_p=0.1))
        self.local_photo = _photo(blur_p=0.5)

    def __call__(self, image: Image.Image, boxes: list[Box] | None = None) -> dict[str, list[torch.Tensor]]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_w, image_h = image.size
        usable = _clip_boxes(list(boxes or []), image_w, image_h)

        global_crops: list[torch.Tensor] = []
        local_crops: list[torch.Tensor] = []
        for photo in self.global_photo:
            window = self._global_window(image_w, image_h, usable)
            global_crops.append(self._crop(image, window, self.global_size, photo))
        for _ in range(self.n_local):
            window = self._local_source(image_w, image_h, usable)
            local_crops.append(self._crop(image, window, self.local_size, self.local_photo))

        return {
            "global_crops": global_crops,
            "global_crops_teacher": global_crops,
            "local_crops": local_crops,
            "offsets": (),
        }

    def _global_window(self, image_w: int, image_h: int, boxes: list[Box]) -> tuple[int, int, int, int]:
        crop_w, crop_h = _size_from_area(image_w, image_h, self.global_scale)
        if not boxes:
            return _random_window(image_w, image_h, crop_w, crop_h)
        x, y, w, h = random.choice(boxes)
        return _window_covering(image_w, image_h, crop_w, crop_h, x + w / 2, y + h / 2)

    def _local_source(self, image_w: int, image_h: int, boxes: list[Box]) -> tuple[int, int, int, int]:
        if not boxes:
            crop_w, crop_h = _size_from_area(image_w, image_h, (0.05, 0.4))
            return _random_window(image_w, image_h, crop_w, crop_h)
        return _local_window(image_w, image_h, random.choice(boxes))

    def _crop(self, image: Image.Image, window: tuple[int, int, int, int], size: int, photo) -> torch.Tensor:
        crop = image.crop(window).resize((size, size), Image.Resampling.BICUBIC)
        return photo(crop)
