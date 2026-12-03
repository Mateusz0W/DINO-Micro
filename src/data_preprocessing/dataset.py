
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .multicrop import Box, CellMultiCrop

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_via_boxes(csv_path: Path) -> dict[str, list[Box]]:
    boxes: dict[str, list[Box]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            shape = json.loads(row["region_shape_attributes"])
            if shape.get("name") != "rect" or "x" not in shape:
                continue
            box = (
                int(round(float(shape["x"]))),
                int(round(float(shape["y"]))),
                int(round(float(shape["width"]))),
                int(round(float(shape["height"]))),
            )
            if box[2] > 1 and box[3] > 1:
                boxes.setdefault(row["filename"], []).append(box)
    return boxes


def _object_csv(image_path: Path, root: Path) -> Path | None:
    current = image_path.parent
    while True:
        candidate = current / "Object.csv"
        if candidate.is_file():
            return candidate
        if current == root or current.parent == current:
            return None
        current = current.parent


class SinfNetDataset(Dataset):
    def __init__(
        self,
        root: str | Path = "data/raw/sinfnet/extracted",
        transform: CellMultiCrop | None = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.samples = self._index()
        if not self.samples:
            raise FileNotFoundError(f"No images under {self.root}")

    def _index(self) -> list[tuple[Path, list[Box]]]:
        cache: dict[Path, dict[str, list[Box]]] = {}
        samples: list[tuple[Path, list[Box]]] = []
        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            csv_path = _object_csv(path, self.root)
            boxes: list[Box] = []
            if csv_path is not None:
                if csv_path not in cache:
                    cache[csv_path] = load_via_boxes(csv_path)
                boxes = cache[csv_path].get(path.name, [])
            samples.append((path, boxes))
        samples.sort(key=lambda item: str(item[0]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, boxes = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is None:
            return image
        return self.transform(image, boxes)


# example command: python download_sinfnet.py --datasets protists
