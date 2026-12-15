from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .multicrop import Box, CellMultiCrop

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_via_boxes(csv_path: Path) -> dict[str, list[Box]]:
    boxes: dict[str, list[Box]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                shape = json.loads(row["region_shape_attributes"])
            except (json.JSONDecodeError, KeyError):
                continue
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


def _is_object_csv(p: Path) -> bool:
    """Object.csv, Train_Object.csv, Tests_Object.csv ... (bez *Semantic* i Biomasses)."""
    n = p.name.lower()
    return n.endswith(".csv") and "object" in n and "semantic" not in n


def _object_csvs(image_dir: Path, root: Path) -> list[Path]:
    """Najbliższy katalog (od obrazu w górę), w którym są pliki adnotacji obiektowych."""
    current = image_dir
    while True:
        found = sorted(p for p in current.glob("*.csv") if _is_object_csv(p))
        if found:
            return found
        if current == root or current.parent == current:
            return []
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
        csv_cache: dict[Path, dict[str, list[Box]]] = {}
        dir_cache: dict[Path, dict[str, list[Box]]] = {}
        samples: list[tuple[Path, list[Box]]] = []

        def boxes_for_dir(directory: Path) -> dict[str, list[Box]]:
            if directory not in dir_cache:
                merged: dict[str, list[Box]] = {}
                for csv_path in _object_csvs(directory, self.root):
                    if csv_path not in csv_cache:
                        csv_cache[csv_path] = load_via_boxes(csv_path)
                    for name, bxs in csv_cache[csv_path].items():
                        merged.setdefault(name, []).extend(bxs)
                dir_cache[directory] = merged
            return dir_cache[directory]

        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            samples.append((path, list(boxes_for_dir(path.parent).get(path.name, []))))
        samples.sort(key=lambda item: str(item[0]))
        return samples

    def box_coverage(self) -> dict[str, tuple[int, int]]:
        """{subset: (obrazy z boxami, wszystkie obrazy)} - ile obrazów faktycznie ma adnotacje."""
        total: Counter = Counter()
        with_boxes: Counter = Counter()
        for path, boxes in self.samples:
            rel = path.relative_to(self.root)
            subset = rel.parts[0] if len(rel.parts) > 1 else "SinfNet"
            total[subset] += 1
            with_boxes[subset] += bool(boxes)
        return {k: (with_boxes[k], total[k]) for k in sorted(total)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, boxes = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is None:
            return image, ()
        return self.transform(image, boxes), ()
