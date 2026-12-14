"""Four broad SinfNet classes used for stratification and evaluation.

Labels are metadata only: DINO training remains self-supervised. Labels are
scoped by SinfNet sub-dataset because identically named taxa can come from
different collection protocols.
"""

from __future__ import annotations

from pathlib import Path

from .dataset import IMAGE_EXTENSIONS

SOURCE_TO_CLASS = {
    "amoeba": "amoebas",
    "cells": "cells",
    "nematodes": "nematodes",
    "nematodes_trophic_body": "nematodes",
    "nematodes_trophic_head": "nematodes",
    "protists": "protists",
}


def sinfnet_class_labels(root: str | Path, image_paths: list[Path] | None = None) -> list[str]:
    """Return the four requested labels; all three nematode archives are merged."""
    root = Path(root)
    if image_paths is None:
        image_paths = sorted(
            path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    labels: list[str] = []
    for path in image_paths:
        relative = path.relative_to(root)
        subset = relative.parts[0] if len(relative.parts) > 1 else "sinfnet"
        try:
            labels.append(SOURCE_TO_CLASS[subset])
        except KeyError as error:
            raise ValueError(f"Unsupported SinfNet source folder: {subset!r} ({path})") from error
    return labels
