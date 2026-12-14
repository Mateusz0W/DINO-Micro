"""Train four DINOv2 variants on SinfNet and log held-out metrics.

Run from any directory with the project environment active:
    python scripts/train_sinfnet_models.py

Taxon labels are used only for the stratified split, optional training-set
undersampling, and evaluation. The DINO objective remains self-supervised.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_preprocessing import CellMultiCrop, SinfNetDataset
from data_preprocessing.labels import sinfnet_class_labels
from dino_finetuning import (
    DinoStudentTeacher,
    collate_multicrop,
    deterministic_image_transform,
    dino_loss,
    load_dinov2_vits14,
    train_dino,
)

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "sinfnet" / "extracted"
SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 0  # Reliable for Windows and Spyder/Jupyter environments.
TEST_FRACTION = 0.20
KNN_K = 5


@dataclass(frozen=True)
class Experiment:
    name: str
    epochs: int
    learning_rate: float
    weight_decay: float
    balanced: bool


EXPERIMENTS = (
    Experiment("original_unbalanced", epochs=10, learning_rate=1e-5, weight_decay=0.04, balanced=False),
    Experiment("generalization_unbalanced", epochs=5, learning_rate=2e-6, weight_decay=0.10, balanced=False),
    Experiment("original_balanced", epochs=10, learning_rate=1e-5, weight_decay=0.04, balanced=True),
    Experiment("generalization_balanced", epochs=5, learning_rate=2e-6, weight_decay=0.10, balanced=True),
)


class LabeledMultiCropDataset(Dataset):
    def __init__(self, base: SinfNetDataset, labels: list[str], indices: list[int], transform) -> None:
        self.base = base
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        path, boxes = self.base.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image, boxes), self.labels[index]


class LabeledEmbeddingDataset(Dataset):
    def __init__(self, base: SinfNetDataset, labels: list[str], indices: list[int]) -> None:
        self.base = base
        self.labels = labels
        self.indices = indices
        self.transform = deterministic_image_transform()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        path, _ = self.base.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.labels[index]


def split_indices(labels: list[str], seed: int) -> tuple[list[int], list[int]]:
    """Return a stratified, reproducible 80/20 split across the four classes."""
    all_indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_FRACTION,
        random_state=seed,
        stratify=labels,
    )
    return sorted(train_indices.tolist()), sorted(test_indices.tolist())


def balanced_train_indices(indices: list[int], labels: list[str], seed: int) -> tuple[list[int], int]:
    """Undersample each training class without replacement to the rarest count."""
    by_label: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_label[labels[index]].append(index)
    target = min(map(len, by_label.values()))
    rng = np.random.default_rng(seed)
    selected = [
        int(index)
        for class_indices in by_label.values()
        for index in rng.choice(class_indices, size=target, replace=False)
    ]
    rng.shuffle(selected)
    return selected, target


def write_split_manifest(base: SinfNetDataset, labels: list[str], train_indices: list[int], test_indices: list[int], balanced: list[int], output_dir: Path) -> None:
    balanced_set = set(balanced)
    train_set, test_set = set(train_indices), set(test_indices)
    path = output_dir / "split_manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "class_label", "source_group", "split", "used_in_balanced_train"])
        writer.writeheader()
        for index, (image_path, _) in enumerate(base.samples):
            relative = image_path.relative_to(DATA_ROOT).as_posix()
            writer.writerow(
                {
                    "relative_path": relative,
                    "class_label": labels[index],
                    "source_group": labels[index],
                    "split": "train" if index in train_set else "test" if index in test_set else "unassigned",
                    "used_in_balanced_train": index in balanced_set,
                }
            )


def extract_labeled_embeddings(model: torch.nn.Module, base: SinfNetDataset, labels: list[str], indices: list[int], device: torch.device):
    loader = DataLoader(
        LabeledEmbeddingDataset(base, labels, indices),
        batch_size=32,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    features, batch_labels = [], []
    with torch.inference_mode():
        for images, label_batch in loader:
            vectors = torch.nn.functional.normalize(model(images.to(device, non_blocking=True)), dim=-1)
            features.append(vectors.cpu().numpy())
            batch_labels.extend(label_batch)
    return np.concatenate(features), batch_labels


def sample_per_class(indices: list[int], labels: list[str], per_class: int, seed: int) -> list[int]:
    """Small stratified subset for the opt-in smoke run."""
    by_label: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_label[labels[index]].append(index)
    rng = np.random.default_rng(seed)
    sampled = [
        int(index)
        for values in by_label.values()
        for index in rng.choice(values, size=min(per_class, len(values)), replace=False)
    ]
    rng.shuffle(sampled)
    return sampled


def evaluate_dino_loss(model: DinoStudentTeacher, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> float:
    model.eval()
    loss_sum = 0.0
    batches = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            global_views = [view.to(device, non_blocking=True) for view in batch["global_crops"]]
            local_views = [view.to(device, non_blocking=True) for view in batch["local_crops"]]
            teacher_logits = [model.teacher(view) for view in global_views]
            student_logits = [model.student(view) for view in global_views + local_views]
            loss_sum += float(dino_loss(student_logits, teacher_logits, model.center))
            batches += 1
    return loss_sum / max(batches, 1)


def knn_metrics(train_x, train_y, test_x, test_y, k: int = KNN_K) -> dict[str, float]:
    train_classes = set(train_y)
    known = np.asarray([label in train_classes for label in test_y])
    if not known.any():
        return {"knn_accuracy": float("nan"), "knn_balanced_accuracy": float("nan"), "knn_macro_f1": float("nan"), "known_test_coverage": 0.0}

    similarities = test_x[known] @ train_x.T
    top = np.argpartition(-similarities, kth=min(k - 1, similarities.shape[1] - 1), axis=1)[:, :k]
    predictions: list[str] = []
    for row, neighbor_ids in zip(similarities, top):
        votes: dict[str, list[float]] = defaultdict(list)
        for neighbor_id in neighbor_ids:
            votes[train_y[neighbor_id]].append(float(row[neighbor_id]))
        predictions.append(max(votes, key=lambda label: (len(votes[label]), np.mean(votes[label]))))
    truth = np.asarray(test_y)[known]
    pred = np.asarray(predictions)
    return {
        "knn_accuracy": float(np.mean(truth == pred)),
        "knn_balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "knn_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "known_test_coverage": float(known.mean()),
    }


def cosine_class_metrics(embeddings: np.ndarray, labels: list[str]) -> dict[str, float]:
    if len(embeddings) < 2:
        return {"test_intra_cosine": float("nan"), "test_inter_cosine": float("nan")}
    similarities = embeddings @ embeddings.T
    upper = np.triu(np.ones(similarities.shape, dtype=bool), k=1)
    label_array = np.asarray(labels)
    same = label_array[:, None] == label_array[None, :]
    intra, inter = similarities[upper & same], similarities[upper & ~same]
    return {
        "test_intra_cosine": float(intra.mean()) if len(intra) else float("nan"),
        "test_inter_cosine": float(inter.mean()) if len(inter) else float("nan"),
    }


def save_checkpoint(model: DinoStudentTeacher, experiment: Experiment, epoch: int, path: Path) -> None:
    torch.save(
        {
            "experiment": asdict(experiment),
            "epoch": epoch,
            "student_backbone": model.student_backbone.state_dict(),
            "student_head": model.student_head.state_dict(),
            "center": model.center.detach().cpu(),
            "seed": SEED,
        },
        path,
    )


def run_experiment(
    experiment: Experiment,
    base: SinfNetDataset,
    labels: list[str],
    train_indices: list[int],
    test_indices: list[int],
    device: torch.device,
    output_dir: Path,
    smoke: bool = False,
) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    if experiment.balanced:
        used_train_indices, per_class_count = balanced_train_indices(train_indices, labels, SEED)
    else:
        used_train_indices, per_class_count = train_indices, None

    train_metric_indices = train_indices
    test_metric_indices = test_indices
    if smoke:
        used_train_indices = sample_per_class(used_train_indices, labels, per_class=2, seed=SEED)
        train_metric_indices = sample_per_class(train_indices, labels, per_class=2, seed=SEED + 1)
        test_metric_indices = sample_per_class(test_indices, labels, per_class=4, seed=SEED + 2)

    train_data = LabeledMultiCropDataset(base, labels, used_train_indices, CellMultiCrop(local_size=98))
    test_data = LabeledMultiCropDataset(base, labels, test_metric_indices, CellMultiCrop(local_size=98))
    batch_size = 4 if smoke else BATCH_SIZE
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda", drop_last=False, collate_fn=collate_multicrop,
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda", drop_last=False, collate_fn=collate_multicrop,
    )

    print(f"\n=== {experiment.name} | train images={len(used_train_indices):,} | test images={len(test_indices):,} | balance target={per_class_count} ===")
    backbone = load_dinov2_vits14(pretrained=True)
    model = DinoStudentTeacher(backbone, feature_dim=384, out_dim=2048)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=experiment.learning_rate,
        weight_decay=experiment.weight_decay,
    )
    metrics_path = output_dir / f"{experiment.name}_metrics.csv"
    checkpoint_path = output_dir / f"{experiment.name}.pth"
    if metrics_path.exists():
        metrics_path.unlink()

    def on_epoch_end(epoch: int, train_loss: float) -> None:
        # Fix the stochastic validation crops within each epoch and restore the
        # training RNG state, so evaluation does not perturb later train crops.
        rng_state = random.getstate()
        torch_rng_state = torch.random.get_rng_state()
        random.seed(SEED + epoch)
        torch.manual_seed(SEED + epoch)
        test_loss = evaluate_dino_loss(model, test_loader, device, max_batches=1 if smoke else None)
        random.setstate(rng_state)
        torch.random.set_rng_state(torch_rng_state)

        train_embeddings, train_labels = extract_labeled_embeddings(
            model.student_backbone, base, labels, train_metric_indices, device
        )
        test_embeddings, test_labels = extract_labeled_embeddings(
            model.student_backbone, base, labels, test_metric_indices, device
        )
        row = {
            "epoch": epoch,
            "train_dino_loss": train_loss,
            "test_dino_loss": test_loss,
            **knn_metrics(train_embeddings, train_labels, test_embeddings, test_labels),
            **cosine_class_metrics(test_embeddings, test_labels),
        }
        write_header = not metrics_path.exists()
        with metrics_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        save_checkpoint(model, experiment, epoch, checkpoint_path)
        print(
            f"  test loss={test_loss:.4f} | kNN macro-F1={row['knn_macro_f1']:.4f} "
            f"| balanced acc={row['knn_balanced_accuracy']:.4f} "
            f"| cosine intra/inter={row['test_intra_cosine']:.3f}/{row['test_inter_cosine']:.3f}"
        )

    run_epochs = 1 if smoke else experiment.epochs
    train_dino(
        model,
        train_loader,
        optimizer,
        device,
        epochs=run_epochs,
        on_epoch_end=on_epoch_end,
        max_batches_per_epoch=1 if smoke else None,
    )
    print(f"Saved {checkpoint_path} and {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one training batch per model on a small stratified subset and write to a separate smoke-test folder.",
    )
    args = parser.parse_args()
    output_dir = PROJECT_ROOT / "outputs" / ("dinov2_sinfnet_smoke" if args.smoke else "dinov2_sinfnet")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = SinfNetDataset(DATA_ROOT)
    paths = [path for path, _ in base.samples]
    labels = sinfnet_class_labels(DATA_ROOT, paths)
    train_indices, test_indices = split_indices(labels, SEED)
    _, min_train_class_count = balanced_train_indices(train_indices, labels, SEED)
    balanced_indices, _ = balanced_train_indices(train_indices, labels, SEED)
    write_split_manifest(base, labels, train_indices, test_indices, balanced_indices, output_dir)

    counts = Counter(labels)
    train_counts = Counter(labels[index] for index in train_indices)
    with (output_dir / "class_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_label", "all_images", "train_images", "test_images", "balanced_train_images"])
        writer.writeheader()
        for label in sorted(counts):
            writer.writerow(
                {
                    "class_label": label,
                    "all_images": counts[label],
                    "train_images": train_counts[label],
                    "test_images": sum(labels[i] == label for i in test_indices),
                    "balanced_train_images": min_train_class_count if train_counts[label] else 0,
                }
            )

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Total images: {len(base):,} | train: {len(train_indices):,} | test: {len(test_indices):,} ({len(test_indices)/len(base):.1%})")
    print(f"Classes: {len(counts)} | balanced training target: {min_train_class_count} images/class ({len(balanced_indices):,} images total)")
    print(f"Outputs: {output_dir}")
    if args.smoke:
        print("SMOKE TEST: one train batch and a small evaluation subset per model; checkpoints are not full training results.")
    else:
        print("The held-out test set is logged each epoch for monitoring; checkpoints are saved after every epoch.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for experiment in EXPERIMENTS:
        run_experiment(experiment, base, labels, train_indices, test_indices, device, output_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()
