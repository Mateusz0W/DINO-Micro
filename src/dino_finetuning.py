"""Reusable DINO-style self-distillation and embedding utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOHead(nn.Module):
    """Projection head that maps ViT features to DINO prototype logits."""

    def __init__(self, in_features: int, hidden_dim: int = 2048, out_dim: int = 2048) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(hidden_dim, out_dim, bias=False)
        )
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad_(False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.last_layer(self.mlp(features))


class DinoStudentTeacher(nn.Module):
    """Small ViT-S/14 student and EMA teacher with DINO prototype heads."""

    def __init__(self, backbone: nn.Module, feature_dim: int = 384, out_dim: int = 2048) -> None:
        super().__init__()
        self.student_backbone = backbone
        self.student_head = DINOHead(feature_dim, out_dim=out_dim)
        self.teacher_backbone = copy.deepcopy(backbone)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.teacher_backbone.requires_grad_(False)
        self.teacher_head.requires_grad_(False)
        self.register_buffer("center", torch.zeros(1, out_dim))

    def student(self, images: torch.Tensor) -> torch.Tensor:
        return self.student_head(self.student_backbone(images))

    @torch.no_grad()
    def teacher(self, images: torch.Tensor) -> torch.Tensor:
        return self.teacher_head(self.teacher_backbone(images))

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        for student, teacher in zip(self.student_backbone.parameters(), self.teacher_backbone.parameters()):
            teacher.lerp_(student, 1.0 - momentum)
        for student, teacher in zip(self.student_head.parameters(), self.teacher_head.parameters()):
            teacher.lerp_(student, 1.0 - momentum)

    @torch.no_grad()
    def update_center(self, teacher_logits: torch.Tensor, momentum: float = 0.9) -> None:
        batch_center = teacher_logits.mean(dim=0, keepdim=True)
        self.center.mul_(momentum).add_(batch_center, alpha=1.0 - momentum)


def load_dinov2_vits14(pretrained: bool = True) -> nn.Module:
    """Load the compact official DINOv2 ViT-S/14 backbone from Torch Hub."""
    return torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14",
        pretrained=pretrained,
        trust_repo=True,
    )


def dino_loss(
    student_logits: list[torch.Tensor],
    teacher_logits: list[torch.Tensor],
    center: torch.Tensor,
    student_temperature: float = 0.1,
    teacher_temperature: float = 0.04,
) -> torch.Tensor:
    """Cross-view DINO loss; each teacher global view predicts other views."""
    student_log_probs = [F.log_softmax(logits / student_temperature, dim=-1) for logits in student_logits]
    teacher_probs = [F.softmax((logits - center) / teacher_temperature, dim=-1) for logits in teacher_logits]
    losses = [
        -(target * student_log_probs[student_index]).sum(dim=-1).mean()
        for teacher_index, target in enumerate(teacher_probs)
        for student_index in range(len(student_log_probs))
        if student_index != teacher_index
    ]
    return torch.stack(losses).mean()


def _move_views(batch: dict[str, list[torch.Tensor]], key: str, device: torch.device) -> list[torch.Tensor]:
    return [view.to(device, non_blocking=True) for view in batch[key]]


def collate_multicrop(samples) -> dict[str, list]:
    """Stack each crop position and omit the dataset's duplicate teacher alias."""
    crop_dicts = [sample[0] for sample in samples]
    batch = {
        key: [torch.stack([item[key][view_index] for item in crop_dicts]) for view_index in range(len(crop_dicts[0][key]))]
        for key in ("global_crops", "local_crops")
    }
    if isinstance(samples[0][1], str):
        batch["labels"] = [sample[1] for sample in samples]
    return batch


def train_dino(
    model: DinoStudentTeacher,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    teacher_temperature: float = 0.04,
    teacher_momentum: float = 0.996,
    center_momentum: float = 0.9,
    on_epoch_end: Callable[[int, float], None] | None = None,
    max_batches_per_epoch: int | None = None,
) -> list[float]:
    """Train the student on multi-crop batches and update the teacher by EMA."""
    model.to(device)
    history: list[float] = []
    steps_per_epoch = len(loader) if max_batches_per_epoch is None else min(len(loader), max_batches_per_epoch)
    total_steps = max(epochs * steps_per_epoch, 1)
    step = 0
    for epoch in range(epochs):
        model.train()
        model.teacher_backbone.eval()
        model.teacher_head.eval()
        epoch_loss = 0.0
        batches_seen = 0
        for batch_index, batch in enumerate(loader):
            if max_batches_per_epoch is not None and batch_index >= max_batches_per_epoch:
                break
            global_views = _move_views(batch, "global_crops", device)
            local_views = _move_views(batch, "local_crops", device)
            with torch.no_grad():
                teacher_logits = [model.teacher(view) for view in global_views]
            student_logits = [model.student(view) for view in global_views + local_views]
            loss = dino_loss(student_logits, teacher_logits, model.center, teacher_temperature=teacher_temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            progress = step / total_steps
            momentum = 1.0 - (1.0 - teacher_momentum) * (0.5 * (1.0 + np.cos(np.pi * progress)))
            model.update_teacher(float(momentum))
            model.update_center(torch.cat(teacher_logits), center_momentum)
            epoch_loss += float(loss.detach())
            batches_seen += 1
            step += 1
        mean_loss = epoch_loss / max(batches_seen, 1)
        history.append(mean_loss)
        print(f"Epoch {epoch + 1}/{epochs} | DINO loss: {mean_loss:.4f}")
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, mean_loss)
    return history


def deterministic_image_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(size + 32),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def extract_embeddings(
    backbone: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Extract normalized CLS embeddings and source-subset labels from SinfNet."""
    transform = deterministic_image_transform()

    class EmbeddingDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(dataset)

        def __getitem__(self, index):
            path, _ = dataset.samples[index]
            from PIL import Image

            with Image.open(path) as image:
                tensor = transform(image.convert("RGB"))
            rel = Path(path).relative_to(dataset.root)
            label = rel.parts[0] if len(rel.parts) > 1 else "SinfNet"
            return tensor, str(path), label

    loader = DataLoader(EmbeddingDataset(), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    # Move parameters outside inference_mode: CUDA copies created inside it are
    # inference tensors and cannot later participate in autograd fine-tuning.
    backbone = backbone.to(device).eval()
    embeddings: list[np.ndarray] = []
    paths: list[str] = []
    labels: list[str] = []
    for images, batch_paths, batch_labels in loader:
        with torch.inference_mode():
            features = F.normalize(backbone(images.to(device, non_blocking=True)), dim=-1)
        embeddings.append(features.cpu().numpy())
        paths.extend(batch_paths)
        labels.extend(batch_labels)
    return np.concatenate(embeddings), paths, labels


def save_checkpoint(model: DinoStudentTeacher, path: str | Path, epoch: int, history: Iterable[float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "student_backbone": model.student_backbone.state_dict(),
            "student_head": model.student_head.state_dict(),
            "history": list(history),
        },
        path,
    )
