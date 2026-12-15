"""DINOv2-style self-distillation (DINO + iBOT + KoLeo) for small-batch fine-tuning.

Zmiany względem wersji 1 (patrz komentarze [FIX-n]):
  [FIX-1] Cel teachera: centrowanie EMA (domyślnie) zamiast Sinkhorna na batchu 16.
          Sinkhorn zostaje jako opcja (target_mode="sinkhorn") dla dużych batchy.
  [FIX-2] Rozgrzewka głowic przy zamrożonym backbone'ie (head_warmup_epochs).
  [FIX-3] Zamrożenie ostatniej warstwy głowicy faktycznie działa (weight_norm).
  [FIX-4] KoLeo liczone osobno dla każdego widoku globalnego.
  [FIX-5] Poprawne wykrywanie bf16 (T4 nie ma natywnego bf16).
  [FIX-6] Diagnostyka (entropia / max-prob celu), callback ewaluacji co epokę.
  [FIX-7] Ewaluacyjna transformacja bez center-cropa; opcjonalny sampler zbalansowany po subsetach.
"""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class DINOHead(nn.Module):
    """Projection head (MLP -> bottleneck -> L2 norm -> weight_norm linear)."""

    def __init__(
        self,
        in_features: int,
        out_dim: int = 4096,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        nlayers: int = 3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_features, hidden_dim), nn.GELU()]
        for _ in range(nlayers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, bottleneck_dim))
        self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)

        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad_(False)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.mlp(features)
        eps = 1e-6 if x.dtype == torch.float16 else 1e-12
        x = F.normalize(x, dim=-1, p=2, eps=eps)
        return self.last_layer(x)

    @property
    def out_dim(self) -> int:
        return self.last_layer.out_features


def freeze_last_layer_grads(head: DINOHead) -> None:
    """[FIX-3] Wyzeruj gradienty *prawdziwych* parametrów last_layer.

    Przy weight_norm `last_layer.weight` jest tensorem obliczanym (non-leaf), więc jego
    `.grad` jest zawsze None. Parametry to `parametrizations.weight.original0/original1`.
    """
    for p in head.last_layer.parameters():
        p.grad = None


class DinoStudentTeacher(nn.Module):
    """Student i EMA-teacher z osobnymi głowicami CLS (DINO) i patch (iBOT)."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int = 384,
        out_dim: int = 4096,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
    ) -> None:
        super().__init__()
        self.student_backbone = copy.deepcopy(backbone)
        self.student_head = DINOHead(
            feature_dim, out_dim=out_dim, hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim
        )
        self.student_ibot_head = DINOHead(
            feature_dim, out_dim=out_dim, hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim
        )

        self.teacher_backbone = copy.deepcopy(self.student_backbone)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.teacher_ibot_head = copy.deepcopy(self.student_ibot_head)

        self.teacher_backbone.requires_grad_(False)
        self.teacher_head.requires_grad_(False)
        self.teacher_ibot_head.requires_grad_(False)

    def forward_student_features(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        return self.student_backbone.forward_features(images, masks=masks)

    @torch.no_grad()
    def forward_teacher_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.teacher_backbone.forward_features(images, masks=None)

    @torch.no_grad()
    def update_teacher(self, momentum: float, update_backbone: bool = True) -> None:
        pairs = [
            (self.student_head, self.teacher_head),
            (self.student_ibot_head, self.teacher_ibot_head),
        ]
        if update_backbone:
            pairs.insert(0, (self.student_backbone, self.teacher_backbone))
        for student_mod, teacher_mod in pairs:
            for student_p, teacher_p in zip(student_mod.parameters(), teacher_mod.parameters()):
                teacher_p.lerp_(student_p, 1.0 - momentum)


# --------------------------------------------------------------------------- #
# Losses / targets
# --------------------------------------------------------------------------- #
class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko regularizer (jak w oficjalnym DINOv2)."""

    def __init__(self) -> None:
        super().__init__()
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    def forward(self, student_cls_features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        if student_cls_features.shape[0] < 2:
            return student_cls_features.new_zeros(())
        z = F.normalize(student_cls_features.float(), eps=eps, p=2, dim=-1)
        dots = torch.mm(z, z.t())
        dots.view(-1)[:: (z.shape[0] + 1)].fill_(-1.0)
        _, nn_indices = torch.max(dots, dim=1)
        distances = self.pdist(z, z[nn_indices])
        return -torch.log(distances + eps).mean()


class EMACenter:
    """[FIX-1] Wykładnicza średnia logitów teachera (centrowanie DINOv1) - niezależna od rozmiaru batcha."""

    def __init__(self, dim: int, momentum: float, device: torch.device) -> None:
        self.momentum = momentum
        self.center = torch.zeros(1, dim, device=device)

    @torch.no_grad()
    def update(self, logits: torch.Tensor) -> None:
        if logits.numel() == 0:
            return
        batch_mean = logits.float().mean(dim=0, keepdim=True)
        self.center.mul_(self.momentum).add_(batch_mean, alpha=1.0 - self.momentum)


@torch.no_grad()
def sinkhorn_knopp_teacher(
    teacher_logits: torch.Tensor, teacher_temp: float, n_iterations: int = 3
) -> torch.Tensor:
    """Sinkhorn-Knopp. UWAGA: przy małym batchu B ≪ K ogranicza max p celu do ~B/K."""
    teacher_logits = teacher_logits.float()
    Q = torch.exp(teacher_logits / teacher_temp).t()  # (K, B)
    B = Q.shape[1]
    K = Q.shape[0]
    Q /= torch.sum(Q)
    for _ in range(n_iterations):
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    Q *= B
    return Q.t()


@torch.no_grad()
def make_targets(
    logits_list: list[torch.Tensor],
    temp: float,
    mode: str,
    center: EMACenter | None,
) -> list[torch.Tensor]:
    """Rozkłady docelowe teachera. Puste tensory (brak zamaskowanych tokenów) przechodzą bez zmian."""
    targets: list[torch.Tensor] = []
    for logits in logits_list:
        if logits.numel() == 0:
            targets.append(logits.float())
        elif mode == "sinkhorn":
            targets.append(sinkhorn_knopp_teacher(logits, temp))
        elif mode == "centering":
            assert center is not None
            targets.append(F.softmax((logits.float() - center.center) / temp, dim=-1))
        else:
            raise ValueError(f"Unknown target_mode: {mode}")
    return targets


def dino_loss(
    student_logits: list[torch.Tensor],
    teacher_probs: list[torch.Tensor],
    student_temp: float = 0.1,
) -> torch.Tensor:
    """Cross-view CLS loss: teacher global i  vs  wszystkie widoki studenta poza i-tym globalnym."""
    student_log_probs = [F.log_softmax(l.float() / student_temp, dim=-1) for l in student_logits]
    losses = [
        -(target * student_log_probs[s_idx]).sum(dim=-1).mean()
        for t_idx, target in enumerate(teacher_probs)
        for s_idx in range(len(student_log_probs))
        if s_idx != t_idx
    ]
    return torch.stack(losses).mean()


def ibot_patch_loss(
    student_patch_logits: list[torch.Tensor],
    teacher_patch_probs: list[torch.Tensor],
    student_temp: float = 0.1,
) -> torch.Tensor:
    """Masked patch loss (iBOT), dopasowany per widok globalny."""
    losses: list[torch.Tensor] = []
    for s_logits, t_probs in zip(student_patch_logits, teacher_patch_probs):
        if s_logits.numel() == 0:
            continue
        log_probs = F.log_softmax(s_logits.float() / student_temp, dim=-1)
        losses.append(-(t_probs * log_probs).sum(dim=-1).mean())
    if not losses:
        return student_patch_logits[0].new_zeros(())
    return torch.stack(losses).mean()


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
class BlockMaskGenerator:
    """Prostokątne maski patchy dla iBOT."""

    def __init__(
        self,
        mask_sample_prob: float = 0.5,
        mask_ratio_range: tuple[float, float] = (0.1, 0.5),
        min_aspect: float = 0.3,
    ) -> None:
        self.mask_sample_prob = mask_sample_prob
        self.mask_ratio_range = mask_ratio_range
        self.log_aspect_ratio = (math.log(min_aspect), math.log(1.0 / min_aspect))

    def _single_mask(self, grid_h: int, grid_w: int, num_masking_patches: int) -> np.ndarray:
        mask = np.zeros((grid_h, grid_w), dtype=bool)
        mask_count = 0
        for _ in range(10):
            if mask_count >= num_masking_patches:
                break
            delta = num_masking_patches - mask_count
            target_area = random.uniform(1, delta)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < h < grid_h and 0 < w < grid_w:
                top = random.randint(0, grid_h - h)
                left = random.randint(0, grid_w - w)
                num_masked = mask[top : top + h, left : left + w].sum()
                if 0 < h * w - num_masked <= delta:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if not mask[i, j]:
                                mask[i, j] = True
                                mask_count += 1
        return mask.reshape(-1)

    def __call__(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        num_patches = grid_h * grid_w
        n_masked_samples = int(round(batch_size * self.mask_sample_prob))
        if n_masked_samples == 0:
            return torch.zeros((batch_size, num_patches), dtype=torch.bool, device=device)

        ratios = np.linspace(self.mask_ratio_range[0], self.mask_ratio_range[1], n_masked_samples + 1)
        masks_list: list[np.ndarray] = []
        for i in range(n_masked_samples):
            ratio = random.uniform(float(ratios[i]), float(ratios[i + 1]))
            target_patches = max(1, int(round(num_patches * ratio)))
            masks_list.append(self._single_mask(grid_h, grid_w, target_patches))
        for _ in range(batch_size - n_masked_samples):
            masks_list.append(np.zeros(num_patches, dtype=bool))

        random.shuffle(masks_list)
        return torch.from_numpy(np.stack(masks_list)).to(device=device, non_blocking=True)


# --------------------------------------------------------------------------- #
# Loading / data helpers
# --------------------------------------------------------------------------- #
def load_dinov2_vits14(pretrained: bool = True) -> nn.Module:
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained, trust_repo=True)


def _move_views(batch: dict[str, list[torch.Tensor]], key: str, device: torch.device) -> list[torch.Tensor]:
    return [view.to(device, non_blocking=True) for view in batch[key]]


def collate_multicrop(samples) -> dict[str, list[torch.Tensor]]:
    crop_dicts = [sample[0] for sample in samples]
    return {
        key: [torch.stack([item[key][i] for item in crop_dicts]) for i in range(len(crop_dicts[0][key]))]
        for key in ("global_crops", "local_crops")
    }


def list_sinfnet_subsets(dataset: Dataset) -> list[str]:
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    return sorted(
        {
            Path(p).relative_to(base.root).parts[0]
            for p, _ in base.samples
            if len(Path(p).relative_to(base.root).parts) > 1
        }
    )


def select_sinfnet_subset(dataset: Dataset, subsets: str | Sequence[str] | None = None) -> Dataset:
    if subsets is None:
        return dataset
    selected = {subsets} if isinstance(subsets, str) else set(subsets)
    if not selected:
        return dataset
    available = set(list_sinfnet_subsets(dataset))
    unknown = sorted(selected - available)
    if unknown:
        raise ValueError(f"Unknown SinfNet subset(s): {unknown}. Available: {sorted(available)}")
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    source_indices = dataset.indices if isinstance(dataset, Subset) else range(len(base))
    filtered = [
        idx for idx in source_indices
        if Path(base.samples[idx][0]).relative_to(base.root).parts[0] in selected
    ]
    if not filtered:
        raise ValueError(f"No samples matched subsets={sorted(selected)}")
    return Subset(base, filtered)


def subset_balanced_sampler(dataset: Dataset, power: float = 0.5) -> WeightedRandomSampler:
    """[FIX-7] Sampler wyrównujący udział subsetów. power=0 -> brak, 0.5 -> częściowo, 1 -> pełne wyrównanie.

    Użycie: DataLoader(dataset, sampler=subset_balanced_sampler(dataset), shuffle=False, ...)
    """
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    indices = list(dataset.indices) if isinstance(dataset, Subset) else list(range(len(base)))
    names = [Path(base.samples[i][0]).relative_to(base.root).parts[0] for i in indices]
    counts = Counter(names)
    weights = [1.0 / (counts[n] ** power) for n in names]
    return WeightedRandomSampler(weights, num_samples=len(indices), replacement=True)


# --------------------------------------------------------------------------- #
# Optimizer groups / schedules
# --------------------------------------------------------------------------- #
def build_param_groups(
    model: DinoStudentTeacher,
    base_lr: float,
    head_lr_multiplier: float = 10.0,
    weight_decay: float = 0.04,
    layer_decay: float = 0.75,
) -> list[dict]:
    """Layer-wise LR decay, zero WD dla 1D/norm/bias. Wywołaj PRZED train_dino (zanim backbone zostanie zamrożony)."""
    backbone = model.student_backbone
    num_layers = len(backbone.blocks)
    groups: dict[tuple[float, float], dict] = {}

    def _get_layer_scale(name: str) -> float:
        if name.startswith(("student_head.", "student_ibot_head.")):
            return head_lr_multiplier
        if name.startswith("student_backbone.blocks."):
            block_id = int(name.split(".")[2])
            return layer_decay ** (num_layers - block_id)
        if name.startswith("student_backbone.norm."):
            return 1.0
        return layer_decay ** (num_layers + 1)

    def _is_no_decay(name: str, param: nn.Parameter) -> bool:
        return (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(t in name for t in ("norm", "cls_token", "pos_embed", "mask_token", "register_tokens"))
        )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr_scale = _get_layer_scale(name)
        wd_scale = 0.0 if _is_no_decay(name, param) else 1.0
        key = (lr_scale, wd_scale)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": base_lr * lr_scale,
                "weight_decay": weight_decay * wd_scale,
                "lr_scale": lr_scale,
                "wd_scale": wd_scale,
            }
        groups[key]["params"].append(param)
    return list(groups.values())


def _cosine_schedule(step: int, total_steps: int, start: float, end: float, warmup_steps: int = 0) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return start * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return end
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_dino(
    model: DinoStudentTeacher,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    base_lr: float = 5e-5,
    min_lr: float = 1e-6,
    weight_decay: float = 0.04,
    weight_decay_end: float = 0.2,
    warmup_teacher_temp: float = 0.04,
    teacher_temp: float = 0.04,
    student_temp: float = 0.1,
    teacher_momentum: float = 0.994,
    ibot_loss_weight: float = 1.0,
    koleo_loss_weight: float = 0.1,
    clip_grad: float = 3.0,
    freeze_last_layer_epochs: int = 1,
    head_warmup_epochs: int = 2,
    target_mode: str = "centering",
    center_momentum: float = 0.9,
    mask_sample_prob: float = 0.5,
    mask_ratio_range: tuple[float, float] = (0.1, 0.5),
    epoch_callback: Callable[[int, DinoStudentTeacher], dict | None] | None = None,
    eval_every: int = 1,
) -> list[dict[str, float]]:
    """Trening DINO(CLS) + iBOT(patch) + KoLeo z EMA teacherem.

    target_mode="centering": teacher_temp ~0.04 (stała), center_momentum 0.9 - zalecane przy batchu < 64.
    target_mode="sinkhorn":  zalecane tylko przy batchu >= ~512; ustaw wtedy teacher_temp=0.07.
    head_warmup_epochs:      przez tyle epok trenowane są tylko głowice (backbone zamrożony) [FIX-2].
    epoch_callback(epoch, model) -> dict | None: np. kNN na etykietach; wyniki trafiają do history.
    """
    model.to(device)
    koleo_fn = KoLeoLoss()
    mask_gen = BlockMaskGenerator(mask_sample_prob=mask_sample_prob, mask_ratio_range=mask_ratio_range)

    patch_size = model.student_backbone.patch_embed.patch_size[0]
    cls_dim = model.teacher_head.out_dim
    patch_dim = model.teacher_ibot_head.out_dim
    center_cls = EMACenter(cls_dim, center_momentum, device)
    center_patch = EMACenter(patch_dim, center_momentum, device)

    total_steps = max(epochs * len(loader), 1)
    warmup_steps = max(1, int(0.1 * total_steps))
    temp_warmup_steps = max(1, int(0.25 * total_steps))
    freeze_steps = freeze_last_layer_epochs * len(loader)

    # [FIX-5] bf16 tylko na GPU z natywnym wsparciem (sm >= 80). T4 (sm75) -> fp16 + GradScaler.
    use_amp = device.type == "cuda"
    bf16_native = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if bf16_native else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    print(f"AMP: enabled={use_amp}, dtype={amp_dtype}, target_mode={target_mode}, "
          f"steps={total_steps}, head_warmup_epochs={head_warmup_epochs}")

    history: list[dict[str, float]] = []
    step = 0

    for epoch in range(epochs):
        model.train()
        model.teacher_backbone.eval()
        model.teacher_head.eval()
        model.teacher_ibot_head.eval()

        train_backbone = epoch >= head_warmup_epochs
        model.student_backbone.requires_grad_(train_backbone)  # [FIX-2]

        sums = {"total": 0.0, "dino": 0.0, "ibot": 0.0, "koleo": 0.0, "t_entropy": 0.0, "t_maxp": 0.0}

        for batch in loader:
            lr = _cosine_schedule(step, total_steps, base_lr, min_lr, warmup_steps=warmup_steps)
            wd = _cosine_schedule(step, total_steps, weight_decay, weight_decay_end)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
                group["weight_decay"] = wd * group.get("wd_scale", 1.0)

            curr_teacher_temp = warmup_teacher_temp + (teacher_temp - warmup_teacher_temp) * min(
                step / temp_warmup_steps, 1.0
            )

            global_views = _move_views(batch, "global_crops", device)
            local_views = _move_views(batch, "local_crops", device)
            b_size, _, img_h, img_w = global_views[0].shape
            grid_h, grid_w = img_h // patch_size, img_w // patch_size
            global_masks = [mask_gen(b_size, grid_h, grid_w, device) for _ in global_views]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                # ---------------- teacher ----------------
                with torch.no_grad():
                    t_cls: list[torch.Tensor] = []
                    t_patch: list[torch.Tensor] = []
                    for view, mask in zip(global_views, global_masks):
                        t_out = model.forward_teacher_features(view)
                        t_cls.append(model.teacher_head(t_out["x_norm_clstoken"]))
                        if mask.any():
                            t_patch.append(model.teacher_ibot_head(t_out["x_norm_patchtokens"][mask]))
                        else:
                            t_patch.append(t_cls[0].new_zeros((0, patch_dim)))
                    t_cls_probs = make_targets(t_cls, curr_teacher_temp, target_mode, center_cls)
                    t_patch_probs = make_targets(t_patch, curr_teacher_temp, target_mode, center_patch)

                # ---------------- student ----------------
                s_cls: list[torch.Tensor] = []
                s_patch: list[torch.Tensor] = []
                s_global_cls_feats: list[torch.Tensor] = []
                for view, mask in zip(global_views, global_masks):
                    s_out = model.forward_student_features(view, masks=mask if mask.any() else None)
                    cls_feat = s_out["x_norm_clstoken"]
                    s_global_cls_feats.append(cls_feat)
                    s_cls.append(model.student_head(cls_feat))
                    if mask.any():
                        s_patch.append(model.student_ibot_head(s_out["x_norm_patchtokens"][mask]))
                    else:
                        s_patch.append(s_cls[0].new_zeros((0, patch_dim)))

                if local_views:  # jeden forward dla wszystkich lokalnych crop-ów
                    s_local = model.forward_student_features(torch.cat(local_views, dim=0), masks=None)
                    local_logits = model.student_head(s_local["x_norm_clstoken"])
                    s_cls.extend(local_logits.chunk(len(local_views), dim=0))

                loss_dino = dino_loss(s_cls, t_cls_probs, student_temp=student_temp)
                loss_ibot = ibot_patch_loss(s_patch, t_patch_probs, student_temp=student_temp)
                if koleo_loss_weight > 0:  # [FIX-4] osobno dla każdego widoku globalnego
                    loss_koleo = torch.stack([koleo_fn(f) for f in s_global_cls_feats]).mean()
                else:
                    loss_koleo = loss_dino.new_zeros(())
                loss = loss_dino + ibot_loss_weight * loss_ibot + koleo_loss_weight * loss_koleo

            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                params_with_grad = [p for p in model.parameters() if p.grad is not None]
                if params_with_grad:
                    torch.nn.utils.clip_grad_norm_(params_with_grad, max_norm=clip_grad)
            if step < freeze_steps:  # [FIX-3]
                for head in (model.student_head, model.student_ibot_head):
                    freeze_last_layer_grads(head)

            scaler.step(optimizer)
            scaler.update()

            progress = step / total_steps
            momentum = 1.0 - (1.0 - teacher_momentum) * (0.5 * (1.0 + math.cos(math.pi * progress)))
            model.update_teacher(momentum, update_backbone=train_backbone)

            # centra aktualizujemy PO obliczeniu celów (cele używają centrum z poprzedniego kroku)
            center_cls.update(torch.cat(t_cls, dim=0))
            center_patch.update(torch.cat(t_patch, dim=0))

            with torch.no_grad():
                p0 = t_cls_probs[0]
                sums["t_entropy"] += float(-(p0 * p0.clamp_min(1e-12).log()).sum(-1).mean())
                sums["t_maxp"] += float(p0.max(dim=-1).values.mean())
            sums["total"] += float(loss.detach())
            sums["dino"] += float(loss_dino.detach())
            sums["ibot"] += float(loss_ibot.detach())
            sums["koleo"] += float(loss_koleo.detach())
            step += 1

        n_batches = max(len(loader), 1)
        stats = {k: v / n_batches for k, v in sums.items()}
        line = (
            f"Epoch {epoch + 1}/{epochs} | total {stats['total']:.4f} "
            f"(dino {stats['dino']:.4f}, ibot {stats['ibot']:.4f}, koleo {stats['koleo']:.4f}) "
            f"| teacher H={stats['t_entropy']:.2f}/{math.log(cls_dim):.2f} maxp={stats['t_maxp']:.3f}"
            f"{'' if train_backbone else ' | [head warmup]'}"
        )
        if epoch_callback is not None and ((epoch + 1) % eval_every == 0 or epoch + 1 == epochs):
            extra = epoch_callback(epoch + 1, model) or {}
            stats.update({k: float(v) for k, v in extra.items()})
            line += " | " + ", ".join(f"{k}={v:.3f}" for k, v in extra.items())
        history.append(stats)
        print(line)

    model.student_backbone.requires_grad_(True)
    return history


# --------------------------------------------------------------------------- #
# Embeddings / checkpoints
# --------------------------------------------------------------------------- #
def deterministic_image_transform(size: int = 224, mode: str = "resize") -> transforms.Compose:
    """[FIX-7] mode='resize' (cały obraz -> size x size, bez ucinania brzegów) lub 'center_crop' (stare zachowanie)."""
    if mode == "resize":
        spatial = [transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC)]
    elif mode == "center_crop":
        spatial = [
            transforms.Resize(size + 32, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
        ]
    else:
        raise ValueError(mode)
    return transforms.Compose(spatial + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def extract_embeddings(
    backbone: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
    size: int = 224,
    mode: str = "resize",
) -> tuple[np.ndarray, list[str], list[str]]:
    """Znormalizowane embeddingi CLS całych obrazów (SinfNetDataset lub Subset)."""
    transform = deterministic_image_transform(size, mode)
    base_dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    subset_indices = list(dataset.indices) if isinstance(dataset, Subset) else list(range(len(base_dataset)))

    class EmbeddingDataset(Dataset):
        def __len__(self) -> int:
            return len(subset_indices)

        def __getitem__(self, index: int):
            path, _ = base_dataset.samples[subset_indices[index]]
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB"))
            rel = Path(path).relative_to(base_dataset.root)
            label = rel.parts[0] if len(rel.parts) > 1 else "SinfNet"
            return tensor, str(path), label

    loader = DataLoader(EmbeddingDataset(), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    backbone = backbone.to(device).eval()
    embeddings: list[np.ndarray] = []
    paths: list[str] = []
    labels: list[str] = []
    for images, batch_paths, batch_labels in loader:
        with torch.inference_mode():
            feats = F.normalize(backbone(images.to(device, non_blocking=True)).float(), dim=-1)
        embeddings.append(feats.cpu().numpy())
        paths.extend(batch_paths)
        labels.extend(batch_labels)
    return np.concatenate(embeddings), paths, labels


def save_checkpoint(
    model: DinoStudentTeacher,
    path: str | Path,
    epoch: int,
    history: Iterable[dict[str, float]],
    subsets: Sequence[str] | None = None,
    config: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "subsets": list(subsets) if subsets is not None else "all",
            "config": config or {},
            "student_backbone": model.student_backbone.state_dict(),
            "student_head": model.student_head.state_dict(),
            "student_ibot_head": model.student_ibot_head.state_dict(),
            "teacher_backbone": model.teacher_backbone.state_dict(),
            "teacher_head": model.teacher_head.state_dict(),
            "teacher_ibot_head": model.teacher_ibot_head.state_dict(),
            "history": list(history),
        },
        path,
    )
