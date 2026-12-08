# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# Fine-tuning DINOv2 ViT-S/14 on SinfNet and comparing image embeddings.
# Run cells from the project root (or let PROJECT_ROOT below locate the repo).
# Torch Hub downloads the official pretrained DINOv2 weights on first use.

# %%
from pathlib import Path
import sys
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

def find_project_root(start: Path) -> Path:
    """Find the repository root even when Spyder runs a cell from notebooks/."""
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "src" / "data_preprocessing").is_dir() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find project root above {start}; expected src/data_preprocessing and data/."
    )


_SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = find_project_root(_SCRIPT_DIR)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_preprocessing import CellMultiCrop, SinfNetDataset
from dino_finetuning import (
    DinoStudentTeacher,
    collate_multicrop,
    extract_embeddings,
    load_dinov2_vits14,
    save_checkpoint,
    train_dino,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SINFNET_ROOT = PROJECT_ROOT / "data" / "raw" / "sinfnet" / "extracted"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dinov2_sinfnet"
CHECKPOINT = OUTPUT_DIR / "dinov2_vits14_sinfnet.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Conservative defaults for ViT-S/14. Increase epochs/batch size if memory permits.
EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.04
NUM_WORKERS = 0  # Safe default for Spyder/Windows.
MAX_TSNE_SAMPLES = 2000

print(f"Device: {DEVICE}")
print(f"Dataset: {SINFNET_ROOT}")

# %%
# Dataset returns the two global and eight local augmented views used by DINO.
# 98 is divisible by DINOv2 ViT-S/14's 14-pixel patch size (the default 96 is not).
dataset = SinfNetDataset(SINFNET_ROOT, transform=CellMultiCrop(local_size=98))
train_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
    drop_last=False,
    collate_fn=collate_multicrop,
)
print(f"Images: {len(dataset):,} | batches per epoch: {len(train_loader):,}")

# %%
# Keep a frozen copy of the pretrained backbone for a before/after comparison.
pretrained_backbone = load_dinov2_vits14(pretrained=True).eval()
baseline_embeddings, image_paths, source_labels = extract_embeddings(
    pretrained_backbone, dataset, DEVICE, batch_size=32, num_workers=NUM_WORKERS
)
print(f"Baseline embedding matrix: {baseline_embeddings.shape}")

# %%
# DINO self-distillation: teacher sees global views; student sees global and local views.
model = DinoStudentTeacher(pretrained_backbone, feature_dim=384, out_dim=2048)
optimizer = torch.optim.AdamW(
    [parameter for parameter in model.parameters() if parameter.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)
loss_history = train_dino(model, train_loader, optimizer, DEVICE, epochs=EPOCHS)

# Save backbone and projection head so the run can be resumed or inspected later.
save_checkpoint(model, CHECKPOINT, epoch=EPOCHS, history=loss_history)
print(f"Checkpoint saved to: {CHECKPOINT}")

# %%
# Extract CLS-token embeddings from the fine-tuned student backbone.
finetuned_backbone = model.student_backbone
finetuned_embeddings, _, _ = extract_embeddings(
    finetuned_backbone, dataset, DEVICE, batch_size=32, num_workers=NUM_WORKERS
)
assert image_paths  # Preserve the same sample ordering in both embedding matrices.

# %%
# Compare cosine similarities across pairs of images from the same/different
# SinfNet source subset. Subsets are broad data-source labels, not cell classes.
def pair_similarity_summary(embeddings, labels, max_pairs=100_000):
    rng = np.random.default_rng(SEED)
    n = len(embeddings)
    left = rng.integers(0, n, size=max_pairs)
    right = rng.integers(0, n, size=max_pairs)
    keep = left != right
    left, right = left[keep], right[keep]
    same = np.asarray(labels)[left] == np.asarray(labels)[right]
    similarities = np.sum(embeddings[left] * embeddings[right], axis=1)
    return similarities[same], similarities[~same]


before_same, before_different = pair_similarity_summary(baseline_embeddings, source_labels)
after_same, after_different = pair_similarity_summary(finetuned_embeddings, source_labels)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, title, same, different in [
    (axes[0], "Pretrained DINOv2", before_same, before_different),
    (axes[1], "Fine-tuned DINOv2", after_same, after_different),
]:
    ax.hist(same, bins=40, alpha=0.65, density=True, label="same source subset")
    ax.hist(different, bins=40, alpha=0.65, density=True, label="different subsets")
    ax.set(title=title, xlabel="Cosine similarity", ylabel="Density")
    ax.legend()
fig.tight_layout()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "cosine_similarity.png", dpi=160)
plt.show()

print("Mean pair cosine similarity")
print(f"  pretrained | same subset: {before_same.mean():.3f}; different subsets: {before_different.mean():.3f}")
print(f"  fine-tuned | same subset: {after_same.mean():.3f}; different subsets: {after_different.mean():.3f}")

# %%
# A shared PCA projection makes before/after positions directly comparable.
combined = np.concatenate([baseline_embeddings, finetuned_embeddings], axis=0)
pca = PCA(n_components=2, random_state=SEED)
combined_pca = pca.fit_transform(combined)
n_images = len(baseline_embeddings)
before_pca, after_pca = combined_pca[:n_images], combined_pca[n_images:]
print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

categories = sorted(set(source_labels))
colors = plt.cm.tab10(np.linspace(0, 1, max(len(categories), 1)))
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for category, color in zip(categories, colors):
    mask = np.asarray(source_labels) == category
    axes[0].scatter(before_pca[mask, 0], before_pca[mask, 1], s=7, alpha=0.55, color=color, label=category)
    axes[1].scatter(after_pca[mask, 0], after_pca[mask, 1], s=7, alpha=0.55, color=color, label=category)
axes[0].set_title("Pretrained DINOv2 · PCA")
axes[1].set_title("Fine-tuned DINOv2 · PCA")
for ax in axes:
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(markerscale=2, fontsize=8)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "pca_before_after.png", dpi=160)
plt.show()

# %%
# t-SNE is quadratic, so fit it to the same deterministic subset of images from
# both models, stacked together. Keeping the two embeddings in one fit helps
# compare their relative neighborhoods (axes themselves have no fixed meaning).
if len(baseline_embeddings) > MAX_TSNE_SAMPLES:
    selected = np.sort(np.random.default_rng(SEED).choice(len(baseline_embeddings), MAX_TSNE_SAMPLES, replace=False))
else:
    selected = np.arange(len(baseline_embeddings))
tsne_input = np.concatenate([baseline_embeddings[selected], finetuned_embeddings[selected]], axis=0)
perplexity = min(30, max(2, (len(tsne_input) - 1) // 3))
tsne_xy = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=perplexity, random_state=SEED).fit_transform(tsne_input)
n_selected = len(selected)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
selected_labels = np.asarray(source_labels)[selected]
for category, color in zip(categories, colors):
    mask = selected_labels == category
    axes[0].scatter(tsne_xy[:n_selected][mask, 0], tsne_xy[:n_selected][mask, 1], s=8, alpha=0.6, color=color, label=category)
    axes[1].scatter(tsne_xy[n_selected:][mask, 0], tsne_xy[n_selected:][mask, 1], s=8, alpha=0.6, color=color, label=category)
axes[0].set_title("Pretrained DINOv2 · t-SNE")
axes[1].set_title("Fine-tuned DINOv2 · t-SNE")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=2, fontsize=8)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "tsne_before_after.png", dpi=160)
plt.show()

# %% [markdown]
# The subset colors indicate the source archive group (amoeba, cells, etc.), not
# verified organism labels. Cell-level classes need to be evaluated against the
# relevant SinfNet annotations before interpreting these clusters biologically.
