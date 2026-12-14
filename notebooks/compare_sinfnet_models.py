# %% [markdown]
# Compare pretrained DINOv2 and four SinfNet fine-tuning runs on one shared test split.
# Requires outputs from scripts/train_sinfnet_models.py.

# %%
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
for candidate in (PROJECT_ROOT.resolve(), *PROJECT_ROOT.resolve().parents):
    if (candidate / "src" / "data_preprocessing").is_dir() and (candidate / "data").is_dir():
        PROJECT_ROOT = candidate
        break
else:
    raise FileNotFoundError("Could not locate project root (expected src/ and data/).")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_preprocessing import SinfNetDataset
from dino_finetuning import deterministic_image_transform, load_dinov2_vits14

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dinov2_sinfnet"
ANALYSIS_DIR = OUTPUT_DIR / "comparison"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAMES = [
    "pretrained",
    "original_unbalanced",
    "generalization_unbalanced",
    "original_balanced",
    "generalization_balanced",
]
SEED = 42
MAX_TSNE_TEST_IMAGES = 500

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(f"Missing {MANIFEST_PATH}; run scripts/train_sinfnet_models.py first.")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
print(f"Device: {DEVICE}")

# %%
# Reconstruct exactly the shared test subset recorded by the training script.
with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
    manifest = list(csv.DictReader(handle))
test_rows = [row for row in manifest if row["split"] == "test"]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "sinfnet" / "extracted"
test_paths = [DATA_ROOT / row["relative_path"] for row in test_rows]
test_labels = [row["class_label"] for row in test_rows]
test_sources = [row["source_group"] for row in test_rows]
print(f"Shared test images: {len(test_paths):,} | test taxa: {len(set(test_labels)):,}")


class ImagePathDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = deterministic_image_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def get_embeddings(backbone, paths, batch_size=32):
    loader = DataLoader(ImagePathDataset(paths), batch_size=batch_size, shuffle=False, num_workers=0)
    backbone = backbone.to(DEVICE).eval()
    values = []
    with torch.inference_mode():
        for images in loader:
            vectors = torch.nn.functional.normalize(backbone(images.to(DEVICE)), dim=-1)
            values.append(vectors.cpu().numpy())
    return np.concatenate(values)


embeddings = {}
pretrained = load_dinov2_vits14(pretrained=True)
embeddings["pretrained"] = get_embeddings(pretrained, test_paths)
del pretrained

for name in MODEL_NAMES[1:]:
    checkpoint_path = OUTPUT_DIR / f"{name}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing trained model checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = load_dinov2_vits14(pretrained=False)
    backbone.load_state_dict(checkpoint["student_backbone"])
    embeddings[name] = get_embeddings(backbone, test_paths)
    del backbone, checkpoint
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

print("Embedding shapes:", {name: matrix.shape for name, matrix in embeddings.items()})

# %%
# Pairwise cosine similarity on the same held-out images for every model.
def pairwise_cosines(vectors, labels):
    similarity = vectors @ vectors.T
    upper = np.triu(np.ones(similarity.shape, dtype=bool), k=1)
    same = np.asarray(labels)[:, None] == np.asarray(labels)[None, :]
    return similarity[upper & same], similarity[upper & ~same]


similarity_rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, name in zip(axes.flat, MODEL_NAMES):
    same, different = pairwise_cosines(embeddings[name], test_labels)
    similarity_rows.append(
        {
            "model": name,
            "same_class_pairs": len(same),
            "different_class_pairs": len(different),
            "same_class_cosine_mean": float(same.mean()) if len(same) else float("nan"),
            "same_class_cosine_std": float(same.std()) if len(same) else float("nan"),
            "different_class_cosine_mean": float(different.mean()) if len(different) else float("nan"),
            "different_class_cosine_std": float(different.std()) if len(different) else float("nan"),
        }
    )
    ax.hist(same, bins=40, alpha=0.65, density=True, label="same class")
    ax.hist(different, bins=40, alpha=0.65, density=True, label="different classes")
    ax.set(title=name, xlabel="Cosine similarity", ylabel="Density")
    ax.legend(fontsize=8)
for ax in axes.flat[len(MODEL_NAMES):]:
    ax.axis("off")
fig.suptitle("Held-out test set: within- and between-class cosine similarities")
fig.tight_layout()
fig.savefig(ANALYSIS_DIR / "test_cosine_distributions.png", dpi=160)
plt.show()

with (ANALYSIS_DIR / "test_embedding_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(similarity_rows[0]))
    writer.writeheader()
    writer.writerows(similarity_rows)
for row in similarity_rows:
    print(
        f"{row['model']:28s} intra={row['same_class_cosine_mean']:.3f} "
        f"inter={row['different_class_cosine_mean']:.3f} "
        f"gap={row['same_class_cosine_mean'] - row['different_class_cosine_mean']:.3f}"
    )

# %%
# Fit one PCA to all model embeddings so each panel uses the same projection.
stacked = np.concatenate([embeddings[name] for name in MODEL_NAMES], axis=0)
pca = PCA(n_components=2, random_state=SEED)
projected = pca.fit_transform(stacked)
print(f"Joint PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

sources = sorted(set(test_sources))
source_colors = dict(zip(sources, plt.cm.tab10(np.linspace(0, 1, len(sources)))))
n_images = len(test_paths)
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for model_index, (ax, name) in enumerate(zip(axes.flat, MODEL_NAMES)):
    points = projected[model_index * n_images:(model_index + 1) * n_images]
    for source in sources:
        mask = np.asarray(test_sources) == source
        ax.scatter(points[mask, 0], points[mask, 1], s=7, alpha=0.55, color=source_colors[source], label=source)
    ax.set_title(name)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(fontsize=7, markerscale=2)
for ax in axes.flat[len(MODEL_NAMES):]:
    ax.axis("off")
fig.suptitle("Shared PCA projection of the common test set (color = SinfNet archive)")
fig.tight_layout()
fig.savefig(ANALYSIS_DIR / "test_pca_models.png", dpi=160)
plt.show()

# %%
# Joint t-SNE is expensive; sample the same test images from each model.
rng = np.random.default_rng(SEED)
selected = np.sort(rng.choice(n_images, min(n_images, MAX_TSNE_TEST_IMAGES), replace=False))
tsne_input = np.concatenate([embeddings[name][selected] for name in MODEL_NAMES], axis=0)
perplexity = min(30, max(2, (len(tsne_input) - 1) // 3))
tsne_xy = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=perplexity, random_state=SEED).fit_transform(tsne_input)
n_selected = len(selected)
selected_sources = np.asarray(test_sources)[selected]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for model_index, (ax, name) in enumerate(zip(axes.flat, MODEL_NAMES)):
    points = tsne_xy[model_index * n_selected:(model_index + 1) * n_selected]
    for source in sources:
        mask = selected_sources == source
        ax.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.6, color=source_colors[source], label=source)
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=2)
for ax in axes.flat[len(MODEL_NAMES):]:
    ax.axis("off")
fig.suptitle("Joint t-SNE of the same sampled test images (color = SinfNet archive)")
fig.tight_layout()
fig.savefig(ANALYSIS_DIR / "test_tsne_models.png", dpi=160)
plt.show()

# %%
# Plot per-epoch training and held-out metrics recorded by the training script.
def read_metrics(model_name):
    path = OUTPUT_DIR / f"{model_name}_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing metric log: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for name in MODEL_NAMES[1:]:
    rows = read_metrics(name)
    epoch = [int(row["epoch"]) for row in rows]
    axes[0, 0].plot(epoch, [float(row["train_dino_loss"]) for row in rows], marker="o", label=name)
    axes[0, 1].plot(epoch, [float(row["test_dino_loss"]) for row in rows], marker="o", label=name)
    axes[1, 0].plot(epoch, [float(row["knn_macro_f1"]) for row in rows], marker="o", label=name)
    axes[1, 1].plot(epoch, [float(row["test_intra_cosine"]) - float(row["test_inter_cosine"]) for row in rows], marker="o", label=name)
axes[0, 0].set(title="Training DINO loss", xlabel="Epoch", ylabel="Loss")
axes[0, 1].set(title="Held-out DINO loss", xlabel="Epoch", ylabel="Loss")
axes[1, 0].set(title="Test k-NN macro F1", xlabel="Epoch", ylabel="Macro F1")
axes[1, 1].set(title="Test cosine gap (same − different class)", xlabel="Epoch", ylabel="Mean cosine gap")
for ax in axes.flat:
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ANALYSIS_DIR / "training_metrics.png", dpi=160)
plt.show()

# %% [markdown]
# Source colors denote archive groups, while pairwise cosine and k-NN metrics use
# the four class labels saved in the split manifest. DINO itself is trained
# without those labels; they are used for sampling and metric evaluation only.
