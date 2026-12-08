# ---
# jupyter:
#   jupytext:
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

# %%
import torch
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

from data_preprocessing import CellMultiCrop, SinfNetDataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

dataset = SinfNetDataset("../data/raw/sinfnet/extracted")
cropper = CellMultiCrop()


# %%
def show(tensor, ax, title):
    image = (tensor * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")


# %%
for index in (0, len(dataset) // 2, len(dataset) - 1):
    path, boxes = dataset.samples[index]
    image = Image.open(path).convert("RGB")
    crops = cropper(image, boxes)
    views = crops["global_crops"] + crops["local_crops"]

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    titles = ["global", "global"] + [f"local {i}" for i in range(8)]
    for ax, view, title in zip(axes.flat, views, titles):
        show(view, ax, title)
    fig.suptitle(path.name)
    fig.tight_layout()
    display(fig)
    plt.close(fig)
