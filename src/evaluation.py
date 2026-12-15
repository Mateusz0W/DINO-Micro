"""Ewaluacja embeddingów na SinfNet z prawdziwymi etykietami (nie tylko nazwa subsetu).

"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EvalItem:
    path: str
    box: tuple[int, int, int, int] | None  # x, y, w, h; None = cały obraz
    label: str
    group: str  # identyfikator obrazu źródłowego (do GroupKFold)
    subset: str


# --------------------------------------------------------------------------- #
# Etykiety
# --------------------------------------------------------------------------- #
def inspect_labels(root: str | Path, max_values: int = 15) -> None:
    """Wypisz klucze i wartości `region_attributes` z każdego Object.csv - wybierz z nich `label_key`."""
    root = Path(root)
    for csv_path in sorted(p for p in root.rglob("*.csv") if _is_object_csv(p)):
        counter: Counter = Counter()
        with csv_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    attrs = json.loads(row.get("region_attributes") or "{}")
                except json.JSONDecodeError:
                    continue
                if isinstance(attrs, dict):
                    for k, v in attrs.items():
                        counter[(k, str(v))] += 1
        print(f"\n{csv_path.relative_to(root)}  ({sum(counter.values())} adnotacji)")
        for (k, v), n in counter.most_common(max_values):
            print(f"   {k!r}: {v!r}  x{n}")


def inspect_layout(root: str | Path, depth: int = 2) -> None:
    """Pokaż strukturę katalogów i liczbę obrazów (przydatne dla subsetów klasyfikacyjnych z etykietą = folder)."""
    root = Path(root)
    counts: Counter = Counter()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            counts[p.parent.relative_to(root).parts[:depth]] += 1
    for parts, n in sorted(counts.items()):
        print(f"{'/'.join(parts) or '.':60s} {n}")


def _row_label(row: dict, label_key: str | None) -> str | None:
    """Etykieta z `region_attributes` (VIA).

    SinfNet zapisuje klasę jako KLUCZ z pustą wartością, np. {"Volvox": ""}. Dlatego:
      * label_key podany -> wartość tego klucza (a gdy pusta - nazwa klucza, jeśli klucz istnieje),
      * label_key=None   -> pierwsza para: niepusta wartość, a gdy pusta - nazwa klucza.
    """
    try:
        attrs = json.loads(row.get("region_attributes") or "{}")
    except json.JSONDecodeError:
        return None
    if not isinstance(attrs, dict) or not attrs:
        return None
    if label_key is not None:
        if label_key not in attrs:
            return None
        key, value = label_key, attrs[label_key]
    else:
        key, value = next(iter(attrs.items()))
    if isinstance(value, (dict, list, bool)) or value in (None, ""):
        return str(key)
    return str(value)


def _is_object_csv(p: Path) -> bool:
    """Object.csv, Train_Object.csv, Tests_Object.csv... (bez *Semantic* i Biomasses)."""
    n = p.name.lower()
    return n.endswith(".csv") and "object" in n and "semantic" not in n


def load_labeled_boxes(
    root: str | Path,
    label_key: str | None = None,
    min_size: int = 24,
    namespace: bool = True,
    subsets: set[str] | None = None,
    label_fallback: str | None = None,
) -> list[EvalItem]:
    """Wczytaj (obraz, box, etykieta) z Object.csv (VIA).

    label_key=None -> pierwsza wartość z `region_attributes`. Sprawdź `inspect_labels(root)`, żeby wybrać klucz.
    namespace=True -> etykieta "subset/label" (unika kolizji nazw między subsetami).
    label_fallback="subset" -> gdy wiersz nie ma etykiety w region_attributes, użyj nazwy subsetu
    (słaby proxy, ale pozwala uruchomić ewaluację). None -> takie wiersze są pomijane.
    """
    root = Path(root)
    items: list[EvalItem] = []
    for csv_path in sorted(p for p in root.rglob("*.csv") if _is_object_csv(p)):
        rel = csv_path.relative_to(root)
        subset = rel.parts[0] if len(rel.parts) > 1 else root.name
        if subsets is not None and subset not in subsets:
            continue
        files: dict[str, Path] = {}
        for p in csv_path.parent.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                files.setdefault(p.name, p)
        with csv_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                path = files.get(row.get("filename", ""))
                if path is None:
                    continue
                try:
                    shape = json.loads(row["region_shape_attributes"])
                except (json.JSONDecodeError, KeyError):
                    continue
                if shape.get("name") != "rect" or "x" not in shape:
                    continue
                box = tuple(int(round(float(shape[k]))) for k in ("x", "y", "width", "height"))
                if min(box[2], box[3]) < min_size:
                    continue
                label = _row_label(row, label_key)
                if label is None:
                    if label_fallback == "subset":
                        label = "all"
                    else:
                        continue
                if namespace:
                    label = f"{subset}/{label}"
                items.append(EvalItem(str(path), box, label, str(path), subset))
    items.sort(key=lambda it: (it.path, it.box))
    return items


def load_folder_labeled_images(root: str | Path, subset: str) -> list[EvalItem]:
    """Dla subsetów klasyfikacyjnych, gdzie etykieta = nazwa folderu (np. nematodes_trophic_*)."""
    base = Path(root) / subset
    items = [
        EvalItem(str(p), None, f"{subset}/{p.parent.name}", str(p), subset)
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return items


# --------------------------------------------------------------------------- #
# Embeddingi z crop-ów
# --------------------------------------------------------------------------- #
def _square_window(w: int, h: int, box, margin: float) -> tuple[int, int, int, int]:
    x, y, bw, bh = box
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    side = int(round(min(max(side, 16), w, h)))
    cx, cy = x + bw / 2, y + bh / 2
    left = int(round(min(max(cx - side / 2, 0), w - side)))
    top = int(round(min(max(cy - side / 2, 0), h - side)))
    return left, top, left + side, top + side


class _CropDataset(Dataset):
    def __init__(self, items: list[EvalItem], size: int, margin: float) -> None:
        self.items, self.size, self.margin = items, size, margin
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self._cache_path: str | None = None
        self._cache_img: Image.Image | None = None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> torch.Tensor:
        it = self.items[i]
        if it.path != self._cache_path:  # elementy posortowane po ścieżce -> cache ostatniego obrazu
            with Image.open(it.path) as im:
                self._cache_img = im.convert("RGB")
            self._cache_path = it.path
        img = self._cache_img
        crop = img if it.box is None else img.crop(_square_window(*img.size, it.box, self.margin))
        return self.tf(crop.resize((self.size, self.size), Image.Resampling.BICUBIC))


@torch.no_grad()
def extract_box_embeddings(
    backbone: nn.Module,
    items: list[EvalItem],
    device: torch.device,
    size: int = 224,
    margin: float = 0.15,
    batch_size: int = 64,
    num_workers: int = 2,
) -> np.ndarray:
    """Znormalizowane embeddingi CLS crop-ów obiektów (kwadrat wokół boxa + margines)."""
    if not items:
        raise ValueError(
            "Pusta lista etykietowanych obiektów (eval_items). load_labeled_boxes nic nie znalazło: sprawdź "
            "diagnostykę (Object.csv, region_attributes, dopasowanie filename) albo użyj label_fallback='subset'."
        )
    loader = DataLoader(_CropDataset(items, size, margin), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    backbone = backbone.to(device).eval()
    out = []
    for images in loader:
        feats = F.normalize(backbone(images.to(device, non_blocking=True)).float(), dim=-1)
        out.append(feats.cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Metryki
# --------------------------------------------------------------------------- #
def _encode(labels, groups, min_count: int):
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    classes, y = np.unique(labels, return_inverse=True)
    counts = np.bincount(y)
    keep = counts[y] >= min_count
    # re-enkoduj po odfiltrowaniu rzadkich klas
    classes2, y2 = np.unique(labels[keep], return_inverse=True)
    return keep, y2.astype(np.int64), groups[keep], classes2


def knn_group_cv(emb, y, groups, k: int = 20, n_splits: int = 5, temp: float = 0.07, device: str = "cpu") -> dict:
    """kNN (cosinus, głosowanie ważone) w CV grupowym."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold

    n_cls = int(y.max()) + 1
    X = torch.from_numpy(np.ascontiguousarray(emb)).float().to(device)
    y_t = torch.from_numpy(y).to(device)
    pred = np.empty(len(y), dtype=np.int64)
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    for tr, te in gkf.split(emb, y, groups):
        tr_t = torch.as_tensor(tr, device=device)
        Xtr, ytr = X[tr_t], y_t[tr_t]
        kk = min(k, len(tr))
        for s in range(0, len(te), 1024):
            idx = torch.as_tensor(te[s : s + 1024], device=device)
            top_s, top_i = (X[idx] @ Xtr.T).topk(kk, dim=1)
            votes = torch.zeros(len(idx), n_cls, device=device)
            votes.scatter_add_(1, ytr[top_i], (top_s / temp).exp())
            pred[te[s : s + 1024]] = votes.argmax(1).cpu().numpy()
    return {"knn_acc": accuracy_score(y, pred), "knn_f1": f1_score(y, pred, average="macro")}


def linear_probe_group_cv(emb, y, groups, n_splits: int = 3, C: float = 1.0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=C))
    cv = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    pred = cross_val_predict(pipe, emb, y, cv=cv, groups=groups, n_jobs=1)
    return {"lin_acc": accuracy_score(y, pred), "lin_f1": f1_score(y, pred, average="macro")}


def pair_auc(emb, y, n_pairs: int = 200_000, seed: int = 0) -> float:
    """AUC rozróżnienia 'ta sama klasa' vs 'inna klasa' na podstawie cosinusa (niezależne od skali cos)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(emb), n_pairs)
    j = rng.integers(0, len(emb), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    same = y[i] == y[j]
    if same.all() or (~same).all():
        return float("nan")
    return float(roc_auc_score(same, np.sum(emb[i] * emb[j], axis=1)))


def effective_rank(emb, max_n: int = 5000, seed: int = 0) -> float:
    """exp(entropia widma wartości singularnych) - miara wymiarowości; zbyt niska = częściowy kolaps."""
    rng = np.random.default_rng(seed)
    X = emb if len(emb) <= max_n else emb[rng.choice(len(emb), max_n, replace=False)]
    s = np.linalg.svd(X - X.mean(0, keepdims=True), compute_uv=False)
    p = s**2 / np.sum(s**2)
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def evaluate_embeddings(
    emb: np.ndarray,
    labels,
    groups,
    k: int = 20,
    n_splits: int = 5,
    linear: bool = True,
    min_count: int = 5,
    device: str = "cpu",
) -> dict:
    keep, y, g, classes = _encode(labels, groups, min_count)
    e = emb[keep]
    res = {"n": int(keep.sum()), "n_classes": len(classes)}
    res.update(knn_group_cv(e, y, g, k=k, n_splits=n_splits, device=device))
    if linear:
        res.update(linear_probe_group_cv(e, y, g, n_splits=min(n_splits, 3)))
    res["pair_auc"] = pair_auc(e, y)
    res["eff_rank"] = effective_rank(e)
    return res


def compare_backbones(
    backbones: dict[str, nn.Module],
    items: list[EvalItem],
    device: torch.device,
    **eval_kwargs,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Policz metryki dla kilku backbone'ów (np. pretrained vs fine-tuned teacher) i wypisz tabelę."""
    labels = [it.label for it in items]
    groups = [it.group for it in items]
    results, embs = {}, {}
    for name, bb in backbones.items():
        embs[name] = extract_box_embeddings(bb, items, device)
        results[name] = evaluate_embeddings(embs[name], labels, groups, device=str(device), **eval_kwargs)
    cols = sorted({c for r in results.values() for c in r})
    print(f"{'model':28s} " + " ".join(f"{c:>10s}" for c in cols))
    for name, r in results.items():
        print(f"{name:28s} " + " ".join(f"{r.get(c, float('nan')):10.3f}" for c in cols))
    return results, embs


def make_epoch_eval(
    items: list[EvalItem],
    device: torch.device,
    max_items: int = 1500,
    seed: int = 0,
    k: int = 20,
    batch_size: int = 64,
    num_workers: int = 2,
) -> Callable:
    """Callback dla train_dino(epoch_callback=...): szybkie kNN + AUC teachera na stałej próbce."""
    if not items:  # fail-fast: błąd przed startem treningu, a nie po 2 epokach
        raise ValueError("make_epoch_eval: pusta lista eval_items - napraw ładowanie etykiet przed treningiem.")
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(items), min(max_items, len(items)), replace=False))
    sub = [items[i] for i in sel]
    labels = [it.label for it in sub]
    groups = [it.group for it in sub]

    def _fn(epoch: int, model) -> dict:
        emb = extract_box_embeddings(
            model.teacher_backbone, sub, device, batch_size=batch_size, num_workers=num_workers
        )
        r = evaluate_embeddings(emb, labels, groups, k=k, n_splits=3, linear=False, device=str(device))
        return {"eval_knn_acc": r["knn_acc"], "eval_knn_f1": r["knn_f1"], "eval_auc": r["pair_auc"],
                "eval_eff_rank": r["eff_rank"]}

    return _fn


# --------------------------------------------------------------------------- #
# Duplikaty
# --------------------------------------------------------------------------- #
def duplicate_stats(emb: np.ndarray, thresholds=(0.90, 0.95, 0.97, 0.99)) -> None:
    """Rozkład cosinusa do najbliższego sąsiada (po pretrained embeddingach) - ile jest prawie-duplikatów."""
    X = torch.from_numpy(emb).float()
    nn_sim = torch.empty(len(X))
    for s in range(0, len(X), 1024):
        sim = X[s : s + 1024] @ X.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
        nn_sim[s : s + 1024] = sim.max(1).values
    for t in thresholds:
        print(f"NN cos > {t:.2f}: {(nn_sim > t).float().mean() * 100:5.1f}% obrazów")


def dedup_keep_indices(emb: np.ndarray, threshold: float = 0.97) -> np.ndarray:
    """Zachłanna deduplikacja: zostaw pierwszy obraz z każdej grupy o cos > threshold."""
    n = len(emb)
    dropped = np.zeros(n, dtype=bool)
    keep = []
    for i in range(n):
        if dropped[i]:
            continue
        keep.append(i)
        sims = emb[i + 1 :] @ emb[i]
        dropped[i + 1 :] |= sims > threshold
    return np.asarray(keep)
