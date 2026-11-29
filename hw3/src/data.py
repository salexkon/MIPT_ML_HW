"""Данные HW3: чтение конфигурации, поиск файлов, разбиения, Dataset и преобразования.

Ожидаемая структура папки с данными:
    <root>/train/train/<имя_класса>/*.jpg
    <root>/test/testset/*.jpg
    <root>/sample_submission.csv

Запуск: python -m src.data --root data[--config configs/config.yaml
"""
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
import torchvision.transforms as T
import torch
from torch.utils.data import DataLoader
import argparse
import pandas as pd

# IMAGENET_MEAN = (0.485, 0.456, 0.406)
# IMAGENET_STD = (0.229, 0.224, 0.225)


def load_config(path):
    """Читает YAML-конфигурацию запуска."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def train_dir(root):
    return Path(root) / "train" / "train"


def test_dir(root):
    return Path(root) / "test" / "testset"


def scan_train(root):
    """Обучающие изображения: пути, индексы классов и список имён классов.

    Имена классов — имена папок в алфавитном порядке; индекс класса — позиция в этом списке.
    """
    base = train_dir(root)
    classes = sorted(p.name for p in base.iterdir() if p.is_dir())
    paths, labels = [], []
    for index, c in enumerate(classes):
        for f in sorted((base / c).glob("*.jpg")):
            paths.append(str(f))
            labels.append(index)
    return paths, np.asarray(labels, dtype=np.int64), classes


def split_indices(labels, val_fraction, seed):
    """Фиксированное стратифицированное разбиение train / validation.

    Внутри каждого класса индексы перемешиваются с `seed`, в проверку уходит `val_fraction` изображений
    (не меньше одного и не больше n-1).
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = idx[rng.permutation(len(idx))]
        n_val = min(max(int(round(len(idx) * val_fraction)), 1), len(idx) - 1)
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.sort(np.asarray(train_idx)), np.sort(np.asarray(val_idx))


def test_images(root, sample_ids):
    """Пути к тестовым изображениям в порядке `sample_ids` (столбец Id из sample_submission.csv).

    Id — имя файла; если в нём нет расширения .jpg, оно добавляется.
    """
    base = test_dir(root)
    paths = []
    for i in sample_ids:
        name = str(i) if str(i).endswith(".jpg") else f"{i}.jpg"
        if not (base / name).exists():
            raise FileNotFoundError(f"для Id={i} нет файла {base / name}")
        paths.append(str(base / name))
    return paths



class ImageDataset:
    def __init__(self, paths, labels=None, transform=None):
        self.paths, self.labels, self.transform = list(paths), labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, (-1 if self.labels is None else int(self.labels[i]))


def build_transform(img_size, augment="none", train=False):
    """Преобразования. Проверка и тест: сжатие до img_size × img_size.

    Обучение, augment:
      none   — без аугментаций;
      basic  — случайный кадр (RandomResizedCrop) и горизонтальное отражение;
      strong — basic + поворот до 15°, изменение яркости, контраста, насыщенности и оттенка, RandomErasing.
    """
    if not train or augment == "none":
        return T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])
    if augment == "basic":
        return T.Compose([T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.18)), T.RandomHorizontalFlip(), 
                          T.RandomRotation(10), T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), T.ToTensor()])
    elif augment == "strong":
        return T.Compose([T.RandomResizedCrop(img_size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomRotation(15),
               T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.ToTensor(), T.RandomErasing()])
    else:
        raise ValueError(f"неизвестный augment: {augment}")


def make_loaders(cfg):
    """Загрузчики обучения и проверки по конфигурации. Возвращает (train_loader, val_loader, info)."""
    d, t = cfg["data"], cfg["train"]
    paths, labels, classes = scan_train(d["root"])
    train_idx, val_idx = split_indices(labels, d["val_fraction"], cfg["seed"])
    orig_paths = np.asarray(paths)
    paths = np.asarray(paths)

    size, augment = d["img_size"], t.get("augment", "none")
    train_set = ImageDataset(paths[train_idx], labels[train_idx], build_transform(size, augment, train=True))
    val_set = ImageDataset(paths[val_idx], labels[val_idx], build_transform(size))


    workers = d.get("num_workers", 0)
    common = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    train_loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(cfg["seed"]),
                              drop_last=True, **common)
    val_loader = DataLoader(val_set, batch_size=t["batch_size"] * 2, shuffle=False, **common)
    info = {"classes": classes, "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
            "val_paths": [str(p) for p in orig_paths[val_idx]], "val_labels": labels[val_idx].tolist()}
    return train_loader, val_loader, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    paths, labels, classes = scan_train(a.root)
    tr, va = split_indices(labels, a.val_fraction, a.seed)
    table = pd.DataFrame({"класс": classes, "всего": np.bincount(labels, minlength=len(classes)),
                          "обучение": np.bincount(labels[tr], minlength=len(classes)),
                          "проверка": np.bincount(labels[va], minlength=len(classes))})
    print(table.sort_values("всего", ascending=False).to_string(index=False))
    print(f"\nклассов {len(classes)}, изображений {len(paths)}: обучение {len(tr)}, проверка {len(va)}")
