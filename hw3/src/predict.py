"""Предсказания: CSV для Kaggle (Id, Expected) по тестовым изображениям.

Использование (из hw3/):
    python -m src.predict --config configs/config.yaml --data data --weights models/configs_model.pt
Идентификаторы и их порядок берутся из sample_submission.csv без изменений, меняется только столбец Expected.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import ImageDataset, build_transform, load_config, test_images
from .evaluate import load_model, predict_loader


def make_submission(cfg, data, weights, output=None):
    """CSV для Kaggle: идентификаторы и порядок строк — из sample_submission.csv, меняется только Expected."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = pd.read_csv(Path(data) / "sample_submission.csv", dtype={"Id": str})
    assert list(sample.columns) == ["Id", "Expected"] and sample["Id"].is_unique

    model, ckpt = load_model(cfg, weights, device=device)
    classes = ckpt["classes"]
    paths = test_images(data, sample["Id"])
    loader = DataLoader(ImageDataset(paths, None, build_transform(cfg["data"]["img_size"])), batch_size=64,
                        shuffle=False, num_workers=cfg["data"].get("num_workers", 4))
    pred, _, _ = predict_loader(model, loader, device)

    submission = sample.copy()
    submission["Expected"] = [classes[i] for i in pred]
    name = cfg["name"]
    if output is None:
        output = (Path("predictions") / f"{name}.csv")
    submission.to_csv(output, index=False)
    check = pd.read_csv(output, dtype={"Id": str})
    assert list(check.columns) == ["Id", "Expected"] and check["Id"].equals(sample["Id"]) and check["Expected"].isin(classes).all()
    print(f"{output}: {len(submission)} строк; веса {weights} (эпоха {ckpt['epoch']}, micro-F1 на проверке {ckpt['val_micro_f1']:.4f})")
    return submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="папка с test/ и sample_submission.csv")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output")
    args = ap.parse_args()
    sub = make_submission(load_config(args.config), args.data, args.weights, args.output)
    print(sub["Expected"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
