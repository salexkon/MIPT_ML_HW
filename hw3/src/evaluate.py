"""Оценка на фиксированной валидации: micro-F1 (= accuracy), macro-F1, отчёт по классам, матрица ошибок, примеры ошибок.

Использование (из hw3/):
    python -m src.evaluate --config configs/final.yaml --data data --weights models/final.pt
Разбиение воспроизводится по seed и val_fraction из конфигурации, поэтому проверка та же, что при обучении.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, balanced_accuracy_score

from .data import load_config, make_loaders
from .model import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# @torch.inference_mode()
# def predict_probs(model, loader, device):
#     """Вероятности классов (n, число классов) и истинные метки по загрузчику; tta усредняет с отражённым изображением."""
#     model.eval()
#     probs, targets = [], []
#     for x, y in loader:
#         x = x.to(device, non_blocking=True)
#         p = model(x).softmax(1)
#         probs.append(p.cpu())
#         targets.append(y)
#     return torch.cat(probs).numpy(), torch.cat(targets).numpy()

@torch.inference_mode()
def predict_loader(model, loader, device, criterion=None):
    """
    Предсказания по загрузчику:
    (предсказанные классы, истинные классы, средняя потеря или None).
    """

    model.eval()

    preds, targets = [], []
    total_loss, n = 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)

        logits = model(x)

        if criterion is not None:
            total_loss += criterion(
                logits,
                y.to(device)
            ).item() * len(y)

            n += len(y)

        preds.append(logits.argmax(1).cpu())
        targets.append(y)

    return (
        torch.cat(preds).numpy(),
        torch.cat(targets).numpy(),
        total_loss / n if n else None
    )


def scores(y_true, y_pred):
    """micro-F1 (метрика соревнования, равна accuracy) и macro-F1."""
    return {"micro_f1": float(f1_score(y_true, y_pred, average="micro")),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),}


def plot_confusion(y_true, y_pred, classes, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("предсказано"); ax.set_ylabel("истина"); ax.set_title("матрица ошибок (доля от истинного класса)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def load_model(cfg, weights, num_classes=None, device=None):
    """Модель с сохранёнными весами (файл models/<name>.pt). Возвращает (модель на устройстве, чекпоинт)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights, map_location="cpu")
    model = build_model({**cfg["model"], "pretrained": False, "pretrained_path": None}, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt


def evaluate_weights(cfg, data, weights, out="reports", name=None):
    """micro-F1 / macro-F1 на фиксированной валидации, отчёт по классам, матрица ошибок и примеры ошибок.

    Метрики: micro-F1, macro-F1, top-3, log loss, скорость forward (картинок/с). Сохраняет в `out`: <name>_eval.json, <name>_per_class.csv, figures/<name>_confusion.png, figures/<name>_errors.png.
    Возвращает (результат, таблица по классам, y_true, y_pred, информация о данных).
    """
    cfg["data"]["root"] = str(data)
    name = name or cfg["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, info = make_loaders(cfg)
    model, ckpt = load_model(cfg, weights, device=device)
    assert ckpt["classes"] == info["classes"], "список классов в весах и в данных различается"
    criterion = torch.nn.CrossEntropyLoss()

    y_pred, y_true, loss = predict_loader(model, val_loader, device, criterion)
    result = {"name": name, "n_val": len(y_true), **scores(y_true, y_pred)}
    out = Path(out)
    (out / name / f"{name}_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = classification_report(y_true, y_pred, labels=list(range(len(info["classes"]))), target_names=info["classes"],
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.round(3)
    per_class.to_csv(out / name /f"{name}_per_class.csv")
    plot_confusion(y_true, y_pred, info["classes"], out / name / f"{name}_confusion.png")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="папка с train/ и test/")
    ap.add_argument("--weights", default=None, help="по умолчанию models/<имя из конфигурации>.pt")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    cfg = load_config(args.config)
    weights = args.weights or f"models/{cfg['name']}.pt"
    result = evaluate_weights(cfg, args.data, weights, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()