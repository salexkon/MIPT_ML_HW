"""Обучение: цикл эпох, оптимизатор из конфигурации, лучшие веса по micro-F1 на валидации, история метрик.

Использование (из hw3/):
    python -m src.train --config configs/config.yaml --data data
Сохраняет:
    models/<name>.pt            лучшие веса (по micro-F1 на валидации), список классов и конфигурацию
    runs/<name>/history.json    метрики по эпохам (потеря, macro-f1 и micro-F1 на обучении/валидации, время эпохи)
    runs/<name>/metrics.json    итог: лучшая эпоха, лучший micro-F1, время обучения, число параметров
    runs/<name>/config.yaml     копия конфигурации запуска
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from .data import load_config, make_loaders
from .evaluate import predict_loader, scores, evaluate_weights
from .model import build_model
from tqdm.auto import tqdm

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(model, t):
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"])
    if t["optimizer"] == "sgd":
        return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=t["lr"])
    raise ValueError(f"неизвестный оптимизатор: {t['optimizer']}")


def train_epoch(model, loader, criterion, optimizer, device, desc=None):
    """Одна эпоха. Потеря и число верных ответов копятся на устройстве и читаются один раз за эпоху."""
    model.train()
    total = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    n = 0
    bar = tqdm(loader, desc=desc, leave=False, disable=desc is None)
    for step, (x, y) in enumerate(bar):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(y)
        correct += (logits.argmax(1) == y).sum()
        n += len(y)
    return total.item() / n, correct.item() / n


def fit(cfg, data, runs="runs", models="models", progress=True):
    """Обучает модель по конфигурации `cfg` (словарь из load_config). Вызывается и из ноутбуков, и из командной строки.

    progress=True показывает полосу прогресса в каждой эпохе.
    Возвращает словарь с итогами (он же сохраняется в runs/<name>/metrics.json) и историю по эпохам.
    """
    cfg["data"]["root"] = str(data)
    name, t = cfg["name"], cfg["train"]
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, info = make_loaders(cfg)
    model = build_model(cfg["model"], len(info["classes"])).to(device)
    print(f"[{name}] классов {len(info['classes'])}, обучение {info['n_train']}, проверка {info['n_val']}, устройство {device}")

    criterion = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0))
    val_criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, t)

    run_dir, model_dir = Path(runs) / name, Path(models)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    history, best, best_epoch, start = [], -1.0, 0, time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        t0 = time.perf_counter()
        desc = f"эпоха {epoch}/{t['epochs']}" if progress else None
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, desc)
        y_pred, y_true, val_loss = predict_loader(model, val_loader, device, criterion=val_criterion)
        val = scores(y_true, y_pred)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss,
                        "val_micro_f1": val["micro_f1"], "val_macro_f1": val["macro_f1"], "epoch_time_s": time.perf_counter() - t0})
        print(f"[{name}] эпоха {epoch}/{t['epochs']}: micro-F1 обучение {tr_acc:.4f}, валидация {val['micro_f1']:.4f}, macro-F1 {val['macro_f1']:.4f}, "
              f"{history[-1]['epoch_time_s']:.0f} с")
        if val["micro_f1"] > best:
            best, best_epoch = val["micro_f1"], epoch
            torch.save({"state_dict": model.state_dict(), "classes": info["classes"], "config": cfg,
                        "epoch": epoch, "val_micro_f1": best}, model_dir / f"{name}.pt")

    metrics = {"name": name, "best_val_micro_f1": best, "best_epoch": best_epoch,
               "final_val_micro_f1": history[-1]["val_micro_f1"], "train_time_s": time.perf_counter() - start,
                "n_train": info["n_train"], "n_val": info["n_val"]}
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[{name}] лучший micro-F1 на проверке {best:.4f} (эпоха {best_epoch}), время {metrics['train_time_s'] / 60:.1f} мин; "
          f"веса: {model_dir / (name + '.pt')}")
    return metrics, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="папка с train/ и test/")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fit(cfg, args.data, args.runs, args.models, progress=sys.stderr.isatty())
    result = evaluate_weights(cfg, args.data, f"models/{cfg['name']}.pt")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
