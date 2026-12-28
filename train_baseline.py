"""
ERA 222 Deep Learning Final Project — Experiment E0: Coursework Baseline Reproduction

Independently reproduces `Badminton1DCNN` (374,156 trainable parameters) on the exact
match-disjoint 30/5/5 ShuttleSet split (24,866 train / 4,000 val / 3,337 test).
Selects checkpoint strictly by validation loss (zero test-set peeking during training)
and records validation history, training time, model size, and CPU inference latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.baseline_model import Badminton1DCNN, count_parameters
from src.data_pipeline import STROKE_CLASSES, load_multimodal_cache, normalize_joints


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"


def benchmark_cpu_latency(model: nn.Module, sample_x: torch.Tensor, n_warmup: int = 20, n_runs: int = 200) -> float:
    """Measure single-sample CPU inference latency in milliseconds."""
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(sample_x)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(sample_x)
        dt = (time.perf_counter() - t0) / n_runs
    return round(dt * 1000.0, 4)


def append_experiment_log(entry: dict) -> None:
    """Upsert experiment record in both results/experiment_log.json and results/experiment_log.csv."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    log_json = RES_DIR / "experiment_log.json"
    if log_json.exists():
        with open(log_json, "r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        records = []

    records = [r for r in records if r.get("exp_id") != entry["exp_id"]]
    records.append(entry)
    records.sort(key=lambda r: r.get("exp_id", ""))

    with open(log_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    fieldnames = [
        "exp_id", "name", "modalities", "params", "model_size_mb",
        "best_epoch", "best_val_loss", "best_val_acc", "best_val_macro_f1",
        "train_time_sec", "cpu_latency_ms", "notes",
    ]
    with open(RES_DIR / "experiment_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce E0 Badminton1DCNN coursework baseline.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[E0 Baseline] Device: {device} | CPU: {platform.processor()} ({os.cpu_count()} cores) | PyTorch {torch.__version__}")

    data, stats = load_multimodal_cache(ROOT)
    X_train = normalize_joints(data["joints_train"], stats)
    y_train = data["y_train"]
    X_val = normalize_joints(data["joints_val"], stats)
    y_val = data["y_val"]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = Badminton1DCNN(in_channels=68, num_classes=len(STROKE_CLASSES), dropout=args.dropout).to(device)
    n_params = count_parameters(model)
    assert n_params == 374_156, f"Baseline param mismatch: {n_params}"

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_epoch = -1
    best_val_acc = 0.0
    best_val_f1 = 0.0
    ckpt_path = CKPT_DIR / "baseline_1dcnn.pt"

    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": [], "lr": []}
    t_total0 = time.perf_counter()

    print(f"\n{'Epoch':>7} | {'TrLoss':>8} | {'TrAcc':>7} | {'VaLoss':>8} | {'VaAcc':>7} | {'VaMacF1':>7} | {'LR':>8} | {'Time':>5}")
    print("-" * 78)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_s, tr_corr, tr_tot = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = yb.size(0)
            tr_loss_s += loss.item() * bs
            tr_corr += (logits.argmax(dim=1) == yb).sum().item()
            tr_tot += bs

        model.eval()
        va_loss_s, va_tot = 0.0, 0
        va_preds, va_trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_s += loss.item() * yb.size(0)
                va_tot += yb.size(0)
                va_preds.append(logits.argmax(dim=1).cpu().numpy())
                va_trues.append(yb.cpu().numpy())

        tr_loss, tr_acc = tr_loss_s / tr_tot, tr_corr / tr_tot
        va_loss = va_loss_s / va_tot
        vp = np.concatenate(va_preds)
        vt = np.concatenate(va_trues)
        va_acc = float(accuracy_score(vt, vp))
        va_f1 = float(f1_score(vt, vp, average="macro", zero_division=0))
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step(va_loss)
        dt = time.perf_counter() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(va_acc, 5))
        history["val_macro_f1"].append(round(va_f1, 5))
        history["lr"].append(lr_now)

        mark = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            best_val_acc = va_acc
            best_val_f1 = va_f1
            torch.save(model.state_dict(), ckpt_path)
            mark = "*BEST*"

        print(
            f"{epoch:3d}/{args.epochs:<3d} | {tr_loss:8.4f} | {tr_acc*100:6.2f}% | "
            f"{va_loss:8.4f} | {va_acc*100:6.2f}% | {va_f1*100:6.2f}% | {lr_now:8.1e} | {dt:4.1f}s {mark}"
        )

    total_time = round(time.perf_counter() - t_total0, 2)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    # Load best checkpoint on CPU for latency benchmark
    model_cpu = Badminton1DCNN(in_channels=68, num_classes=len(STROKE_CLASSES), dropout=args.dropout)
    model_cpu.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    latency_ms = benchmark_cpu_latency(model_cpu, torch.from_numpy(X_val[:1]))

    with open(RES_DIR / "history_E0_baseline.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    append_experiment_log(
        {
            "exp_id": "E0",
            "name": "Badminton1DCNN (Coursework Baseline)",
            "modalities": "Joints (68ch)",
            "params": n_params,
            "model_size_mb": model_size_mb,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_val_macro_f1": round(best_val_f1, 4),
            "train_time_sec": total_time,
            "cpu_latency_ms": latency_ms,
            "notes": "Exact coursework baseline reproduction; Adam lr=1e-3, unweighted CE, val-loss checkpointing.",
        }
    )

    print(
        f"\n[E0 Complete] Best Epoch {best_epoch} | Val Loss={best_val_loss:.4f} | "
        f"Val Acc={best_val_acc*100:.2f}% | Val Macro-F1={best_val_f1*100:.2f}% | "
        f"CPU Latency={latency_ms:.3f} ms/clip | Saved: {ckpt_path}"
    )


if __name__ == "__main__":
    main()
