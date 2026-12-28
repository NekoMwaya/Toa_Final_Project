"""
ERA 222 Deep Learning Final Project — Stage B Systematic Ablation Trainer (E1–E4)

Trains and logs four controlled experiments using TRAIN + VAL strictly (zero test peeking):
  - E1: SkeletonUpgradedNet (SE-ResTCN + Attention + Velocity + Mirror Aug + Focal Loss, Joints ONLY)
  - E2: MultiModalBadmintonNet + RAW noisy/zero shuttle (`joints + pos + raw shuttle`)
  - E3: MultiModalBadmintonNet + LINEAR-interpolated shuttle (`joints + pos + linear shuttle`)
  - E4: MultiModalBadmintonNet + STAGE A POSE-GUIDED RECOVERED shuttle (Proposed Final Model)

Every checkpoint is selected strictly on Validation Macro-F1 (tie-broken by Val Loss)
and logged automatically to `results/experiment_log.json` and `results/experiment_log.csv`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import STROKE_CLASSES, TARGET_LEN, load_multimodal_cache
from src.multimodal_model import (
    ClassBalancedFocalLoss,
    MultiModalBadmintonNet,
    SkeletonUpgradedNet,
    apply_court_mirror_np,
    build_multimodal_features_np,
    compute_class_weights_from_train,
    count_parameters,
)
from train_baseline import append_experiment_log


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"


def benchmark_multimodal_cpu_latency(model: nn.Module, is_multimodal: bool) -> float:
    model.eval()
    px = torch.randn(1, 136, TARGET_LEN)
    cx = torch.randn(1, 12, TARGET_LEN)
    sx = torch.randn(1, 16, TARGET_LEN)
    with torch.no_grad():
        for _ in range(20):
            _ = model(px, cx, sx) if is_multimodal else model(px)
        t0 = time.perf_counter()
        n_runs = 200
        for _ in range(n_runs):
            _ = model(px, cx, sx) if is_multimodal else model(px)
        dt = (time.perf_counter() - t0) / n_runs
    return round(dt * 1000.0, 4)


def run_experiment(
    exp_id: str,
    data: Dict[str, np.ndarray],
    stats: Dict[str, np.ndarray],
    rec_cache: Dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg_map = {
        "E1": {
            "name": "SkeletonUpgradedNet (SE-ResTCN + Attn + MirrorAug + Focal)",
            "modalities": "Joints + Vel (136ch)",
            "is_mm": False,
            "shuttle_key": None,
            "raw_zero": False,
            "ckpt": CKPT_DIR / "best_E1_skeleton.pt",
            "notes": "Architecture/augmentation ablation on skeleton-only inputs.",
        },
        "E2": {
            "name": "MultiModalBadmintonNet (Raw Noisy Shuttle)",
            "modalities": "Joints + Pos + Raw Shuttle",
            "is_mm": True,
            "shuttle_key": "raw",
            "raw_zero": True,
            "ckpt": CKPT_DIR / "best_E2_raw_shuttle.pt",
            "notes": "Multi-modal fusion using raw shuttle coordinates with unrecovered (0,0) dropouts.",
        },
        "E3": {
            "name": "MultiModalBadmintonNet (Linear-Interp Shuttle)",
            "modalities": "Joints + Pos + Linear Shuttle",
            "is_mm": True,
            "shuttle_key": "linear",
            "raw_zero": False,
            "ckpt": CKPT_DIR / "best_E3_linear_shuttle.pt",
            "notes": "Multi-modal fusion using classical piecewise-linear shuttle interpolation.",
        },
        "E4": {
            "name": "MultiModalBadmintonNet (Stage A Pose-Guided Recovered Shuttle)",
            "modalities": "Joints + Pos + Recovered Shuttle",
            "is_mm": True,
            "shuttle_key": "recovered",
            "raw_zero": False,
            "ckpt": CKPT_DIR / "best_multimodal.pt",
            "notes": "Full proposed pipeline: Stage A PoseGuidedShuttleInpainter + Stage B Gated Multi-Modal SE-ResTCN.",
        },
    }
    cfg = cfg_map[exp_id]
    is_mm = cfg["is_mm"]
    raw_zero = cfg["raw_zero"]
    ckpt_path: Path = cfg["ckpt"]

    j_mean = stats["joints_mean"]
    j_std = stats["joints_std"]

    def get_shuttle(split: str) -> np.ndarray:
        if cfg["shuttle_key"] == "raw":
            return data[f"shuttle_{split}"]
        if cfg["shuttle_key"] == "linear":
            return rec_cache[f"shuttle_linear_{split}"]
        if cfg["shuttle_key"] == "recovered":
            return rec_cache[f"shuttle_recovered_{split}"]
        return data[f"shuttle_{split}"]

    j_tr, p_tr, pv_tr = data["joints_train"], rec_cache["pos_filled_train"], data["pos_vis_train"]
    s_tr, sv_tr, y_tr = get_shuttle("train"), data["shuttle_vis_train"], data["y_train"]

    j_va, p_va, pv_va = data["joints_val"], rec_cache["pos_filled_val"], data["pos_vis_val"]
    s_va, sv_va, y_va = get_shuttle("val"), data["shuttle_vis_val"], data["y_val"]

    # Pre-compute fixed validation feature tensors (zero randomness / zero leakage)
    va_pose, va_court, va_shuttle = build_multimodal_features_np(
        j_va, p_va, pv_va, s_va, sv_va, j_mean, j_std, raw_zero_mode=raw_zero
    )

    model: nn.Module = (
        MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
        if is_mm
        else SkeletonUpgradedNet(num_classes=len(STROKE_CLASSES))
    ).to(device)
    n_params = count_parameters(model)

    cls_weights = compute_class_weights_from_train(y_tr, num_classes=len(STROKE_CLASSES), power=0.35).to(device)
    criterion = ClassBalancedFocalLoss(class_weights=cls_weights, gamma=1.5, label_smoothing=0.05)
    ce_eval = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    n_tr = len(y_tr)
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = -1

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    t_total0 = time.perf_counter()

    print(f"\n=== [{exp_id}] {cfg['name']} | Params={n_params:,} ===")
    print(f"{'Epoch':>7} | {'TrLoss':>8} | {'TrAcc':>7} | {'VaCE':>8} | {'VaAcc':>7} | {'VaMacF1':>7} | {'LR':>8} | {'Time':>5}")
    print("-" * 80)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_tr)
        tr_loss_s, tr_corr, tr_tot = 0.0, 0, 0

        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            jb, pb, pvb, sb, svb = apply_court_mirror_np(
                j_tr[idx], p_tr[idx], pv_tr[idx], s_tr[idx], sv_tr[idx],
                rng=rng, flip_prob=0.5, pose_noise_std=0.005, max_time_shift=1,
            )

            # For E4: lightly simulate shuttle visibility drop / jitter on 15% of train clips
            # so Gated Fusion stays resilient when Stage A operates on severely degraded inputs
            if exp_id == "E4":
                deg_sel = rng.random(len(idx)) < 0.15
                if deg_sel.any():
                    d_idx = np.flatnonzero(deg_sel)
                    sb[d_idx] = np.clip(
                        sb[d_idx] + rng.normal(0.0, 0.008, size=sb[d_idx].shape).astype(np.float32),
                        0.0,
                        1.0,
                    )
                    # Simulate lowered visibility confidence channel
                    svb = svb.astype(np.float32)
                    for di in d_idx:
                        b0 = int(rng.integers(0, 18))
                        bl = int(rng.integers(6, 13))
                        svb[di, b0 : b0 + bl] = 0.0

            pose_b, court_b, shuttle_b = build_multimodal_features_np(
                jb, pb, pvb, sb, svb, j_mean, j_std, raw_zero_mode=raw_zero
            )

            px_t = torch.from_numpy(pose_b).to(device)
            yb_t = torch.from_numpy(y_tr[idx]).to(device)

            optimizer.zero_grad()
            if is_mm:
                cx_t = torch.from_numpy(court_b).to(device)
                sx_t = torch.from_numpy(shuttle_b).to(device)
                logits = model(px_t, cx_t, sx_t)
            else:
                logits = model(px_t)

            loss = criterion(logits, yb_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            bs = len(idx)
            tr_loss_s += loss.item() * bs
            tr_corr += (logits.argmax(dim=1) == yb_t).sum().item()
            tr_tot += bs

        scheduler.step()

        # Validation pass
        model.eval()
        va_loss_s, va_tot = 0.0, 0
        va_preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), 256):
                e = min(len(y_va), s + 256)
                px_t = torch.from_numpy(va_pose[s:e]).to(device)
                yb_t = torch.from_numpy(y_va[s:e]).to(device)
                if is_mm:
                    cx_t = torch.from_numpy(va_court[s:e]).to(device)
                    sx_t = torch.from_numpy(va_shuttle[s:e]).to(device)
                    logits = model(px_t, cx_t, sx_t)
                else:
                    logits = model(px_t)
                va_loss_s += ce_eval(logits, yb_t).item() * (e - s)
                va_tot += e - s
                va_preds.append(logits.argmax(dim=1).cpu().numpy())

        tr_loss, tr_acc = tr_loss_s / tr_tot, tr_corr / tr_tot
        va_loss = va_loss_s / va_tot
        vp = np.concatenate(va_preds)
        va_acc = float(accuracy_score(y_va, vp))
        va_f1 = float(f1_score(y_va, vp, average="macro", zero_division=0))
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(va_acc, 5))
        history["val_macro_f1"].append(round(va_f1, 5))
        history["lr"].append(lr_now)

        mark = ""
        # Select strictly on Validation Macro-F1 (tie-break by lower Val CE Loss)
        if (va_f1 > best_val_f1 + 1e-5) or (abs(va_f1 - best_val_f1) <= 1e-5 and va_loss < best_val_loss):
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = "*BEST*"

        print(
            f"{epoch:3d}/{epochs:<3d} | {tr_loss:8.4f} | {tr_acc*100:6.2f}% | "
            f"{va_loss:8.4f} | {va_acc*100:6.2f}% | {va_f1*100:6.2f}% | {lr_now:8.1e} | {dt:4.1f}s {mark}"
        )

    total_time = round(time.perf_counter() - t_total0, 2)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    # Measure CPU latency on best saved checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    latency_ms = benchmark_multimodal_cpu_latency(model.to("cpu"), is_multimodal=is_mm)

    with open(RES_DIR / f"history_{exp_id}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    append_experiment_log(
        {
            "exp_id": exp_id,
            "name": cfg["name"],
            "modalities": cfg["modalities"],
            "params": n_params,
            "model_size_mb": model_size_mb,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_val_macro_f1": round(best_val_f1, 4),
            "train_time_sec": total_time,
            "cpu_latency_ms": latency_ms,
            "notes": cfg["notes"],
        }
    )

    print(
        f"[{exp_id} Complete] Best Epoch {best_epoch} | Val Acc={best_val_acc*100:.2f}% | "
        f"Val Macro-F1={best_val_f1*100:.2f}% | Val CE={best_val_loss:.4f} | "
        f"CPU Latency={latency_ms:.3f} ms/clip | Saved: {ckpt_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage B ablation classifiers E1-E4.")
    parser.add_argument("--exp", type=str, default="all", choices=["E1", "E2", "E3", "E4", "all"])
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, stats = load_multimodal_cache(ROOT)
    rec_path = CACHE_DIR / "recovered_shuttle.npz"
    assert rec_path.exists(), f"Missing {rec_path}. Run `py train_inpainter.py` first!"
    rec_cache = dict(np.load(rec_path, allow_pickle=False))

    exps = ["E1", "E2", "E3", "E4"] if args.exp == "all" else [args.exp]
    for eid in exps:
        run_experiment(
            exp_id=eid,
            data=data,
            stats=stats,
            rec_cache=rec_cache,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
