"""
ERA 222 Deep Learning Final Project — Experiment E6: Debiased & Viewpoint-Robust Multi-Modal Classifier

Directly resolves both residual biases identified in the coursework & E4 audit:
  1. ShuttleSet Class-Imbalance & Confusion Biases:
       - Replaces aggressive focal reweighting (power=0.35 -> Net Kill +19.3% over-prediction)
         with mild balanced loss (power=0.18, gamma=1.0) + validation-only logit prior debiasing.
       - Adds 12 viewpoint-invariant biomechanical pose features (wrist-above-shoulder height,
         arm reach, elbow angles) + 6 post-impact shuttle physics features (deceleration for
         Drop vs Smash, launch slope & lateral dominance for Push vs Lob/Lift & Cross-Court vs Net).
  2. Cross-Camera Elevation Domain Shift:
       - Adds training-only synthetic Camera-Elevation Perspective Augmentation (`scale_y in [0.50, 0.96]`)
         and streamlined fusion pooling (`AvgPool1d(2)`) for ~2x faster CPU inference.

Zero leakage protocol:
  - Model selection AND per-class logit debiasing are fitted STRICTLY on `val`.
  - Final evaluation runs ONCE on the locked 5-match holdout (`n = 3,337`) comparing E0 -> E4 -> E6.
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data_pipeline import STROKE_CLASSES, TARGET_LEN, load_multimodal_cache
from src.multimodal_model import (
    ClassBalancedFocalLoss,
    DebiasedMultiModalNet,
    apply_camera_elevation_augment_np,
    apply_court_mirror_np,
    build_debiased_features_np,
    compute_class_weights_from_train,
    count_parameters,
    fit_val_logit_debias,
)
from train_baseline import append_experiment_log


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"


def predict_logits(model: nn.Module, pose_x: np.ndarray, court_x: np.ndarray, shuttle_x: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out_ls = []
    with torch.no_grad():
        for s in range(0, len(pose_x), batch_size):
            e = min(len(pose_x), s + batch_size)
            lg = model(
                torch.from_numpy(pose_x[s:e]).to(device),
                torch.from_numpy(court_x[s:e]).to(device),
                torch.from_numpy(shuttle_x[s:e]).to(device),
            )
            out_ls.append(lg.cpu().numpy())
    return np.concatenate(out_ls, axis=0)


def benchmark_e6_cpu_latency(model: nn.Module) -> float:
    model.eval()
    px = torch.randn(1, 148, TARGET_LEN)
    cx = torch.randn(1, 12, TARGET_LEN)
    sx = torch.randn(1, 22, TARGET_LEN)
    with torch.no_grad():
        for _ in range(20):
            _ = model(px, cx, sx)
        t0 = time.perf_counter()
        n_runs = 200
        for _ in range(n_runs):
            _ = model(px, cx, sx)
        dt = (time.perf_counter() - t0) / n_runs
    return round(dt * 1000.0, 4)


def eval_detailed(y_true: np.ndarray, logits: np.ndarray) -> Dict:
    y_pred = logits.argmax(axis=1)
    ce = float(nn.CrossEntropyLoss()(torch.from_numpy(logits), torch.from_numpy(y_true)).item())
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(STROKE_CLASSES))), zero_division=0
    )
    mean_rp_gap = float(np.mean(np.abs(rec - prec)))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(STROKE_CLASSES))))

    per_class = []
    for cid, cname in enumerate(STROKE_CLASSES):
        per_class.append({
            "class_id": cid,
            "class_name": cname,
            "precision": round(float(prec[cid]), 4),
            "recall": round(float(rec[cid]), 4),
            "f1": round(float(f1c[cid]), 4),
            "r_minus_p": round(float(rec[cid] - prec[cid]), 4),
            "support": int(sup[cid]),
        })

    confused = []
    for r in range(len(STROKE_CLASSES)):
        rs = max(1, int(cm[r].sum()))
        for c in range(len(STROKE_CLASSES)):
            if r != c and cm[r, c] > 0:
                confused.append({
                    "true_class": STROKE_CLASSES[r],
                    "pred_class": STROKE_CLASSES[c],
                    "count": int(cm[r, c]),
                    "pct_of_true": round(100.0 * cm[r, c] / rs, 2),
                })
    confused.sort(key=lambda d: d["count"], reverse=True)

    return {
        "test_loss": round(ce, 4),
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "mean_abs_recall_minus_precision": round(mean_rp_gap, 4),
        "per_class": per_class,
        "top_confused_pairs": confused[:10],
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Experiment E6 DebiasedMultiModalNet.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, stats = load_multimodal_cache(ROOT)
    rec_cache = dict(np.load(CACHE_DIR / "recovered_shuttle.npz", allow_pickle=False))

    j_mean, j_std = stats["joints_mean"], stats["joints_std"]

    j_tr, p_tr, pv_tr = data["joints_train"], rec_cache["pos_filled_train"], data["pos_vis_train"]
    s_tr, sv_tr, y_tr = rec_cache["shuttle_recovered_train"], data["shuttle_vis_train"], data["y_train"]

    j_va, p_va, pv_va = data["joints_val"], rec_cache["pos_filled_val"], data["pos_vis_val"]
    s_va, sv_va, y_va = rec_cache["shuttle_recovered_val"], data["shuttle_vis_val"], data["y_val"]

    va_pose, va_court, va_shuttle = build_debiased_features_np(j_va, p_va, pv_va, s_va, sv_va, j_mean, j_std)

    model = DebiasedMultiModalNet(num_classes=len(STROKE_CLASSES)).to(device)
    n_params = count_parameters(model)

    # Mild balanced weighting (power=0.18 vs E4's 0.35) avoids rare-class Net Kill over-prediction bias
    cls_weights = compute_class_weights_from_train(y_tr, num_classes=len(STROKE_CLASSES), power=0.18).to(device)
    criterion = ClassBalancedFocalLoss(class_weights=cls_weights, gamma=1.0, label_smoothing=0.04)
    ce_eval = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    ckpt_path = CKPT_DIR / "best_E6_debiased.pt"
    n_tr = len(y_tr)
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = -1
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": [], "lr": []}
    t_total0 = time.perf_counter()

    print(f"\n=== [E6] DebiasedMultiModalNet (Biomechanical + Physics + CamElevAug + Debias) | Params={n_params:,} ===")
    print(f"{'Epoch':>7} | {'TrLoss':>8} | {'TrAcc':>7} | {'VaCE':>8} | {'VaAcc':>7} | {'VaMacF1':>7} | {'LR':>8} | {'Time':>5}")
    print("-" * 80)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_tr)
        tr_loss_s, tr_corr, tr_tot = 0.0, 0, 0

        for s in range(0, n_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            jb, pb, pvb, sb, svb = apply_court_mirror_np(
                j_tr[idx], p_tr[idx], pv_tr[idx], s_tr[idx], sv_tr[idx],
                rng=rng, flip_prob=0.5, pose_noise_std=0.005, max_time_shift=1,
            )
            # Synthetic camera-elevation perspective augmentation for cross-camera robustness
            jb, pb, sb = apply_camera_elevation_augment_np(jb, pb, sb, rng=rng, prob=0.35)

            # Mild shuttle degradation resilience augmentation (15% of train clips)
            deg_sel = rng.random(len(idx)) < 0.15
            if deg_sel.any():
                d_idx = np.flatnonzero(deg_sel)
                sb[d_idx] = np.clip(sb[d_idx] + rng.normal(0.0, 0.008, size=sb[d_idx].shape).astype(np.float32), 0.0, 1.0)
                svb = svb.astype(np.float32)
                for di in d_idx:
                    b0 = int(rng.integers(0, 18))
                    bl = int(rng.integers(6, 13))
                    svb[di, b0 : b0 + bl] = 0.0

            pose_b, court_b, shuttle_b = build_debiased_features_np(jb, pb, pvb, sb, svb, j_mean, j_std)
            px_t = torch.from_numpy(pose_b).to(device)
            cx_t = torch.from_numpy(court_b).to(device)
            sx_t = torch.from_numpy(shuttle_b).to(device)
            yb_t = torch.from_numpy(y_tr[idx]).to(device)

            optimizer.zero_grad()
            logits = model(px_t, cx_t, sx_t)
            loss = criterion(logits, yb_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            bs = len(idx)
            tr_loss_s += loss.item() * bs
            tr_corr += (logits.argmax(dim=1) == yb_t).sum().item()
            tr_tot += bs

        scheduler.step()

        # Validation evaluation
        va_logits = predict_logits(model, va_pose, va_court, va_shuttle, device)
        va_loss = float(ce_eval(torch.from_numpy(va_logits), torch.from_numpy(y_va)).item())
        vp = va_logits.argmax(axis=1)
        va_acc = float(accuracy_score(y_va, vp))
        va_f1 = float(f1_score(y_va, vp, average="macro", zero_division=0))
        tr_loss, tr_acc = tr_loss_s / tr_tot, tr_corr / tr_tot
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
        if (va_f1 > best_val_f1 + 1e-5) or (abs(va_f1 - best_val_f1) <= 1e-5 and va_loss < best_val_loss):
            best_val_f1 = va_f1
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = "*BEST*"

        print(
            f"{epoch:3d}/{args.epochs:<3d} | {tr_loss:8.4f} | {tr_acc*100:6.2f}% | "
            f"{va_loss:8.4f} | {va_acc*100:6.2f}% | {va_f1*100:6.2f}% | {lr_now:8.1e} | {dt:4.1f}s {mark}"
        )

    total_time = round(time.perf_counter() - t_total0, 2)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)

    # Load best checkpoint strictly on CPU
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.to("cpu").eval()
    latency_ms = benchmark_e6_cpu_latency(model)

    # Fit validation-only prior-debias vector (ZERO test-set peeking!)
    va_logits_best = predict_logits(model, va_pose, va_court, va_shuttle, torch.device("cpu"))
    debias_vec = fit_val_logit_debias(va_logits_best, y_va, num_classes=len(STROKE_CLASSES), bias_penalty=0.18)
    np.savez(CKPT_DIR / "e6_debias_params.npz", logit_bias=debias_vec, classes=np.array(STROKE_CLASSES))

    va_deb_preds = (va_logits_best + debias_vec[None, :]).argmax(axis=1)
    va_deb_acc = float(accuracy_score(y_va, va_deb_preds))
    va_deb_f1 = float(f1_score(y_va, va_deb_preds, average="macro", zero_division=0))
    print(f"\n[Val-Only Debiasing] Val Acc: {best_val_acc*100:.2f}% -> {va_deb_acc*100:.2f}% | Val Macro-F1: {best_val_f1*100:.2f}% -> {va_deb_f1*100:.2f}%")
    print("  Learned Val-Only Logit Offsets:", {STROKE_CLASSES[i]: round(float(debias_vec[i]), 3) for i in range(12)})

    # Locked ONE-SHOT evaluation on the 5 unseen test matches (n = 3,337)
    j_te, p_te, pv_te = data["joints_test"], rec_cache["pos_filled_test"], data["pos_vis_test"]
    s_te, sv_te, y_te = rec_cache["shuttle_recovered_test"], data["shuttle_vis_test"], data["y_test"]
    te_pose, te_court, te_shuttle = build_debiased_features_np(j_te, p_te, pv_te, s_te, sv_te, j_mean, j_std)

    te_logits_raw = predict_logits(model, te_pose, te_court, te_shuttle, torch.device("cpu"))
    res_raw = eval_detailed(y_te, te_logits_raw)
    res_deb = eval_detailed(y_te, te_logits_raw + debias_vec[None, :])

    print("\n=== LOCKED HOLDOUT TEST COMPARISON: E0 -> E4 -> E6 (n = 3,337) ===")
    e4_ref = json.loads((RES_DIR / "final_holdout_metrics.json").read_text(encoding="utf-8"))
    e0_r = e4_ref["experiments"]["E0"]
    e4_r = e4_ref["experiments"]["E4"]
    e4_rp_gap = float(np.mean([abs(c["recall"] - c["precision"]) for c in e4_r["per_class"]]))

    print(f"  E0 Baseline     : Acc={e0_r['test_accuracy']*100:.2f}% | Macro-F1={e0_r['test_macro_f1']*100:.2f}% | CPU={e4_ref['cpu_latency_ms']['E0_baseline']:.2f} ms")
    print(f"  E4 MultiModal   : Acc={e4_r['test_accuracy']*100:.2f}% | Macro-F1={e4_r['test_macro_f1']*100:.2f}% | Mean|R-P|={e4_rp_gap*100:.2f}% | CPU={e4_ref['cpu_latency_ms']['StageB_multimodal']:.2f} ms")
    print(f"  E6 Raw          : Acc={res_raw['test_accuracy']*100:.2f}% | Macro-F1={res_raw['test_macro_f1']*100:.2f}% | Mean|R-P|={res_raw['mean_abs_recall_minus_precision']*100:.2f}% | CPU={latency_ms:.2f} ms")
    print(f"  E6 Val-Debiased : Acc={res_deb['test_accuracy']*100:.2f}% | Macro-F1={res_deb['test_macro_f1']*100:.2f}% | Mean|R-P|={res_deb['mean_abs_recall_minus_precision']*100:.2f}% | CPU={latency_ms:.2f} ms")

    print("\nPer-Class Residual Bias Comparison (E4 -> E6 Debiased):")
    for c4, c6 in zip(e4_r["per_class"], res_deb["per_class"]):
        rp4 = (c4["recall"] - c4["precision"]) * 100
        rp6 = c6["r_minus_p"] * 100
        print(
            f"  {c6['class_name']:<16} | E4 F1={c4['f1']*100:5.1f}% (R-P={rp4:+5.1f}%) -> "
            f"E6 F1={c6['f1']*100:5.1f}% (P={c6['precision']*100:5.1f}%, R={c6['recall']*100:5.1f}%, R-P={rp6:+5.1f}%)"
        )

    with open(RES_DIR / "history_E6.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    with open(RES_DIR / "e6_holdout_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "params": n_params,
                "model_size_mb": model_size_mb,
                "cpu_latency_ms": latency_ms,
                "val_debias_offsets": {STROKE_CLASSES[i]: round(float(debias_vec[i]), 4) for i in range(12)},
                "E4_mean_abs_rp_gap": round(e4_rp_gap, 4),
                "E6_raw": res_raw,
                "E6_debiased": res_deb,
            },
            f,
            indent=2,
        )

    append_experiment_log(
        {
            "exp_id": "E6",
            "name": "DebiasedMultiModalNet (Bio+Physics+CamElevAug+ValDebias)",
            "modalities": "Joints+Bio + Pos + Recovered Shuttle+Physics",
            "params": n_params,
            "model_size_mb": model_size_mb,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(va_deb_acc, 4),
            "best_val_macro_f1": round(va_deb_f1, 4),
            "train_time_sec": total_time,
            "cpu_latency_ms": latency_ms,
            "notes": "Adds 12 biomechanical + 6 post-impact physics features, synthetic camera-elevation aug, mild loss (power=0.18), AvgPool1d(2), and val-only prior debiasing.",
        }
    )
    print(f"\n[E6 Complete] Saved {ckpt_path}, checkpoints/e6_debias_params.npz, and results/e6_holdout_comparison.json.")


if __name__ == "__main__":
    main()
