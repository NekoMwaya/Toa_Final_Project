"""
ERA 222 Deep Learning Final Project — Train & Evaluate Non-CNN Paradigms (E7 BiLSTM & E8 BiLSTM-Transformer)

Conducts a 100% controlled 4-paradigm architecture comparison on the exact same ShuttleSet
30/5/5 match-disjoint split & Stage A recovered shuttle trajectories:
  - E0: Badminton1DCNN (Coursework 1D-CNN Baseline)
  - E4: MultiModalBadmintonNet (SE-ResTCN Convolutional Paradigm)
  - E7: MultiModalBiLSTM (Recurrent Paradigm)
  - E8: CrossModalBiLSTMTransformer (Hybrid Recurrent + Cross-Modal Multi-Head Transformer)

Outputs:
  - Checkpoints: `checkpoints/best_E7_bilstm.pt`, `checkpoints/best_E8_transformer.pt`
  - Logs:        `results/experiment_log.{json,csv}`, `results/history_E7.json`, `results/history_E8.json`
  - Metrics:     `results/sequence_models_holdout.json` (Locked holdout + E5 Blackout/10-FPS stress test)
  - Figures:     `results/figures/architecture_paradigm_comparison.png`
                 `results/figures/transformer_self_attention_heatmap.png`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data_pipeline import STROKE_CLASSES, TARGET_LEN, load_multimodal_cache, normalize_joints
from src.multimodal_model import (
    ClassBalancedFocalLoss,
    apply_court_mirror_np,
    build_debiased_features_np,
    compute_class_weights_from_train,
    count_parameters,
)
from src.sequence_models import CrossModalBiLSTMTransformer, MultiModalBiLSTM
from src.shuttle_inpainter import (
    PoseGuidedShuttleInpainter,
    build_pose_context_tensor_np,
    build_shuttle_inpainter_tensor_np,
    simulate_degradation_batch,
)
from train_baseline import append_experiment_log


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"


def predict_batched(
    model: nn.Module,
    pose_x: np.ndarray,
    court_x: np.ndarray,
    shuttle_x: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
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


def benchmark_cpu_latency(model: nn.Module) -> float:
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
        return round((time.perf_counter() - t0) / n_runs * 1000.0, 4)


def eval_detailed(y_true: np.ndarray, logits: np.ndarray) -> Dict:
    y_pred = logits.argmax(axis=1)
    ce = float(nn.CrossEntropyLoss()(torch.from_numpy(logits), torch.from_numpy(y_true)).item())
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(STROKE_CLASSES))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(STROKE_CLASSES))))
    per_class = [
        {
            "class_id": cid,
            "class_name": cname,
            "precision": round(float(prec[cid]), 4),
            "recall": round(float(rec[cid]), 4),
            "f1": round(float(f1c[cid]), 4),
            "support": int(sup[cid]),
        }
        for cid, cname in enumerate(STROKE_CLASSES)
    ]
    return {
        "test_loss": round(ce, 4),
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "mean_abs_rp_gap": round(float(np.mean(np.abs(rec - prec))), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def train_sequence_model(
    exp_id: str,
    name: str,
    model: nn.Module,
    ckpt_path: Path,
    data: Dict[str, np.ndarray],
    stats: Dict[str, np.ndarray],
    rec_cache: Dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    notes: str,
) -> Dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    j_mean, j_std = stats["joints_mean"], stats["joints_std"]
    j_tr, p_tr, pv_tr = data["joints_train"], rec_cache["pos_filled_train"], data["pos_vis_train"]
    s_tr, sv_tr, y_tr = rec_cache["shuttle_recovered_train"], data["shuttle_vis_train"], data["y_train"]

    j_va, p_va, pv_va = data["joints_val"], rec_cache["pos_filled_val"], data["pos_vis_val"]
    s_va, sv_va, y_va = rec_cache["shuttle_recovered_val"], data["shuttle_vis_val"], data["y_val"]

    va_pose, va_court, va_shuttle = build_debiased_features_np(j_va, p_va, pv_va, s_va, sv_va, j_mean, j_std)

    n_params = count_parameters(model)
    cls_weights = compute_class_weights_from_train(y_tr, num_classes=len(STROKE_CLASSES), power=0.25).to(device)
    criterion = ClassBalancedFocalLoss(class_weights=cls_weights, gamma=1.2, label_smoothing=0.05)
    ce_eval = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    n_tr = len(y_tr)
    best_val_f1, best_val_acc, best_val_loss, best_epoch = -1.0, 0.0, float("inf"), -1
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": [], "lr": []}
    t_total0 = time.perf_counter()

    print(f"\n=== [{exp_id}] {name} | Params={n_params:,} ===")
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
            # 15% shuttle degradation resilience augmentation (matching E4 for fair E5 stress testing)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = len(idx)
            tr_loss_s += loss.item() * bs
            tr_corr += (logits.argmax(dim=1) == yb_t).sum().item()
            tr_tot += bs

        scheduler.step()

        va_logits = predict_batched(model, va_pose, va_court, va_shuttle, device)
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
            best_val_f1, best_val_acc, best_val_loss, best_epoch = va_f1, va_acc, va_loss, epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = "*BEST*"

        print(
            f"{epoch:3d}/{epochs:<3d} | {tr_loss:8.4f} | {tr_acc*100:6.2f}% | "
            f"{va_loss:8.4f} | {va_acc*100:6.2f}% | {va_f1*100:6.2f}% | {lr_now:8.1e} | {dt:4.1f}s {mark}"
        )

    total_time = round(time.perf_counter() - t_total0, 2)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 3)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.to("cpu").eval()
    latency_ms = benchmark_cpu_latency(model)

    with open(RES_DIR / f"history_{exp_id}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    append_experiment_log(
        {
            "exp_id": exp_id,
            "name": name,
            "modalities": "Joints+Bio + Pos + Recovered Shuttle+Physics",
            "params": n_params,
            "model_size_mb": model_size_mb,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_val_macro_f1": round(best_val_f1, 4),
            "train_time_sec": total_time,
            "cpu_latency_ms": latency_ms,
            "notes": notes,
        }
    )

    print(
        f"[{exp_id} Complete] Best Epoch {best_epoch} | Val Acc={best_val_acc*100:.2f}% | "
        f"Val Macro-F1={best_val_f1*100:.2f}% | CPU={latency_ms:.2f} ms/clip | Size={model_size_mb:.2f} MB"
    )
    return {"params": n_params, "model_size_mb": model_size_mb, "cpu_latency_ms": latency_ms, "train_time_sec": total_time}


def make_blackout(shuttle_gt: np.ndarray, gt_vis: np.ndarray, frac: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    N, T, _ = shuttle_gt.shape
    s_deg = shuttle_gt.astype(np.float32).copy()
    v_sim = (gt_vis > 0.5).astype(np.float32).copy()
    blen = int(round(T * frac))
    for i in range(N):
        c = int(rng.integers(12, 19))
        st = max(0, min(T - blen, c - blen // 2))
        v_sim[i, st : st + blen] = 0.0
    s_deg[v_sim < 0.5] = 0.0
    return s_deg, v_sim


def run_inpainter_cpu(inpainter: PoseGuidedShuttleInpainter, s_deg: np.ndarray, v_sim: np.ndarray, pose_ctx: np.ndarray) -> np.ndarray:
    inpainter.eval()
    out = np.empty_like(s_deg, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(s_deg), 256):
            e = min(len(s_deg), s + 256)
            sf_np, pf_np = build_shuttle_inpainter_tensor_np(s_deg[s:e], v_sim[s:e])
            pred = inpainter(torch.from_numpy(sf_np), torch.from_numpy(pf_np), torch.from_numpy(pose_ctx[s:e])).numpy()
            obs = v_sim[s:e] > 0.5
            pred[obs] = s_deg[s:e][obs]
            out[s:e] = pred
    return out


def generate_paradigm_figures(
    e0_r: Dict,
    e4_r: Dict,
    e7_r: Dict,
    e8_r: Dict,
    meta_map: Dict[str, Dict],
    m8: CrossModalBiLSTMTransformer,
    te_pose: np.ndarray,
    te_court: np.ndarray,
    te_shuttle: np.ndarray,
    y_te: np.ndarray,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # --- Figure 1: 4-Paradigm Accuracy/Macro-F1 Bar + WP2 Latency-vs-Accuracy Pareto ---
    labels = ["E0\n1D-CNN\n(Baseline)", "E4\nSE-ResTCN\n(Conv)", "E7\nBiLSTM\n(Recurrent)", "E8\nBiLSTM-\nTransformer"]
    accs = [e0_r["test_accuracy"] * 100, e4_r["test_accuracy"] * 100, e7_r["test_accuracy"] * 100, e8_r["test_accuracy"] * 100]
    mf1s = [e0_r["test_macro_f1"] * 100, e4_r["test_macro_f1"] * 100, e7_r["test_macro_f1"] * 100, e8_r["test_macro_f1"] * 100]
    lats = [meta_map["E0"]["lat"], meta_map["E4"]["lat"], meta_map["E7"]["lat"], meta_map["E8"]["lat"]]
    params_k = [meta_map["E0"]["params"] / 1e3, meta_map["E4"]["params"] / 1e3, meta_map["E7"]["params"] / 1e3, meta_map["E8"]["params"] / 1e3]
    cols = ["#64748b", "#0284c7", "#16a34a", "#7c3aed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=220)
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, accs, w, color=cols, edgecolor="white", label="Test Accuracy (%)")
    b2 = ax1.bar(x + w / 2, mf1s, w, color=cols, alpha=0.58, hatch="//", edgecolor="white", label="Test Macro-F1 (%)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(70, 91)
    ax1.set_ylabel("Unseen 5-Match Holdout Score (%)")
    ax1.set_title("4-Paradigm Architecture Comparison (n = 3,337)")
    ax1.legend(loc="lower right", fontsize=8.5)

    # WP2 Pareto scatter: CPU Latency vs Macro-F1 (bubble size = parameter count)
    offsets = [(10, 6), (-12, -26), (-68, 16), (12, -20)]
    for i in range(len(labels)):
        ax2.scatter(lats[i], mf1s[i], s=params_k[i] * 0.55, color=cols[i], alpha=0.85, edgecolors="#0f172a", lw=1.2, zorder=5)
        short_nm = ["E0 1D-CNN", "E4 ResTCN", "E7 BiLSTM", "E8 BiLSTM-TF"][i]
        ax2.annotate(
            f"{short_nm}\n({params_k[i]:.0f}K, {lats[i]:.1f}ms)",
            (lats[i], mf1s[i]),
            xytext=offsets[i],
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=cols[i],
        )
    ax2.set_xlabel("Classifier CPU Inference Latency (ms / clip, Lower is Faster)")
    ax2.set_ylabel("Unseen Test Macro-F1 (%)")
    ax2.set_title("WP2 Trade-Off: Macro-F1 vs. CPU Latency & Parameter Count")
    ax2.set_xlim(0, max(lats) * 1.32)
    ax2.set_ylim(74, max(mf1s) + 3.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "architecture_paradigm_comparison.png")
    plt.close(fig)

    # --- Figure 2: 30x30 Multi-Head Transformer Self-Attention Heatmaps ---
    m8.eval()
    target_classes = [(4, "Push"), (1, "Cross-Court Net"), (8, "Smash")]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=220)
    with torch.no_grad():
        for ax, (cid, cname) in zip(axes, target_classes):
            cands = np.flatnonzero(y_te == cid)
            # Pick a cleanly predicted high-confidence example
            best_i = int(cands[0])
            best_p = -1.0
            for ci in cands[:80]:
                lg = m8(torch.from_numpy(te_pose[ci:ci+1]), torch.from_numpy(te_court[ci:ci+1]), torch.from_numpy(te_shuttle[ci:ci+1]))
                pr = torch.softmax(lg, dim=-1)[0, cid].item()
                if pr > best_p:
                    best_p, best_i = pr, int(ci)
            _, ex = m8(
                torch.from_numpy(te_pose[best_i:best_i+1]),
                torch.from_numpy(te_court[best_i:best_i+1]),
                torch.from_numpy(te_shuttle[best_i:best_i+1]),
                return_extras=True,
            )
            sa = ex["self_attn"][0].numpy()  # (30, 30)
            im = ax.imshow(sa, cmap="magma", origin="lower", aspect="auto")
            ax.axvline(15, color="#38bdf8", ls="--", lw=1.0, alpha=0.8)
            ax.axhline(15, color="#38bdf8", ls="--", lw=1.0, alpha=0.8)
            ax.set_xlabel("Key Frame (t = 0..29)")
            ax.set_title(f"{cname} (Conf={best_p*100:.1f}%)\nGlobal 30×30 Self-Attention", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Query Frame (t = 0..29)")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02, label="Attention Weight")
    fig.suptitle("E8 CrossModalBiLSTMTransformer: Global Frame-to-Frame Multi-Head Self-Attention (Dashed = Impact Frame 15)", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.14, top=0.82, wspace=0.22)
    fig.savefig(FIG_DIR / "transformer_self_attention_heatmap.png")
    plt.close(fig)
    print(f"Generated {FIG_DIR / 'architecture_paradigm_comparison.png'} and {FIG_DIR / 'transformer_self_attention_heatmap.png'}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate E7 BiLSTM and E8 CrossModalBiLSTMTransformer.")
    parser.add_argument("--epochs-lstm", type=int, default=20)
    parser.add_argument("--epochs-tf", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, stats = load_multimodal_cache(ROOT)
    rec_cache = dict(np.load(CACHE_DIR / "recovered_shuttle.npz", allow_pickle=False))

    # 1. Train E7 MultiModalBiLSTM
    ckpt_e7 = CKPT_DIR / "best_E7_bilstm.pt"
    m7 = MultiModalBiLSTM(num_classes=len(STROKE_CLASSES)).to(device)
    info7 = train_sequence_model(
        exp_id="E7",
        name="MultiModalBiLSTM (Recurrent Paradigm + Gated Fusion)",
        model=m7,
        ckpt_path=ckpt_e7,
        data=data,
        stats=stats,
        rec_cache=rec_cache,
        epochs=args.epochs_lstm,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
        notes="2-layer Bidirectional LSTM + Temporal Attention on Stage A recovered shuttle + biomechanical/physics streams.",
    )

    # 2. Train E8 CrossModalBiLSTMTransformer
    ckpt_e8 = CKPT_DIR / "best_E8_transformer.pt"
    m8 = CrossModalBiLSTMTransformer(num_classes=len(STROKE_CLASSES)).to(device)
    info8 = train_sequence_model(
        exp_id="E8",
        name="CrossModalBiLSTMTransformer (Cross-Attn + BiLSTM + 2L Transformer)",
        model=m8,
        ckpt_path=ckpt_e8,
        data=data,
        stats=stats,
        rec_cache=rec_cache,
        epochs=args.epochs_tf,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
        notes="Cross-Modal Shuttle<->Pose Multi-Head Attention + BiLSTM + 2-Layer 4-Head Pre-Norm Transformer Encoder.",
    )

    # 3. Locked ONE-SHOT Holdout Test Evaluation (n = 3,337)
    j_mean, j_std = stats["joints_mean"], stats["joints_std"]
    j_te, p_te, pv_te = data["joints_test"], rec_cache["pos_filled_test"], data["pos_vis_test"]
    s_te, sv_te, y_te = rec_cache["shuttle_recovered_test"], data["shuttle_vis_test"], data["y_test"]
    te_pose, te_court, te_shuttle = build_debiased_features_np(j_te, p_te, pv_te, s_te, sv_te, j_mean, j_std)

    m7.load_state_dict(torch.load(ckpt_e7, map_location="cpu", weights_only=True))
    m8.load_state_dict(torch.load(ckpt_e8, map_location="cpu", weights_only=True))
    m7.to("cpu").eval(); m8.to("cpu").eval()

    res_e7 = eval_detailed(y_te, predict_batched(m7, te_pose, te_court, te_shuttle, torch.device("cpu")))
    res_e8 = eval_detailed(y_te, predict_batched(m8, te_pose, te_court, te_shuttle, torch.device("cpu")))

    prev = json.loads((RES_DIR / "final_holdout_metrics.json").read_text(encoding="utf-8"))
    e0_r, e4_r = prev["experiments"]["E0"], prev["experiments"]["E4"]

    print("\n=== LOCKED 4-PARADIGM HOLDOUT COMPARISON (5 Unseen Matches, n = 3,337) ===")
    print(f"{'Exp':<4} | {'Architecture Paradigm':<45} | {'TestAcc':>8} | {'MacroF1':>8} | {'W-F1':>8} | {'CE':>7} | {'Params':>9} | {'CPU ms':>7}")
    print("-" * 112)
    for eid, nm, r, npa, lat in [
        ("E0", "Badminton1DCNN (Coursework 1D-CNN Baseline)", e0_r, 374156, prev["cpu_latency_ms"]["E0_baseline"]),
        ("E4", "MultiModalBadmintonNet (SE-ResTCN Conv)", e4_r, 938532, prev["cpu_latency_ms"]["StageB_multimodal"]),
        ("E7", "MultiModalBiLSTM (2L Bidirectional LSTM)", res_e7, info7["params"], info7["cpu_latency_ms"]),
        ("E8", "CrossModalBiLSTMTransformer (Hybrid TF)", res_e8, info8["params"], info8["cpu_latency_ms"]),
    ]:
        print(
            f"{eid:<4} | {nm:<45} | {r['test_accuracy']*100:7.2f}% | {r['test_macro_f1']*100:7.2f}% | "
            f"{r['test_weighted_f1']*100:7.2f}% | {r['test_loss']:7.4f} | {npa:9,d} | {lat:7.3f}"
        )

    # 4. E5 Robustness Stress Test for E7 & E8 under 50%/70% Blackout & 10-FPS Slow Video
    print("\n=== E5 BAD-LIGHTING & SLOW-FPS STRESS TEST: E4 (TCN) vs E7 (BiLSTM) vs E8 (BiLSTM-TF) ===")
    inpainter = PoseGuidedShuttleInpainter()
    inpainter.load_state_dict(torch.load(CKPT_DIR / "shuttle_inpainter.pt", map_location="cpu", weights_only=True))
    inpainter.eval()
    j_te_norm = normalize_joints(j_te, stats)
    pose_ctx_te = build_pose_context_tensor_np(j_te_norm, p_te, pv_te)
    s_te_raw = data["shuttle_test"]

    e5_seq: Dict[str, Dict] = {}
    for idx_s, (key, kind, frac) in enumerate([("blackout_50", "blackout", 0.50), ("blackout_70", "blackout", 0.70), ("slow_10fps", "slow10", 0.0)]):
        rng_s = np.random.default_rng(7000 + (2 if key == "blackout_50" else (3 if key == "blackout_70" else 4)))
        if kind == "blackout":
            s_deg, v_sim = make_blackout(s_te_raw, sv_te, frac=frac, rng=rng_s)
        else:
            s_deg, v_sim = simulate_degradation_batch(s_te_raw, sv_te, mode="slow_fps_10fps", rng=rng_s)
        s_rec = run_inpainter_cpu(inpainter, s_deg, v_sim, pose_ctx_te)
        px_d, cx_d, sx_d = build_debiased_features_np(j_te, p_te, pv_te, s_rec, v_sim, j_mean, j_std)
        r7_d = eval_detailed(y_te, predict_batched(m7, px_d, cx_d, sx_d, torch.device("cpu")))
        r8_d = eval_detailed(y_te, predict_batched(m8, px_d, cx_d, sx_d, torch.device("cpu")))
        r4_ref = prev["e5_robustness"][key]["E4_proposed"]
        e5_seq[key] = {
            "E4_TCN": r4_ref,
            "E7_BiLSTM": {"acc": r7_d["test_accuracy"], "macro_f1": r7_d["test_macro_f1"]},
            "E8_BiLSTM_Transformer": {"acc": r8_d["test_accuracy"], "macro_f1": r8_d["test_macro_f1"]},
        }
        print(
            f"  {key:<12} | E4 TCN: {r4_ref['acc']*100:5.2f}% ({r4_ref['macro_f1']*100:5.2f}% F1) | "
            f"E7 BiLSTM: {r7_d['test_accuracy']*100:5.2f}% ({r7_d['test_macro_f1']*100:5.2f}% F1) | "
            f"E8 BiLSTM-TF: {r8_d['test_accuracy']*100:5.2f}% ({r8_d['test_macro_f1']*100:5.2f}% F1)"
        )

    # Save JSON summary & generate figures
    meta_map = {
        "E0": {"params": 374156, "lat": prev["cpu_latency_ms"]["E0_baseline"]},
        "E4": {"params": 938532, "lat": prev["cpu_latency_ms"]["StageB_multimodal"]},
        "E7": {"params": info7["params"], "lat": info7["cpu_latency_ms"]},
        "E8": {"params": info8["params"], "lat": info8["cpu_latency_ms"]},
    }
    generate_paradigm_figures(e0_r, e4_r, res_e7, res_e8, meta_map, m8, te_pose, te_court, te_shuttle, y_te)

    out_json = {
        "E7_BiLSTM": {**info7, "holdout": res_e7},
        "E8_BiLSTM_Transformer": {**info8, "holdout": res_e8},
        "e5_stress_comparison": e5_seq,
    }
    with open(RES_DIR / "sequence_models_holdout.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\n[E7 & E8 Complete] Saved results/sequence_models_holdout.json and paradigm/attention figures.")


if __name__ == "__main__":
    main()
