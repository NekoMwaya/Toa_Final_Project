"""
ERA 222 Deep Learning Final Project — Locked Final Holdout Evaluation, E5 Stress Test & Figures

Evaluates all validation-selected models (E0–E4) ONCE on the untouched 5-match test holdout
(Matches 39, 40, 42, 43, 44; n = 3,337 clips) under identical CPU measurement conditions:
  1. Comparative Table: E0 Baseline vs. E1 vs. E2 vs. E3 vs. E4 Proposed
  2. Per-class Precision / Recall / F1 & Top Confused Pairs comparison (E0 vs. E4)
  3. E5 End-to-End Degradation Stress Test: evaluates E2 (Raw) vs. E3 (Linear) vs.
     E4 (Stage A Pose-Guided Recovery + Stage B Gated Fusion) under simulated bad-lighting
     blackouts (30%, 50%, 70%), 10-FPS slow video, and blackout+jitter!
  4. Exports 10 curated unseen test clips into `sample_inputs/` so anyone cloning the repo
     can run `py infer.py` and `py demo_app.py` on CPU without downloading the full dataset.
  5. Generates 7 high-DPI report-ready figures in `results/figures/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.baseline_model import Badminton1DCNN, count_parameters as count_params_base
from src.data_pipeline import STROKE_CLASSES, TARGET_LEN, load_multimodal_cache, normalize_joints
from src.multimodal_model import (
    MultiModalBadmintonNet,
    SkeletonUpgradedNet,
    build_multimodal_features_np,
    count_parameters,
)
from src.shuttle_inpainter import (
    PoseGuidedShuttleInpainter,
    build_pose_context_tensor_np,
    build_shuttle_inpainter_tensor_np,
    classical_interpolate_batch,
    compute_trajectory_metrics,
    simulate_degradation_batch,
)


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
SAMPLE_DIR = ROOT / "sample_inputs"

COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def eval_predictions(y_true: np.ndarray, logits: np.ndarray) -> Dict:
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    y_pred = probs.argmax(axis=1)
    ce = float(nn.CrossEntropyLoss()(torch.from_numpy(logits), torch.from_numpy(y_true)).item())
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(STROKE_CLASSES))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(STROKE_CLASSES))))

    per_class = []
    for cid, cname in enumerate(STROKE_CLASSES):
        per_class.append({
            "class_id": cid,
            "class_name": cname,
            "precision": round(float(prec[cid]), 4),
            "recall": round(float(rec[cid]), 4),
            "f1": round(float(f1c[cid]), 4),
            "support": int(sup[cid]),
        })

    # Top off-diagonal confusions
    confused = []
    for r in range(len(STROKE_CLASSES)):
        row_sum = max(1, int(cm[r].sum()))
        for c in range(len(STROKE_CLASSES)):
            if r != c and cm[r, c] > 0:
                confused.append({
                    "true_class": STROKE_CLASSES[r],
                    "pred_class": STROKE_CLASSES[c],
                    "count": int(cm[r, c]),
                    "pct_of_true": round(100.0 * cm[r, c] / row_sum, 2),
                })
    confused.sort(key=lambda d: d["count"], reverse=True)

    return {
        "test_loss": round(ce, 4),
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "top_confused_pairs": confused[:10],
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred,
        "probs": probs,
    }


def predict_batched_mm(
    model: nn.Module,
    pose_x: np.ndarray,
    court_x: np.ndarray,
    shuttle_x: np.ndarray,
    return_extras: bool = False,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    model.eval()
    logits_ls, attn_ls, gate_ls = [], [], []
    with torch.no_grad():
        for s in range(0, len(pose_x), batch_size):
            e = min(len(pose_x), s + batch_size)
            px = torch.from_numpy(pose_x[s:e])
            cx = torch.from_numpy(court_x[s:e])
            sx = torch.from_numpy(shuttle_x[s:e])
            if return_extras:
                lg, ex = model(px, cx, sx, return_extras=True)
                attn_ls.append(ex["temporal_attn"].numpy())
                gate_ls.append(ex["modality_gates"].numpy())
            else:
                lg = model(px, cx, sx)
            logits_ls.append(lg.numpy())
    logits = np.concatenate(logits_ls, axis=0)
    if return_extras:
        return logits, np.concatenate(attn_ls, axis=0), np.concatenate(gate_ls, axis=0)
    return logits, None, None


def predict_batched_single(model: nn.Module, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    logits_ls = []
    with torch.no_grad():
        for s in range(0, len(x), batch_size):
            e = min(len(x), s + batch_size)
            logits_ls.append(model(torch.from_numpy(x[s:e])).numpy())
    return np.concatenate(logits_ls, axis=0)


def measure_latency_ms(fn, n_warmup: int = 20, n_runs: int = 150) -> float:
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn()
        return round((time.perf_counter() - t0) / n_runs * 1000.0, 4)


def run_inpainter_cpu(
    inpainter: PoseGuidedShuttleInpainter,
    s_deg: np.ndarray,
    v_sim: np.ndarray,
    pose_ctx: np.ndarray,
    preserve_observed: bool,
    batch_size: int = 256,
) -> np.ndarray:
    inpainter.eval()
    out = np.empty_like(s_deg, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(s_deg), batch_size):
            e = min(len(s_deg), s + batch_size)
            sf_np, pf_np = build_shuttle_inpainter_tensor_np(s_deg[s:e], v_sim[s:e])
            pred = inpainter(
                torch.from_numpy(sf_np),
                torch.from_numpy(pf_np),
                torch.from_numpy(pose_ctx[s:e]),
            ).numpy()
            if preserve_observed:
                obs = v_sim[s:e] > 0.5
                pred[obs] = s_deg[s:e][obs]
            out[s:e] = pred
    return out


def make_custom_blackout(
    shuttle_gt: np.ndarray,
    gt_vis: np.ndarray,
    frac: float,
    rng: np.random.Generator,
    add_jitter: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic blackout of exact fraction of the 30-frame window centered near impact."""
    N, T, _ = shuttle_gt.shape
    s_deg = shuttle_gt.astype(np.float32).copy()
    v_sim = (gt_vis > 0.5).astype(np.float32).copy()
    blen = int(round(T * frac))
    if blen > 0:
        for i in range(N):
            center = int(rng.integers(12, 19))
            start = max(0, min(T - blen, center - blen // 2))
            v_sim[i, start : start + blen] = 0.0
    if add_jitter:
        obs = v_sim > 0.5
        noise = rng.normal(0.0, 0.015, size=s_deg.shape).astype(np.float32)
        s_deg = np.where(obs[:, :, None], np.clip(s_deg + noise, 0.0, 1.0), 0.0)
    else:
        s_deg[v_sim < 0.5] = 0.0
    return s_deg, v_sim


def draw_skeleton_on_court(ax, joints_frame_68: np.ndarray, pos_frame_2x2: np.ndarray, scale: float = 0.22) -> None:
    """Plot scaled 2D COCO skeletons anchored at player court positions for visual clarity."""
    pts = joints_frame_68.reshape(2, 17, 2)
    colors = ["#2563eb", "#ea580c"]
    for p in range(2):
        anchor = pos_frame_2x2[p]
        if np.all(anchor == 0):
            continue
        xy = pts[p] * scale + anchor[None, :]
        for a, b in COCO_EDGES:
            ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=colors[p], lw=1.2, alpha=0.55)
        ax.scatter(xy[:, 0], xy[:, 1], s=7, color=colors[p], alpha=0.65)


def export_bundled_samples(
    data: Dict[str, np.ndarray],
    res_e0: Dict,
    res_e4: Dict,
) -> None:
    """Export 10 curated unseen test clip triplets into `sample_inputs/` for zero-retraining CPU demos."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    y_te = data["y_test"]
    j_te = data["joints_test"]
    p_te = data["pos_test"]
    pv_te = data["pos_vis_test"]
    s_te = data["shuttle_test"]
    sv_te = data["shuttle_vis_test"]
    names_te = data["clip_name_test"]
    mid_te = data["match_id_test"]

    p0 = res_e0["y_pred"]
    p4 = res_e4["y_pred"]
    prob4 = res_e4["probs"]

    # Target curated showcase clips covering key confusion breakthroughs + natural dropouts + 1 failure case
    specs = [
        ("01_push_baseline_fail_ours_pass", lambda i: y_te[i] == 4 and p0[i] == 3 and p4[i] == 4 and sv_te[i].sum() == 30),
        ("02_crosscourt_baseline_fail_ours_pass", lambda i: y_te[i] == 1 and p0[i] == 7 and p4[i] == 1 and sv_te[i].sum() == 30),
        ("03_smash_baseline_fail_ours_pass", lambda i: y_te[i] == 8 and p0[i] == 0 and p4[i] == 8 and sv_te[i].sum() == 30),
        ("04_drop_baseline_fail_ours_pass", lambda i: y_te[i] == 0 and p0[i] == 8 and p4[i] == 0 and sv_te[i].sum() == 30),
        ("05_drive_baseline_fail_ours_pass", lambda i: y_te[i] == 2 and p0[i] != 2 and p4[i] == 2 and sv_te[i].sum() == 30),
        ("06_real_dropout_push_recovery", lambda i: y_te[i] == 4 and p4[i] == 4 and 12 <= sv_te[i].sum() <= 23),
        ("07_real_dropout_smash_recovery", lambda i: y_te[i] == 8 and p4[i] == 8 and 12 <= sv_te[i].sum() <= 23),
        ("08_lob_lift_clean", lambda i: y_te[i] == 3 and p4[i] == 3 and sv_te[i].sum() == 30),
        ("09_clear_clean", lambda i: y_te[i] == 11 and p4[i] == 11 and sv_te[i].sum() == 30),
        ("10_hard_error_case", lambda i: y_te[i] == 4 and p4[i] != 4 and sv_te[i].sum() >= 25),
    ]

    manifest = []
    used = set()
    for tag, cond in specs:
        cands = [i for i in range(len(y_te)) if i not in used and cond(i)]
        if not cands:
            cands = [i for i in range(len(y_te)) if i not in used and p4[i] == y_te[i]]
        # Prefer high-confidence E4 predictions for clarity (except error case)
        if "error" not in tag:
            cands.sort(key=lambda i: float(prob4[i, y_te[i]]), reverse=True)
        idx = cands[0]
        used.add(idx)

        np.savez(
            SAMPLE_DIR / f"{tag}.npz",
            joints=j_te[idx],
            pos=p_te[idx],
            pos_vis=pv_te[idx],
            shuttle=s_te[idx],
            shuttle_vis=sv_te[idx],
            label=np.int64(y_te[idx]),
            match_id=np.int32(mid_te[idx]),
            clip_name=str(names_te[idx]),
        )
        manifest.append({
            "file": f"{tag}.npz",
            "clip_name": str(names_te[idx]),
            "match_id": int(mid_te[idx]),
            "true_label": STROKE_CLASSES[int(y_te[idx])],
            "true_class_id": int(y_te[idx]),
            "observed_shuttle_frames": int(sv_te[idx].sum()),
            "baseline_e0_pred": STROKE_CLASSES[int(p0[idx])],
            "proposed_e4_pred": STROKE_CLASSES[int(p4[idx])],
        })

    with open(SAMPLE_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Exported {len(manifest)} curated unseen test clips to {SAMPLE_DIR}/")


def generate_figures(
    data: Dict[str, np.ndarray],
    stats: Dict[str, np.ndarray],
    rec_cache: Dict[str, np.ndarray],
    inpainter: PoseGuidedShuttleInpainter,
    res_e0: Dict,
    res_e4: Dict,
    e4_attn: np.ndarray,
    e4_gates: np.ndarray,
    stage_a_json: Dict,
    e5_results: Dict,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # --- Figure 1: Stage A Stress Benchmark Bar Chart ---
    regimes = ["mild_blackout", "severe_bad_lighting", "slow_fps_10fps", "bad_lighting_plus_jitter"]
    reg_labels = ["Mild Blackout\n(4–8 frames)", "Severe Bad Lighting\n(12–16 frames)", "Slow FPS\n(30→10 FPS)", "Bad Lighting\n+ Jitter/Spikes"]
    methods = ["Nearest", "Linear", "CubicSpline", "ShuttleOnly_TCN", "PoseGuided_TCN"]
    colors = ["#94a3b8", "#64748b", "#a855f7", "#f59e0b", "#0284c7"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
    x = np.arange(len(regimes))
    width = 0.15
    for m_i, m in enumerate(methods):
        vals = [stage_a_json["stress_benchmark"][r][m]["mean_pixel_err_720p"] for r in regimes]
        bars = ax.bar(x + (m_i - 2) * width, vals, width, label=m, color=colors[m_i], edgecolor="white")
        if m == "PoseGuided_TCN":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}px", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0369a1")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylabel("Mean Masked Euclidean Error (720p Pixels, Lower is Better)")
    ax.set_title("Stage A: Shuttlecock Trajectory Recovery Error Across Bad-Lighting & Slow-FPS Regimes (n=2,038 Clean Test Clips)")
    ax.legend(frameon=True, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "stage_a_stress_benchmark.png")
    plt.close(fig)

    # --- Figure 2: Stage A Visual Recovery Gallery (6 Test Clips) ---
    sv_te = data["shuttle_vis_test"]
    clean_idx = np.flatnonzero(sv_te.sum(axis=1) == TARGET_LEN)
    rng_g = np.random.default_rng(77)
    chosen = rng_g.choice(clean_idx, size=6, replace=False)

    j_norm_c = normalize_joints(data["joints_test"][chosen], stats)
    p_fill_c = rec_cache["pos_filled_test"][chosen]
    pv_c = data["pos_vis_test"][chosen]
    pc_c = build_pose_context_tensor_np(j_norm_c, p_fill_c, pv_c)
    s_gt_c = data["shuttle_test"][chosen]
    v_gt_c = sv_te[chosen].astype(np.float32)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8), dpi=220)
    modes_g = ["severe_bad_lighting", "severe_bad_lighting", "slow_fps_10fps", "slow_fps_10fps", "bad_lighting_plus_jitter", "bad_lighting_plus_jitter"]
    mode_titles = ["Severe Blackout (14f)", "Severe Blackout (15f)", "Slow FPS (10 FPS)", "Slow FPS (10 FPS)", "Blackout + Jitter", "Blackout + Jitter"]

    for k, ax in enumerate(axes.flat):
        s_deg, v_sim = simulate_degradation_batch(s_gt_c[k:k+1], v_gt_c[k:k+1], mode=modes_g[k], rng=np.random.default_rng(500 + k))
        lin_p = classical_interpolate_batch(s_deg, v_sim, method="linear")[0]
        nn_p = run_inpainter_cpu(inpainter, s_deg, v_sim, pc_c[k:k+1], preserve_observed=(modes_g[k] != "bad_lighting_plus_jitter"))[0]
        gt_p = s_gt_c[k]
        obs = v_sim[0] > 0.5

        draw_skeleton_on_court(ax, data["joints_test"][chosen[k]][:, 15], p_fill_c[k, 15], scale=0.22)
        ax.plot(gt_p[:, 0], gt_p[:, 1], "--", color="#16a34a", lw=2.0, label="Ground Truth")
        ax.plot(lin_p[:, 0], lin_p[:, 1], ":", color="#64748b", lw=1.8, label="Linear Interp")
        ax.plot(nn_p[:, 0], nn_p[:, 1], "-", color="#0284c7", lw=2.4, label="Pose-Guided TCN")
        ax.scatter(s_deg[0, obs, 0], s_deg[0, obs, 1], c="#dc2626", s=18, zorder=5, label="Observed Pts")

        m_lin = compute_trajectory_metrics(lin_p[None], gt_p[None], v_gt_c[k:k+1], v_sim)["mean_pixel_err_720p"]
        m_nn = compute_trajectory_metrics(nn_p[None], gt_p[None], v_gt_c[k:k+1], v_sim)["mean_pixel_err_720p"]
        stroke_nm = STROKE_CLASSES[int(data["y_test"][chosen[k]])]
        ax.set_title(f"{stroke_nm} | {mode_titles[k]}\nLinear: {m_lin:.1f}px → Ours: {m_nn:.1f}px", fontsize=9.5)
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.95, 0.05)  # Invert Y to match broadcast camera coordinates
        if k == 0:
            ax.legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Stage A Qualitative Recovery: Pose-Guided TCN Reconstructs Impact Curves Where Linear Fails", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "stage_a_recovery_examples.png")
    plt.close(fig)

    # --- Figure 3: Training & Validation Loss / Macro-F1 Learning Curves (E0 vs E4) ---
    h0 = json.loads((RES_DIR / "history_E0_baseline.json").read_text(encoding="utf-8"))
    h4 = json.loads((RES_DIR / "history_E4.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    ax1.plot(h0["epoch"], h0["train_loss"], "--", color="#64748b", label="E0 Train CE")
    ax1.plot(h0["epoch"], h0["val_loss"], "-", color="#475569", lw=2.0, label="E0 Val CE")
    ax1.plot(h4["epoch"], h4["val_loss"], "-", color="#0284c7", lw=2.4, label="E4 Proposed Val CE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Validation Loss Trajectory (Overfitting Suppression)")
    ax1.legend()

    ax2.plot(h0["epoch"], [v * 100 for v in h0["val_macro_f1"]], "--", color="#475569", lw=2.0, label="E0 Baseline Val Macro-F1")
    ax2.plot(h0["epoch"], [v * 100 for v in h0["val_acc"]], ":", color="#94a3b8", lw=1.8, label="E0 Baseline Val Acc")
    ax2.plot(h4["epoch"], [v * 100 for v in h4["val_macro_f1"]], "-", color="#0284c7", lw=2.5, label="E4 Proposed Val Macro-F1")
    ax2.plot(h4["epoch"], [v * 100 for v in h4["val_acc"]], "-", color="#16a34a", lw=2.0, label="E4 Proposed Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Validation Accuracy & Macro-F1 Learning Curves")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "loss_and_f1_curves.png")
    plt.close(fig)

    # --- Figure 4: Side-by-Side Normalized Confusion Matrices (E0 vs E4) ---
    cm0 = np.array(res_e0["confusion_matrix"], dtype=np.float64)
    cm4 = np.array(res_e4["confusion_matrix"], dtype=np.float64)
    cm0_n = cm0 / np.maximum(cm0.sum(axis=1, keepdims=True), 1) * 100.0
    cm4_n = cm4 / np.maximum(cm4.sum(axis=1, keepdims=True), 1) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=220)
    for ax, cm_n, title in [
        (ax1, cm0_n, f"E0 Coursework Baseline\nTest Acc={res_e0['test_accuracy']*100:.2f}% | Macro-F1={res_e0['test_macro_f1']*100:.2f}%"),
        (ax2, cm4_n, f"E4 Proposed (Pose-Guided Recovery + Multi-Modal)\nTest Acc={res_e4['test_accuracy']*100:.2f}% | Macro-F1={res_e4['test_macro_f1']*100:.2f}%"),
    ]:
        im = ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels(STROKE_CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(STROKE_CLASSES, fontsize=8)
        ax.set_xlabel("Predicted Stroke")
        ax.set_ylabel("True Stroke")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for r in range(12):
            for c in range(12):
                val = cm_n[r, c]
                if val >= 2.0 or r == c:
                    ax.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if val > 55 else "#0f172a")
    fig.colorbar(im, ax=[ax1, ax2], fraction=0.022, pad=0.02, label="Row-Normalized Recall (%)")
    fig.subplots_adjust(left=0.09, right=0.89, bottom=0.19, top=0.88, wspace=0.28)
    fig.savefig(FIG_DIR / "confusion_matrix_comparison.png")
    plt.close(fig)

    # --- Figure 5: Per-Class F1-Score Improvement Bar Chart ---
    f1_0 = [c["f1"] * 100 for c in res_e0["per_class"]]
    f1_4 = [c["f1"] * 100 for c in res_e4["per_class"]]
    deltas = [a - b for a, b in zip(f1_4, f1_0)]
    order = np.argsort(deltas)[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=220)
    y_pos = np.arange(12)
    h = 0.36
    ax.barh(y_pos + h / 2, [f1_0[i] for i in order], h, color="#94a3b8", label="E0 Baseline 1D-CNN")
    ax.barh(y_pos - h / 2, [f1_4[i] for i in order], h, color="#0284c7", label="E4 Proposed Multi-Modal")
    for k, i in enumerate(order):
        sign = "+" if deltas[i] >= 0 else ""
        ax.text(max(f1_4[i], f1_0[i]) + 0.8, k, f"{sign}{deltas[i]:.1f}%", va="center", fontsize=8.5,
                fontweight="bold", color="#15803d" if deltas[i] >= 0 else "#dc2626")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([STROKE_CLASSES[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Holdout Test F1-Score (%)")
    ax.set_title("Per-Class F1-Score Breakdown: Biggest Gains on Confused Deceptive & Directional Strokes")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_f1_improvement.png")
    plt.close(fig)

    # --- Figure 6: Temporal Attention & Modality Gate Interpretability Case Study ---
    y_te = data["y_test"]
    p0 = res_e0["y_pred"]
    p4 = res_e4["y_pred"]
    # Pick 1 Push breakthrough, 1 Cross-Court Net breakthrough, and 1 E4 misclassification
    c1 = next((i for i in range(len(y_te)) if y_te[i] == 4 and p0[i] == 3 and p4[i] == 4), 0)
    c2 = next((i for i in range(len(y_te)) if y_te[i] == 1 and p0[i] == 7 and p4[i] == 1), 1)
    c3 = next((i for i in range(len(y_te)) if p4[i] != y_te[i]), 2)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=220)
    frames = np.arange(TARGET_LEN)
    for ax, idx, tag in [
        (axes[0], c1, "Success (Fixed E0 Push→Lob)"),
        (axes[1], c2, "Success (Fixed E0 Cross→Net)"),
        (axes[2], c3, "Error Analysis Case"),
    ]:
        attn = e4_attn[idx]
        gates = e4_gates[idx]  # (3, 30)
        ax.fill_between(frames, 0, attn / attn.max(), color="#bae6fd", alpha=0.6, label="Temporal Attn (norm)")
        ax.plot(frames, gates[0], color="#2563eb", lw=1.8, label="Pose Gate")
        ax.plot(frames, gates[1], color="#16a34a", lw=1.8, label="Court Gate")
        ax.plot(frames, gates[2], color="#ea580c", lw=2.0, label="Shuttle Gate")
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Frame (t = 0..29)")
        ax.set_title(f"{tag}\nTrue: {STROKE_CLASSES[y_te[idx]]} | E0: {STROKE_CLASSES[p0[idx]]} | E4: {STROKE_CLASSES[p4[idx]]}", fontsize=9)
        if idx == c1:
            ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("Gate Activation / Normalized Attention")
    fig.suptitle("Explainability: Learned Temporal Attention Focuses on Racket Impact & Modality Gates Balance Streams", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "temporal_attention_case_study.png")
    plt.close(fig)

    # --- Figure 7: E5 Bad-Lighting & Slow-FPS End-to-End Robustness Curve ---
    scenarios = list(e5_results.keys())
    sc_labels = [e5_results[k]["label"] for k in scenarios]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=220)
    xs = np.arange(len(scenarios))
    for metric_key, ax, ylabel in [("acc", ax1, "Test Accuracy (%)"), ("macro_f1", ax2, "Test Macro-F1 (%)")]:
        ax.axhline(res_e0["test_accuracy" if metric_key == "acc" else "test_macro_f1"] * 100,
                   color="#64748b", ls="--", lw=1.6, label="E0 Baseline (Skeleton Only)")
        ax.plot(xs, [e5_results[k]["E2_raw"][metric_key] * 100 for k in scenarios],
                "o-", color="#dc2626", lw=2.0, label="E2 Raw Shuttle (Unrecovered)")
        ax.plot(xs, [e5_results[k]["E3_linear"][metric_key] * 100 for k in scenarios],
                "s-", color="#f59e0b", lw=2.0, label="E3 Linear Interp + Multi-Modal")
        ax.plot(xs, [e5_results[k]["E4_proposed"][metric_key] * 100 for k in scenarios],
                "^-", color="#0284c7", lw=2.6, label="E4 Stage A Recovery + Gated Fusion")
        ax.set_xticks(xs)
        ax.set_xticklabels(sc_labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle("E5 Robustness Stress Test: Stroke Recognition Under Simulated Bad-Lighting Blackouts & Slow FPS", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_degradation_robustness.png")
    plt.close(fig)

    print(f"Generated all 7 figures in {FIG_DIR}/")


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data, stats = load_multimodal_cache(ROOT)
    rec_cache = dict(np.load(CACHE_DIR / "recovered_shuttle.npz", allow_pickle=False))

    j_te = data["joints_test"]
    j_te_norm = normalize_joints(j_te, stats)
    p_te = rec_cache["pos_filled_test"]
    pv_te = data["pos_vis_test"]
    s_te_raw = data["shuttle_test"]
    sv_te = data["shuttle_vis_test"]
    s_te_lin = rec_cache["shuttle_linear_test"]
    s_te_rec = rec_cache["shuttle_recovered_test"]
    y_te = data["y_test"]

    j_mean, j_std = stats["joints_mean"], stats["joints_std"]

    # Load all saved models strictly on CPU for fair comparison
    m_e0 = Badminton1DCNN(in_channels=68, num_classes=len(STROKE_CLASSES), dropout=0.3)
    m_e0.load_state_dict(torch.load(CKPT_DIR / "baseline_1dcnn.pt", map_location="cpu", weights_only=True))
    m_e0.eval()

    m_e1 = SkeletonUpgradedNet(num_classes=len(STROKE_CLASSES))
    m_e1.load_state_dict(torch.load(CKPT_DIR / "best_E1_skeleton.pt", map_location="cpu", weights_only=True))
    m_e1.eval()

    m_e2 = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
    m_e2.load_state_dict(torch.load(CKPT_DIR / "best_E2_raw_shuttle.pt", map_location="cpu", weights_only=True))
    m_e2.eval()

    m_e3 = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
    m_e3.load_state_dict(torch.load(CKPT_DIR / "best_E3_linear_shuttle.pt", map_location="cpu", weights_only=True))
    m_e3.eval()

    m_e4 = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
    m_e4.load_state_dict(torch.load(CKPT_DIR / "best_multimodal.pt", map_location="cpu", weights_only=True))
    m_e4.eval()

    inpainter = PoseGuidedShuttleInpainter()
    inpainter.load_state_dict(torch.load(CKPT_DIR / "shuttle_inpainter.pt", map_location="cpu", weights_only=True))
    inpainter.eval()

    # Build features for E1–E4
    pose_te, court_te, shut_raw_te = build_multimodal_features_np(
        j_te, p_te, pv_te, s_te_raw, sv_te, j_mean, j_std, raw_zero_mode=True
    )
    _, _, shut_lin_te = build_multimodal_features_np(
        j_te, p_te, pv_te, s_te_lin, sv_te, j_mean, j_std, raw_zero_mode=False
    )
    _, _, shut_rec_te = build_multimodal_features_np(
        j_te, p_te, pv_te, s_te_rec, sv_te, j_mean, j_std, raw_zero_mode=False
    )

    # Evaluate E0–E4 once on holdout test split
    res_e0 = eval_predictions(y_te, predict_batched_single(m_e0, j_te_norm))
    res_e1 = eval_predictions(y_te, predict_batched_single(m_e1, pose_te))
    res_e2 = eval_predictions(y_te, predict_batched_mm(m_e2, pose_te, court_te, shut_raw_te)[0])
    res_e3 = eval_predictions(y_te, predict_batched_mm(m_e3, pose_te, court_te, shut_lin_te)[0])
    e4_logits, e4_attn, e4_gates = predict_batched_mm(m_e4, pose_te, court_te, shut_rec_te, return_extras=True)
    res_e4 = eval_predictions(y_te, e4_logits)

    # Uniform CPU latency benchmarks (single sample)
    lat_e0 = measure_latency_ms(lambda: m_e0(torch.from_numpy(j_te_norm[:1])))
    lat_e1 = measure_latency_ms(lambda: m_e1(torch.from_numpy(pose_te[:1])))
    lat_e4 = measure_latency_ms(lambda: m_e4(torch.from_numpy(pose_te[:1]), torch.from_numpy(court_te[:1]), torch.from_numpy(shut_rec_te[:1])))
    pose_ctx_te = build_pose_context_tensor_np(j_te_norm, p_te, pv_te)
    sf1, pf1 = build_shuttle_inpainter_tensor_np(s_te_raw[:1], sv_te[:1].astype(np.float32))
    lat_stage_a = measure_latency_ms(lambda: inpainter(torch.from_numpy(sf1), torch.from_numpy(pf1), torch.from_numpy(pose_ctx_te[:1])))

    print("\n=== LOCKED FINAL HOLDOUT TEST RESULTS (5 Unseen Matches, n = 3,337) ===")
    print(f"{'Exp':<4} | {'Model':<44} | {'TestAcc':>8} | {'MacroF1':>8} | {'W-F1':>8} | {'CE Loss':>7} | {'Params':>9} | {'CPU ms':>7}")
    print("-" * 112)
    rows = [
        ("E0", "Badminton1DCNN (Coursework Baseline)", res_e0, count_params_base(m_e0), lat_e0),
        ("E1", "SkeletonUpgradedNet (SE-ResTCN + Focal)", res_e1, count_parameters(m_e1), lat_e1),
        ("E2", "MultiModalNet (Raw Noisy Shuttle)", res_e2, count_parameters(m_e2), lat_e4),
        ("E3", "MultiModalNet (Linear-Interp Shuttle)", res_e3, count_parameters(m_e3), lat_e4),
        ("E4", "MultiModalNet (Stage A Recovered Shuttle)", res_e4, count_parameters(m_e4), round(lat_e4 + lat_stage_a, 4)),
    ]
    for eid, nm, r, npa, lms in rows:
        print(
            f"{eid:<4} | {nm:<44} | {r['test_accuracy']*100:7.2f}% | {r['test_macro_f1']*100:7.2f}% | "
            f"{r['test_weighted_f1']*100:7.2f}% | {r['test_loss']:7.4f} | {npa:9,d} | {lms:7.3f}"
        )

    # E5: End-to-End Degradation Robustness Stress Test
    print("\n=== E5 END-TO-END ROBUSTNESS UNDER BAD LIGHTING & SLOW FPS (n = 3,337) ===")
    e5_scenarios = [
        ("clean_natural", "Natural\nTest Set", None),
        ("blackout_30", "30% Bad-Light\nBlackout", ("blackout", 0.30, False)),
        ("blackout_50", "50% Bad-Light\nBlackout", ("blackout", 0.50, False)),
        ("blackout_70", "70% Bad-Light\nBlackout", ("blackout", 0.70, False)),
        ("slow_10fps", "Slow Video\n(10 FPS)", ("slow10", 0.0, False)),
        ("blackout50_jitter", "50% Blackout\n+ Jitter", ("blackout", 0.50, True)),
    ]
    e5_results: Dict[str, Dict] = {}
    for idx_s, (key, label, spec) in enumerate(e5_scenarios):
        rng_e5 = np.random.default_rng(7000 + idx_s)
        if spec is None:
            s_deg, v_sim = s_te_raw, sv_te.astype(np.float32)
            preserve_obs = True
        elif spec[0] == "blackout":
            s_deg, v_sim = make_custom_blackout(s_te_raw, sv_te, frac=spec[1], rng=rng_e5, add_jitter=spec[2])
            preserve_obs = not spec[2]
        else:
            s_deg, v_sim = simulate_degradation_batch(s_te_raw, sv_te, mode="slow_fps_10fps", rng=rng_e5)
            preserve_obs = True

        # E2 uses raw degraded shuttle directly
        _, _, sx_e2 = build_multimodal_features_np(j_te, p_te, pv_te, s_deg, v_sim, j_mean, j_std, raw_zero_mode=True)
        lg_e2 = predict_batched_mm(m_e2, pose_te, court_te, sx_e2)[0]
        r2 = eval_predictions(y_te, lg_e2)

        # E3 uses linear interpolation
        s_lin_d = classical_interpolate_batch(s_deg, v_sim, method="linear")
        _, _, sx_e3 = build_multimodal_features_np(j_te, p_te, pv_te, s_lin_d, v_sim, j_mean, j_std, raw_zero_mode=False)
        lg_e3 = predict_batched_mm(m_e3, pose_te, court_te, sx_e3)[0]
        r3 = eval_predictions(y_te, lg_e3)

        # E4 runs Stage A PoseGuidedShuttleInpainter FIRST, then Stage B MultiModalBadmintonNet
        s_rec_d = run_inpainter_cpu(inpainter, s_deg, v_sim, pose_ctx_te, preserve_observed=preserve_obs)
        _, _, sx_e4 = build_multimodal_features_np(j_te, p_te, pv_te, s_rec_d, v_sim, j_mean, j_std, raw_zero_mode=False)
        lg_e4 = predict_batched_mm(m_e4, pose_te, court_te, sx_e4)[0]
        r4 = eval_predictions(y_te, lg_e4)

        e5_results[key] = {
            "label": label,
            "E2_raw": {"acc": r2["test_accuracy"], "macro_f1": r2["test_macro_f1"]},
            "E3_linear": {"acc": r3["test_accuracy"], "macro_f1": r3["test_macro_f1"]},
            "E4_proposed": {"acc": r4["test_accuracy"], "macro_f1": r4["test_macro_f1"]},
        }
        print(
            f"  {key:<18} | E2 Raw: {r2['test_accuracy']*100:5.2f}% ({r2['test_macro_f1']*100:5.2f}% F1) | "
            f"E3 Lin: {r3['test_accuracy']*100:5.2f}% ({r3['test_macro_f1']*100:5.2f}% F1) | "
            f"E4 Ours: {r4['test_accuracy']*100:5.2f}% ({r4['test_macro_f1']*100:5.2f}% F1)"
        )

    # Save full evaluation artifact JSON
    def strip_arrays(d: Dict) -> Dict:
        return {k: v for k, v in d.items() if k not in ("y_pred", "probs")}

    final_payload = {
        "n_test_clips": int(len(y_te)),
        "test_matches": sorted(set(int(m) for m in data["match_id_test"])),
        "cpu_latency_ms": {
            "E0_baseline": lat_e0,
            "E1_skeleton": lat_e1,
            "StageA_inpainter": lat_stage_a,
            "StageB_multimodal": lat_e4,
            "EndToEnd_StageA_plus_StageB": round(lat_stage_a + lat_e4, 4),
        },
        "model_sizes_mb": {
            "E0_baseline": round((CKPT_DIR / "baseline_1dcnn.pt").stat().st_size / (1024 * 1024), 3),
            "StageA_inpainter": round((CKPT_DIR / "shuttle_inpainter.pt").stat().st_size / (1024 * 1024), 3),
            "E4_multimodal": round((CKPT_DIR / "best_multimodal.pt").stat().st_size / (1024 * 1024), 3),
        },
        "experiments": {
            "E0": strip_arrays(res_e0),
            "E1": strip_arrays(res_e1),
            "E2": strip_arrays(res_e2),
            "E3": strip_arrays(res_e3),
            "E4": strip_arrays(res_e4),
        },
        "e5_robustness": e5_results,
    }
    with open(RES_DIR / "final_holdout_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    # Export curated unseen test clips for zero-retraining CPU inference & GUI demo
    export_bundled_samples(data, res_e0, res_e4)

    # Generate all 7 report figures
    stage_a_json = json.loads((RES_DIR / "stage_a_trajectory_metrics.json").read_text(encoding="utf-8"))
    generate_figures(
        data=data,
        stats=stats,
        rec_cache=rec_cache,
        inpainter=inpainter,
        res_e0=res_e0,
        res_e4=res_e4,
        e4_attn=e4_attn,
        e4_gates=e4_gates,
        stage_a_json=stage_a_json,
        e5_results=e5_results,
    )
    print(f"\n[Evaluation Complete] Saved results/final_holdout_metrics.json, sample_inputs/, and 7 figures.")


if __name__ == "__main__":
    main()
