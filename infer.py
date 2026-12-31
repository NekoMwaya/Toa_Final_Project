"""
ERA 222 Deep Learning Final Project — Zero-Retraining CPU Inference CLI

Demonstrates the complete end-to-end saved-model CPU inference workflow without retraining:
  1. Loads saved checkpoints (`checkpoints/shuttle_inpainter.pt`, `checkpoints/best_multimodal.pt`,
     `checkpoints/baseline_1dcnn.pt`, `checkpoints/norm_stats.npz`) strictly on CPU.
  2. Loads a documented unseen test clip from `sample_inputs/*.npz` (or any custom raw triplet).
  3. Optionally injects simulated bad-lighting blackout bursts, slow FPS (15/10 FPS), or jitter.
  4. Runs Stage A (`PoseGuidedShuttleInpainter`) -> Stage B (`MultiModalBadmintonNet`) + E0 Baseline.
  5. Prints trajectory recovery RMSE vs. Linear interpolation, predictions, top-3 probabilities,
     learned modality gate weights, and exact CPU inference latency (ms), and saves a visual plot.

Usage:
    py infer.py
    py infer.py --sample sample_inputs/01_push_baseline_fail_ours_pass.npz --blackout-frames 12 --slow-fps 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baseline_model import Badminton1DCNN
from src.data_pipeline import STROKE_CLASSES, TARGET_LEN, normalize_joints
from src.multimodal_model import (
    DebiasedMultiModalNet,
    MultiModalBadmintonNet,
    build_debiased_features_np,
    build_multimodal_features_np,
)
from src.sequence_models import CrossModalBiLSTMTransformer, MultiModalBiLSTM
from src.shuttle_inpainter import (
    PoseGuidedShuttleInpainter,
    build_pose_context_tensor_np,
    build_shuttle_inpainter_tensor_np,
    classical_interpolate_batch,
    compute_trajectory_metrics,
    fill_pos_batch_np,
)


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
SAMPLE_DIR = ROOT / "sample_inputs"

COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class CPUInferencePipeline:
    """Self-contained zero-retraining CPU inference wrapper shared by `infer.py` and `demo_app.py`."""

    def __init__(self, root_dir: Path = ROOT) -> None:
        self.root = root_dir
        ckpt_dir = root_dir / "checkpoints"
        stats = dict(np.load(ckpt_dir / "norm_stats.npz", allow_pickle=False))
        self.stats = stats

        self.baseline = Badminton1DCNN(in_channels=68, num_classes=len(STROKE_CLASSES), dropout=0.3)
        self.baseline.load_state_dict(torch.load(ckpt_dir / "baseline_1dcnn.pt", map_location="cpu", weights_only=True))
        self.baseline.eval()

        self.inpainter = PoseGuidedShuttleInpainter()
        self.inpainter.load_state_dict(torch.load(ckpt_dir / "shuttle_inpainter.pt", map_location="cpu", weights_only=True))
        self.inpainter.eval()

        self.multimodal = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
        self.multimodal.load_state_dict(torch.load(ckpt_dir / "best_multimodal.pt", map_location="cpu", weights_only=True))
        self.multimodal.eval()

        # All Stage B paradigms (E4 Selected Final Model, E6 Debiased, E7 BiLSTM, E8 BiLSTM-Transformer)
        self.models: Dict[str, torch.nn.Module] = {"E4": self.multimodal}
        self.model_labels: Dict[str, str] = {"E4": "E4 SE-ResTCN (Selected)"}
        self.e6_logit_bias: np.ndarray | None = None

        e6_path = ckpt_dir / "best_E6_debiased.pt"
        if e6_path.exists():
            m6 = DebiasedMultiModalNet(num_classes=len(STROKE_CLASSES))
            m6.load_state_dict(torch.load(e6_path, map_location="cpu", weights_only=True))
            m6.eval()
            self.models["E6"] = m6
            self.model_labels["E6"] = "E6 Debiased TCN"
            bias_path = ckpt_dir / "e6_debias_params.npz"
            if bias_path.exists():
                self.e6_logit_bias = np.load(bias_path, allow_pickle=False)["logit_bias"].astype(np.float32)

        e7_path = ckpt_dir / "best_E7_bilstm.pt"
        if e7_path.exists():
            m7 = MultiModalBiLSTM(num_classes=len(STROKE_CLASSES))
            m7.load_state_dict(torch.load(e7_path, map_location="cpu", weights_only=True))
            m7.eval()
            self.models["E7"] = m7
            self.model_labels["E7"] = "E7 BiLSTM"

        e8_path = ckpt_dir / "best_E8_transformer.pt"
        if e8_path.exists():
            m8 = CrossModalBiLSTMTransformer(num_classes=len(STROKE_CLASSES))
            m8.load_state_dict(torch.load(e8_path, map_location="cpu", weights_only=True))
            m8.eval()
            self.models["E8"] = m8
            self.model_labels["E8"] = "E8 BiLSTM-Transformer"

    def available_models(self) -> list[str]:
        return [k for k in ("E4", "E6", "E7", "E8") if k in self.models]

    @staticmethod
    def apply_user_degradation(
        shuttle_gt: np.ndarray,
        vis_gt: np.ndarray,
        blackout_frames: int = 0,
        slow_fps: int = 30,
        jitter_std: float = 0.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Degrade a single `(30, 2)` trajectory with blackout burst, slow FPS, and/or Gaussian jitter."""
        rng = np.random.default_rng(seed)
        s_deg = shuttle_gt.astype(np.float32).copy()
        v_sim = (vis_gt > 0.5).astype(np.float32).copy()

        # Slow FPS temporal subsampling
        if slow_fps <= 10:
            keep = np.zeros(TARGET_LEN, dtype=np.float32)
            keep[::3] = 1.0
            v_sim *= keep
        elif slow_fps <= 15:
            keep = np.zeros(TARGET_LEN, dtype=np.float32)
            keep[::2] = 1.0
            v_sim *= keep

        # Contiguous bad-lighting blackout burst centered around impact frame 15
        if blackout_frames > 0:
            blen = min(TARGET_LEN, int(blackout_frames))
            start = max(0, min(TARGET_LEN - blen, 15 - blen // 2))
            v_sim[start : start + blen] = 0.0

        # Detector noise
        if jitter_std > 0.0:
            obs = v_sim > 0.5
            s_deg[obs] = np.clip(s_deg[obs] + rng.normal(0.0, jitter_std, size=(int(obs.sum()), 2)).astype(np.float32), 0.0, 1.0)

        s_deg[v_sim < 0.5] = 0.0
        return s_deg, v_sim

    def run(
        self,
        joints: np.ndarray,
        pos: np.ndarray,
        pos_vis: np.ndarray,
        shuttle_gt: np.ndarray,
        vis_gt: np.ndarray,
        blackout_frames: int = 0,
        slow_fps: int = 30,
        jitter_std: float = 0.0,
        seed: int = 42,
        model_key: str = "E4",
    ) -> Dict:
        """Run full Stage A recovery + Stage B classifier (E4/E7/E8) + E0 baseline comparison strictly on CPU."""
        if model_key == "auto":
            model_key = self.available_models()[0]
        if model_key not in self.models:
            model_key = "E4"
        active_model = self.models[model_key]
        active_label = self.model_labels[model_key]

        s_deg, v_sim = self.apply_user_degradation(
            shuttle_gt, vis_gt, blackout_frames=blackout_frames, slow_fps=slow_fps, jitter_std=jitter_std, seed=seed
        )

        # Preprocessing
        j_norm = normalize_joints(joints[None], self.stats)  # (1, 68, 30)
        p_fill = fill_pos_batch_np(pos[None], pos_vis[None])  # (1, 30, 2, 2)
        pose_ctx = build_pose_context_tensor_np(j_norm, p_fill, pos_vis[None])  # (1, 142, 30)
        sf_np, pf_np = build_shuttle_inpainter_tensor_np(s_deg[None], v_sim[None])
        s_linear = classical_interpolate_batch(s_deg[None], v_sim[None], method="linear")[0]

        with torch.no_grad():
            # E0 Baseline inference
            t0 = time.perf_counter()
            e0_logits = self.baseline(torch.from_numpy(j_norm))
            e0_ms = (time.perf_counter() - t0) * 1000.0
            e0_probs = torch.softmax(e0_logits, dim=-1).numpy()[0]

            # Stage A: Pose-Guided Trajectory Recovery
            t1 = time.perf_counter()
            s_rec_raw = self.inpainter(
                torch.from_numpy(sf_np),
                torch.from_numpy(pf_np),
                torch.from_numpy(pose_ctx),
            ).numpy()[0]
            stage_a_ms = (time.perf_counter() - t1) * 1000.0

            s_rec = s_rec_raw.copy()
            if jitter_std == 0.0:
                obs = v_sim > 0.5
                s_rec[obs] = s_deg[obs]

            # Stage B: Multi-Modal Classification (E4 Selected / E6 Debiased / E7 BiLSTM / E8 BiLSTM-Transformer)
            if model_key in ("E6", "E7", "E8"):
                px, cx, sx = build_debiased_features_np(
                    joints[None], p_fill, pos_vis[None], s_rec[None], v_sim[None],
                    self.stats["joints_mean"], self.stats["joints_std"], raw_zero_mode=False,
                )
            else:
                px, cx, sx = build_multimodal_features_np(
                    joints[None], p_fill, pos_vis[None], s_rec[None], v_sim[None],
                    self.stats["joints_mean"], self.stats["joints_std"], raw_zero_mode=False,
                )
            t2 = time.perf_counter()
            e4_logits, extras = active_model(
                torch.from_numpy(px), torch.from_numpy(cx), torch.from_numpy(sx), return_extras=True
            )
            if model_key == "E6" and self.e6_logit_bias is not None:
                e4_logits = e4_logits + torch.from_numpy(self.e6_logit_bias)[None, :]
            stage_b_ms = (time.perf_counter() - t2) * 1000.0
            e4_probs = torch.softmax(e4_logits, dim=-1).numpy()[0]

        lin_metrics = compute_trajectory_metrics(s_linear[None], shuttle_gt[None], vis_gt[None].astype(np.float32), v_sim[None])
        rec_metrics = compute_trajectory_metrics(s_rec[None], shuttle_gt[None], vis_gt[None].astype(np.float32), v_sim[None])

        # Compute recovered shuttle kinematic speed (720p px / frame) for visualization
        vel = np.zeros_like(s_rec)
        vel[1:] = s_rec[1:] - s_rec[:-1]
        vel[0] = vel[1]
        shuttle_speed_px = np.sqrt((vel[:, 0] * 1280.0) ** 2 + (vel[:, 1] * 720.0) ** 2).astype(np.float32)

        return {
            "model_key": model_key,
            "model_label": active_label,
            "shuttle_gt": shuttle_gt,
            "vis_gt": vis_gt,
            "shuttle_deg": s_deg,
            "vis_sim": v_sim,
            "shuttle_linear": s_linear,
            "shuttle_recovered": s_rec,
            "shuttle_speed_px": shuttle_speed_px,
            "pos_filled": p_fill[0],
            "linear_metrics": lin_metrics,
            "recovered_metrics": rec_metrics,
            "e0_probs": e0_probs,
            "e0_pred_id": int(e0_probs.argmax()),
            "e0_pred_name": STROKE_CLASSES[int(e0_probs.argmax())],
            "e4_probs": e4_probs,
            "e4_pred_id": int(e4_probs.argmax()),
            "e4_pred_name": STROKE_CLASSES[int(e4_probs.argmax())],
            "temporal_attn": extras["temporal_attn"].numpy()[0],
            "modality_gates": extras["modality_gates"].numpy()[0],  # (3, 30)
            "self_attn": extras["self_attn"].numpy()[0] if ("self_attn" in extras and extras["self_attn"] is not None) else None,
            "latency_ms": {
                "baseline_e0": round(e0_ms, 3),
                "stage_a_recovery": round(stage_a_ms, 3),
                "stage_b_classifier": round(stage_b_ms, 3),
                "total_proposed": round(stage_a_ms + stage_b_ms, 3),
            },
        }

    def run_all_models(
        self,
        joints: np.ndarray,
        pos: np.ndarray,
        pos_vis: np.ndarray,
        shuttle_gt: np.ndarray,
        vis_gt: np.ndarray,
        blackout_frames: int = 0,
        slow_fps: int = 30,
        jitter_std: float = 0.0,
        seed: int = 42,
    ) -> Dict[str, Dict]:
        """Run Stage A once and evaluate E0 + all available Stage B paradigms (E4/E6/E7/E8) on CPU."""
        out: Dict[str, Dict] = {}
        for mkey in self.available_models():
            out[mkey] = self.run(
                joints=joints,
                pos=pos,
                pos_vis=pos_vis,
                shuttle_gt=shuttle_gt,
                vis_gt=vis_gt,
                blackout_frames=blackout_frames,
                slow_fps=slow_fps,
                jitter_std=jitter_std,
                seed=seed,
                model_key=mkey,
            )
        return out


def save_inference_figure(res: Dict, joints: np.ndarray, true_label: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=200)

    # Panel 1: 2D Court Trajectory Recovery
    ax = axes[0]
    pts = joints[:, 15].reshape(2, 17, 2)
    for p, col in enumerate(["#2563eb", "#ea580c"]):
        anc = res["pos_filled"][15, p]
        xy = pts[p] * 0.22 + anc[None, :]
        for a, b in COCO_EDGES:
            ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=col, lw=1.2, alpha=0.55)
    gt = res["shuttle_gt"]
    gt_v = res["vis_gt"] > 0.5
    obs = res["vis_sim"] > 0.5
    ax.plot(gt[gt_v, 0], gt[gt_v, 1], "--", color="#16a34a", lw=2.0, label="Ground Truth")
    ax.plot(res["shuttle_linear"][:, 0], res["shuttle_linear"][:, 1], ":", color="#64748b", lw=1.8, label="Linear Interp")
    ax.plot(res["shuttle_recovered"][:, 0], res["shuttle_recovered"][:, 1], "-", color="#0284c7", lw=2.6, label="Pose-Guided Recovery")
    ax.scatter(res["shuttle_deg"][obs, 0], res["shuttle_deg"][obs, 1], c="#dc2626", s=22, zorder=5, label="Observed Pts")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.95, 0.05)
    ax.set_title(f"Stage A Trajectory Recovery\nLinear: {res['linear_metrics']['mean_pixel_err_720p']:.1f}px → Ours: {res['recovered_metrics']['mean_pixel_err_720p']:.1f}px")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel 2: Baseline E0 vs Proposed E4 Probabilities
    ax = axes[1]
    top_ids = np.argsort(res["e4_probs"] + res["e0_probs"])[::-1][:5]
    y = np.arange(len(top_ids))
    ax.barh(y + 0.18, res["e0_probs"][top_ids] * 100, 0.34, color="#94a3b8", label=f"E0: {res['e0_pred_name']}")
    ax.barh(y - 0.18, res["e4_probs"][top_ids] * 100, 0.34, color="#0284c7", label=f"{res['model_key']}: {res['e4_pred_name']}")
    ax.set_yticks(y)
    ax.set_yticklabels([STROKE_CLASSES[i] for i in top_ids], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_title(f"Stage B Stroke Prediction (True: {true_label})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Temporal Attention & Modality Gates
    ax = axes[2]
    fr = np.arange(TARGET_LEN)
    attn = res["temporal_attn"]
    gates = res["modality_gates"]
    ax.fill_between(fr, 0, attn / max(attn.max(), 1e-6), color="#bae6fd", alpha=0.6, label="Temporal Attn")
    ax.plot(fr, gates[0], color="#2563eb", lw=1.8, label="Pose Gate")
    ax.plot(fr, gates[1], color="#16a34a", lw=1.8, label="Court Gate")
    ax.plot(fr, gates[2], color="#ea580c", lw=2.0, label="Shuttle Gate")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Frame (0..29)")
    ax.set_title(f"Explainability | CPU Total: {res['latency_ms']['total_proposed']:.2f} ms")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-retraining CPU inference demo.")
    parser.add_argument("--sample", type=Path, default=None, help="Path to sample .npz clip (default: first sample in sample_inputs/)")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "E4", "E6", "E7", "E8"], help="Stage B model paradigm (default: auto -> E4 SE-ResTCN Selected)")
    parser.add_argument("--all-models", action="store_true", help="Print side-by-side CPU verdict table across E0 + E4/E6/E7/E8")
    parser.add_argument("--blackout-frames", type=int, default=12, help="Simulated bad-lighting blackout burst frames (0..24)")
    parser.add_argument("--slow-fps", type=int, default=15, choices=[10, 15, 30], help="Simulated capture FPS (30, 15, or 10)")
    parser.add_argument("--jitter", type=float, default=0.0, help="Gaussian detector jitter std (e.g. 0.015)")
    parser.add_argument("--save-fig", type=Path, default=ROOT / "results" / "infer_preview.png")
    args = parser.parse_args()

    if args.sample is None:
        samples = sorted(SAMPLE_DIR.glob("*.npz"))
        assert samples, f"No sample clips found in {SAMPLE_DIR}."
        sample_path = samples[0]
    else:
        sample_path = args.sample

    clip = np.load(sample_path, allow_pickle=False)
    true_label = STROKE_CLASSES[int(clip["label"])]

    pipe = CPUInferencePipeline(ROOT)
    res = pipe.run(
        joints=clip["joints"],
        pos=clip["pos"],
        pos_vis=clip["pos_vis"],
        shuttle_gt=clip["shuttle"],
        vis_gt=clip["shuttle_vis"],
        blackout_frames=args.blackout_frames,
        slow_fps=args.slow_fps,
        jitter_std=args.jitter,
        model_key=args.model,
    )

    print("=== Zero-Retraining CPU Inference Pipeline ===")
    print(f"Selected Model    : {res['model_label']} (available: {pipe.available_models()})")
    print(f"Sample Clip       : {sample_path.name} ({clip['clip_name']}, Match {int(clip['match_id'])})")
    print(f"Ground-Truth Class: {true_label}")
    print(f"Simulated Input   : blackout={args.blackout_frames} frames | FPS={args.slow_fps} | jitter={args.jitter}")
    print(f"Observed Frames   : {int(res['vis_sim'].sum())}/{TARGET_LEN} remaining")
    print(f"\n[Stage A — Pose-Guided Shuttle Trajectory Recovery]")
    print(f"  Linear Interp   : RMSE={res['linear_metrics']['masked_rmse']:.5f} ({res['linear_metrics']['mean_pixel_err_720p']:.2f} px @ 720p)")
    print(f"  Pose-Guided TCN : RMSE={res['recovered_metrics']['masked_rmse']:.5f} ({res['recovered_metrics']['mean_pixel_err_720p']:.2f} px @ 720p)")
    print(f"\n[Stage B — Stroke Classification Comparison]")
    print(f"  E0 Baseline     : {res['e0_pred_name']:<17} ({res['e0_probs'][res['e0_pred_id']]*100:.1f}%)")
    print(f"  {res['model_label']:<23} : {res['e4_pred_name']:<17} ({res['e4_probs'][res['e4_pred_id']]*100:.1f}%)")
    g_mean = res["modality_gates"].mean(axis=1)
    print(f"  Mean Gate Weights -> Pose: {g_mean[0]:.2f} | Court: {g_mean[1]:.2f} | Shuttle: {g_mean[2]:.2f}")
    print(f"\n[CPU Inference Latency]")
    print(f"  Stage A Recovery: {res['latency_ms']['stage_a_recovery']:.3f} ms | Stage B Classifier: {res['latency_ms']['stage_b_classifier']:.3f} ms | Total: {res['latency_ms']['total_proposed']:.3f} ms")

    if args.all_models:
        all_res = pipe.run_all_models(
            joints=clip["joints"],
            pos=clip["pos"],
            pos_vis=clip["pos_vis"],
            shuttle_gt=clip["shuttle"],
            vis_gt=clip["shuttle_vis"],
            blackout_frames=args.blackout_frames,
            slow_fps=args.slow_fps,
            jitter_std=args.jitter,
        )
        print("\n[All-5 Paradigm Live CPU Arena]")
        print(f"  {'Model':<26} | {'Prediction':<17} | {'Conf':>6} | {'Match':>5} | {'CPU(ms)':>8}")
        print("  " + "-" * 74)
        e0_ok = "PASS" if res["e0_pred_name"] == true_label else "FAIL"
        print(f"  {'E0 1D-CNN (Baseline)':<26} | {res['e0_pred_name']:<17} | {res['e0_probs'][res['e0_pred_id']]*100:>5.1f}% | {e0_ok:>5} | {res['latency_ms']['baseline_e0']:>8.2f}")
        for mk, r in all_res.items():
            ok = "PASS" if r["e4_pred_name"] == true_label else "FAIL"
            print(f"  {r['model_label']:<26} | {r['e4_pred_name']:<17} | {r['e4_probs'][r['e4_pred_id']]*100:>5.1f}% | {ok:>5} | {r['latency_ms']['total_proposed']:>8.2f}")

    save_inference_figure(res, clip["joints"], true_label, args.save_fig)
    print(f"\nSaved visual output to: {args.save_fig}")


if __name__ == "__main__":
    main()
