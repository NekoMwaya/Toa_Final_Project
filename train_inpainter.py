"""
ERA 222 Deep Learning Final Project — Stage A Training, Stress-Test Benchmark & Shuttle Recovery

1. Trains two Stage A models on the training split ONLY (using all observed shuttle frames via
   self-supervised bad-lighting/slow-FPS/jitter masking, selecting checkpoints strictly on `val`):
     - `ShuttleOnlyInpainter`       (ablation: trajectory only, no pose/court context)
     - `PoseGuidedShuttleInpainter` (proposed: pose + court conditioned Bidirectional Dilated TCN)
2. Benchmarks all 5 methods (Nearest, Linear, Cubic Spline, Shuttle-Only TCN, Pose-Guided TCN)
   on the 2,038 100%-clean unseen test clips across 4 deterministic degradation regimes:
     - mild_blackout (4-8 frame burst)
     - severe_bad_lighting (12-16 frame impact-centered burst)
     - slow_fps_10fps (30 -> 10 FPS 3x temporal super-resolution)
     - bad_lighting_plus_jitter (10-14 frame burst + Gaussian noise + 5% outlier spikes)
3. Runs the frozen `PoseGuidedShuttleInpainter` clip-by-clip (zero cross-clip leakage) to
   recover missing `(0, 0)` shuttle frames across `train`, `val`, and `test`, caching
   `data_cache/recovered_shuttle.npz` for Stage B multi-modal classification.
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

from src.data_pipeline import TARGET_LEN, load_multimodal_cache, normalize_joints
from src.shuttle_inpainter import (
    PoseGuidedShuttleInpainter,
    ShuttleOnlyInpainter,
    TrajectoryRecoveryLoss,
    build_pose_context_tensor_np,
    build_shuttle_inpainter_tensor_np,
    classical_interpolate_batch,
    compute_trajectory_metrics,
    count_parameters,
    fill_pos_batch_np,
    simulate_degradation_batch,
)


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"


def benchmark_inpainter_cpu_latency(model: nn.Module, use_pose: bool) -> float:
    model.eval()
    sf = torch.randn(1, 8, TARGET_LEN)
    pf = torch.rand(1, TARGET_LEN, 2)
    pc = torch.randn(1, 142, TARGET_LEN)
    with torch.no_grad():
        for _ in range(20):
            _ = model(sf, pf, pc) if use_pose else model(sf, pf)
        t0 = time.perf_counter()
        n_runs = 200
        for _ in range(n_runs):
            _ = model(sf, pf, pc) if use_pose else model(sf, pf)
        dt = (time.perf_counter() - t0) / n_runs
    return round(dt * 1000.0, 4)


def run_inpainter_inference(
    model: nn.Module,
    shuttle_in: np.ndarray,
    vis_in: np.ndarray,
    pose_ctx: np.ndarray,
    use_pose: bool,
    device: torch.device,
    batch_size: int = 256,
    preserve_observed: bool = False,
) -> np.ndarray:
    """Run Stage A inpainter over a split clip-by-clip (zero cross-clip leakage)."""
    model.eval()
    N = shuttle_in.shape[0]
    preds = np.empty((N, TARGET_LEN, 2), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            sf_np, pf_np = build_shuttle_inpainter_tensor_np(shuttle_in[s:e], vis_in[s:e])
            sf = torch.from_numpy(sf_np).to(device)
            pf = torch.from_numpy(pf_np).to(device)
            if use_pose:
                pc = torch.from_numpy(pose_ctx[s:e]).to(device)
                out = model(sf, pf, pc).cpu().numpy()
            else:
                out = model(sf, pf).cpu().numpy()
            if preserve_observed:
                obs = vis_in[s:e] > 0.5
                out[obs] = shuttle_in[s:e][obs]
            preds[s:e] = out
    return preds


def train_single_inpainter(
    name: str,
    model: nn.Module,
    use_pose: bool,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict:
    torch.manual_seed(seed)
    rng_train = np.random.default_rng(seed)

    # Pre-build deterministic validation benchmark (mixture of severe blackout + 10-FPS + jitter)
    rng_val = np.random.default_rng(2026)
    val_s_gt = val_data["shuttle"]
    val_v_gt = val_data["vis"]
    val_pc = val_data["pose_ctx"]
    val_modes = ["severe_bad_lighting", "slow_fps_10fps", "bad_lighting_plus_jitter"]
    val_sets = []
    for m in val_modes:
        s_deg, v_sim = simulate_degradation_batch(val_s_gt, val_v_gt, mode=m, rng=rng_val)
        sf_np, pf_np = build_shuttle_inpainter_tensor_np(s_deg, v_sim)
        val_sets.append((m, sf_np, pf_np, v_sim))

    criterion = TrajectoryRecoveryLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    # Filter training clips with at least 6 valid shuttle frames for rich supervision
    tr_keep = train_data["vis"].sum(axis=1) >= 6
    tr_s = train_data["shuttle"][tr_keep]
    tr_v = train_data["vis"][tr_keep]
    tr_pc = train_data["pose_ctx"][tr_keep]
    n_tr = len(tr_s)

    best_val_rmse = float("inf")
    best_epoch = -1
    history = {"epoch": [], "train_loss": [], "val_rmse": [], "val_mae": []}
    t_total0 = time.perf_counter()

    print(f"\n=== Training Stage A: {name} (params={count_parameters(model):,}, n_train={n_tr:,}) ===")
    print(f"{'Epoch':>7} | {'TrLoss':>9} | {'ValRMSE':>9} | {'ValMAE':>9} | {'LR':>8} | {'Time':>5}")
    print("-" * 64)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng_train.permutation(n_tr)
        loss_sum = 0.0
        n_seen = 0

        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            gt_b = tr_s[idx]
            gv_b = tr_v[idx].astype(np.float32)

            s_deg, v_sim = simulate_degradation_batch(gt_b, gv_b, mode="random_train", rng=rng_train)
            sf_np, pf_np = build_shuttle_inpainter_tensor_np(s_deg, v_sim)

            sf_t = torch.from_numpy(sf_np).to(device)
            pf_t = torch.from_numpy(pf_np).to(device)
            gt_t = torch.from_numpy(gt_b).to(device)
            gv_t = torch.from_numpy(gv_b).to(device)
            sv_t = torch.from_numpy(v_sim).to(device)

            optimizer.zero_grad()
            if use_pose:
                pc_t = torch.from_numpy(tr_pc[idx]).to(device)
                pred_t = model(sf_t, pf_t, pc_t)
            else:
                pred_t = model(sf_t, pf_t)
            loss = criterion(pred_t, gt_t, gv_t, sv_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = len(idx)
            loss_sum += loss.item() * bs
            n_seen += bs

        scheduler.step()
        tr_loss = loss_sum / n_seen

        # Evaluate across validation stress regimes
        model.eval()
        rmses, maes = [], []
        with torch.no_grad():
            for _, sf_np, pf_np, v_sim in val_sets:
                preds_v = np.empty_like(val_s_gt)
                for s in range(0, len(val_s_gt), 256):
                    e = min(len(val_s_gt), s + 256)
                    sf_t = torch.from_numpy(sf_np[s:e]).to(device)
                    pf_t = torch.from_numpy(pf_np[s:e]).to(device)
                    if use_pose:
                        pc_t = torch.from_numpy(val_pc[s:e]).to(device)
                        preds_v[s:e] = model(sf_t, pf_t, pc_t).cpu().numpy()
                    else:
                        preds_v[s:e] = model(sf_t, pf_t).cpu().numpy()
                m_res = compute_trajectory_metrics(preds_v, val_s_gt, val_v_gt, v_sim)
                rmses.append(m_res["masked_rmse"])
                maes.append(m_res["masked_mae"])

        val_rmse = float(np.mean(rmses))
        val_mae = float(np.mean(maes))
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss, 6))
        history["val_rmse"].append(round(val_rmse, 5))
        history["val_mae"].append(round(val_mae, 5))

        mark = ""
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = "*BEST*"

        print(
            f"{epoch:3d}/{epochs:<3d} | {tr_loss:9.5f} | {val_rmse:9.5f} | "
            f"{val_mae:9.5f} | {lr_now:8.1e} | {dt:4.1f}s {mark}"
        )

    total_time = round(time.perf_counter() - t_total0, 2)
    return {
        "name": name,
        "params": count_parameters(model),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "best_epoch": best_epoch,
        "best_val_rmse": round(best_val_rmse, 5),
        "train_time_sec": total_time,
        "cpu_latency_ms": benchmark_inpainter_cpu_latency(model.to("cpu"), use_pose=use_pose),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage A shuttle inpainters & recover trajectories.")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, stats = load_multimodal_cache(ROOT)

    print("Preparing normalized pose + court context tensors for Stage A...")
    splits_ctx: Dict[str, Dict[str, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        j_norm = normalize_joints(data[f"joints_{split}"], stats)
        p_fill = fill_pos_batch_np(data[f"pos_{split}"], data[f"pos_vis_{split}"])
        p_ctx = build_pose_context_tensor_np(j_norm, p_fill, data[f"pos_vis_{split}"])
        splits_ctx[split] = {
            "shuttle": data[f"shuttle_{split}"],
            "vis": data[f"shuttle_vis_{split}"].astype(np.float32),
            "pose_ctx": p_ctx,
            "pos_filled": p_fill,
        }

    # 1. Train Shuttle-Only Ablation Model
    ckpt_only = CKPT_DIR / "shuttle_inpainter_only.pt"
    m_only = ShuttleOnlyInpainter().to(device)
    info_only = train_single_inpainter(
        name="ShuttleOnlyInpainter (Ablation)",
        model=m_only,
        use_pose=False,
        train_data=splits_ctx["train"],
        val_data=splits_ctx["val"],
        ckpt_path=ckpt_only,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )

    # 2. Train Proposed Pose-Guided Shuttle Inpainter
    ckpt_pose = CKPT_DIR / "shuttle_inpainter.pt"
    m_pose = PoseGuidedShuttleInpainter().to(device)
    info_pose = train_single_inpainter(
        name="PoseGuidedShuttleInpainter (Proposed)",
        model=m_pose,
        use_pose=True,
        train_data=splits_ctx["train"],
        val_data=splits_ctx["val"],
        ckpt_path=ckpt_pose,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )

    # Load best checkpoints for locked Stage A test stress benchmark
    m_only.load_state_dict(torch.load(ckpt_only, map_location=device, weights_only=True))
    m_pose.load_state_dict(torch.load(ckpt_pose, map_location=device, weights_only=True))
    m_only.to(device)
    m_pose.to(device)

    # 3. Deterministic Stress-Test Benchmark on the 2,038 100%-Clean Unseen Test Clips
    test_clean_mask = splits_ctx["test"]["vis"].sum(axis=1) == TARGET_LEN
    s_clean = splits_ctx["test"]["shuttle"][test_clean_mask]
    v_clean = splits_ctx["test"]["vis"][test_clean_mask]
    pc_clean = splits_ctx["test"]["pose_ctx"][test_clean_mask]
    print(f"\n=== Stage A Test Stress Benchmark (n={len(s_clean):,} 100%-clean unseen test clips) ===")

    regimes = ["mild_blackout", "severe_bad_lighting", "slow_fps_10fps", "bad_lighting_plus_jitter"]
    benchmark_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for reg in regimes:
        rng_test = np.random.default_rng(1000 + regimes.index(reg))
        s_deg, v_sim = simulate_degradation_batch(s_clean, v_clean, mode=reg, rng=rng_test)

        preds_map = {
            "Nearest": classical_interpolate_batch(s_deg, v_sim, method="nearest"),
            "Linear": classical_interpolate_batch(s_deg, v_sim, method="linear"),
            "CubicSpline": classical_interpolate_batch(s_deg, v_sim, method="cubic_spline"),
            "ShuttleOnly_TCN": run_inpainter_inference(m_only, s_deg, v_sim, pc_clean, use_pose=False, device=device),
            "PoseGuided_TCN": run_inpainter_inference(m_pose, s_deg, v_sim, pc_clean, use_pose=True, device=device),
        }

        benchmark_results[reg] = {}
        print(f"\nRegime: {reg}")
        print(f"  {'Method':<18} | {'MAE':>8} | {'RMSE':>8} | {'720p Err(px)':>12} | {'Impact RMSE':>11}")
        print("  " + "-" * 68)
        for mname, p_arr in preds_map.items():
            metrics = compute_trajectory_metrics(p_arr, s_clean, v_clean, v_sim)
            benchmark_results[reg][mname] = metrics
            print(
                f"  {mname:<18} | {metrics['masked_mae']:8.5f} | {metrics['masked_rmse']:8.5f} | "
                f"{metrics['mean_pixel_err_720p']:10.2f}px | {metrics['impact_window_rmse']:11.5f}"
            )

    # 4. Recover Real Missing Shuttle Frames across train / val / test for Stage B
    print("\nGenerating recovered shuttle trajectories & linear baselines for Stage B...")
    recovered_pack: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        s_raw = splits_ctx[split]["shuttle"]
        v_raw = splits_ctx[split]["vis"]
        pc_s = splits_ctx[split]["pose_ctx"]

        # Linear-interpolated version (for E3 ablation)
        s_lin = classical_interpolate_batch(s_raw, v_raw, method="linear")
        # Pose-guided neural recovery (for E4 proposed model): preserve clean observed coords, recover missing
        s_rec = run_inpainter_inference(
            m_pose, s_raw, v_raw, pc_s, use_pose=True, device=device, preserve_observed=True
        )
        recovered_pack[f"pos_filled_{split}"] = splits_ctx[split]["pos_filled"]
        recovered_pack[f"shuttle_linear_{split}"] = s_lin
        recovered_pack[f"shuttle_recovered_{split}"] = s_rec

    np.savez(CACHE_DIR / "recovered_shuttle.npz", **recovered_pack)

    stage_a_summary = {
        "n_clean_test_clips": int(len(s_clean)),
        "models": {
            "ShuttleOnly_TCN": {k: v for k, v in info_only.items() if k != "history"},
            "PoseGuided_TCN": {k: v for k, v in info_pose.items() if k != "history"},
        },
        "histories": {
            "ShuttleOnly_TCN": info_only["history"],
            "PoseGuided_TCN": info_pose["history"],
        },
        "stress_benchmark": benchmark_results,
    }
    with open(RES_DIR / "stage_a_trajectory_metrics.json", "w", encoding="utf-8") as f:
        json.dump(stage_a_summary, f, indent=2)

    print(f"\n[Stage A Complete] Saved checkpoints, results/stage_a_trajectory_metrics.json, and data_cache/recovered_shuttle.npz.")


if __name__ == "__main__":
    main()
