"""
ERA 222 Deep Learning Final Project — Stage A: Pose-Guided Shuttlecock Trajectory Recovery

Reconstructs clean, continuous 30-FPS 2D shuttlecock trajectories from degraded inputs
suffering from:
  1. Bad lighting / motion blur / occlusion (contiguous blackout bursts up to 16 frames),
  2. Slow-FPS capture (10–15 FPS temporal subsampling -> 30 FPS super-resolution),
  3. Detector jitter & false-positive outlier spikes.

Key architectural insight:
  Purely kinematic interpolators (Linear, Cubic Spline) cut across sharp V-shaped velocity
  inflections at racket contact. By conditioning a lightweight Bidirectional Multi-Scale
  Dilated Residual 1D-TCN on both players' 2D skeletons (`joints`) and court positions (`pos`),
  the network infers exact impact timing and launch direction even when the shuttle disappears
  around contact.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Fast Vectorized Pre-fill & Gap-Feature Utilities (NumPy & PyTorch compatible)
# ---------------------------------------------------------------------------

def linear_prefill_trajectory_np(
    coords: np.ndarray,
    vis: np.ndarray,
    default_xy: Tuple[float, float] = (0.5, 0.5),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mask-aware linear pre-fill for a single trajectory `(T, 2)` with binary mask `vis (T,)`.
    Returns:
      prefill  : (T, 2) float32 linearly interpolated between observed frames (edge-clamped)
      dt_prev  : (T,)   float32 normalized distance [0, 1] to previous observed frame
      dt_next  : (T,)   float32 normalized distance [0, 1] to next observed frame
      has_obs  : (T,)   float32 1.0 if clip has >=1 observed frame else 0.0
    """
    T = coords.shape[0]
    obs_idx = np.flatnonzero(vis > 0.5)
    if len(obs_idx) == 0:
        prefill = np.full((T, 2), default_xy, dtype=np.float32)
        return (
            prefill,
            np.ones((T,), dtype=np.float32),
            np.ones((T,), dtype=np.float32),
            np.zeros((T,), dtype=np.float32),
        )

    t_grid = np.arange(T, dtype=np.float32)
    prefill = np.empty((T, 2), dtype=np.float32)
    if len(obs_idx) == 1:
        prefill[:] = coords[obs_idx[0]]
    else:
        obs_t = obs_idx.astype(np.float32)
        prefill[:, 0] = np.interp(t_grid, obs_t, coords[obs_idx, 0]).astype(np.float32)
        prefill[:, 1] = np.interp(t_grid, obs_t, coords[obs_idx, 1]).astype(np.float32)

    # Compute normalized distance to previous and next observed frames
    dt_prev = np.ones((T,), dtype=np.float32)
    dt_next = np.ones((T,), dtype=np.float32)
    last_seen = -1
    for t in range(T):
        if vis[t] > 0.5:
            last_seen = t
            dt_prev[t] = 0.0
        elif last_seen >= 0:
            dt_prev[t] = (t - last_seen) / max(1.0, T - 1.0)
    next_seen = -1
    for t in range(T - 1, -1, -1):
        if vis[t] > 0.5:
            next_seen = t
            dt_next[t] = 0.0
        elif next_seen >= 0:
            dt_next[t] = (next_seen - t) / max(1.0, T - 1.0)

    has_obs = np.ones((T,), dtype=np.float32)
    return prefill, dt_prev, dt_next, has_obs


def fill_pos_batch_np(pos: np.ndarray, pos_vis: np.ndarray) -> np.ndarray:
    """Mask-aware linear pre-fill for player court positions `(N, T, 2, 2)` -> `(N, T, 2, 2)`."""
    N, T, _, _ = pos.shape
    out = np.empty_like(pos, dtype=np.float32)
    defaults = [(0.5, 0.25), (0.5, 0.75)]  # Typical Top (P0) and Bottom (P1) court centers
    for i in range(N):
        for p in range(2):
            v = pos_vis[i, :, p]
            if v.all():
                out[i, :, p, :] = pos[i, :, p, :]
            else:
                pf, _, _, _ = linear_prefill_trajectory_np(pos[i, :, p, :], v, default_xy=defaults[p])
                out[i, :, p, :] = pf
    return out


def build_shuttle_inpainter_tensor_np(
    shuttle_obs: np.ndarray,
    obs_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build Stage A shuttle input channels `(N, 8, T)` and linear prefill `(N, T, 2)`.
    Channels (8):
      0..1: prefill_xy - 0.5 (centered coordinates)
      2   : obs_mask (1 = observed, 0 = missing)
      3..4: dt_prev, dt_next (normalized gap to nearest observed neighbors)
      5..6: prefill velocity (vx, vy) * 10
      7   : has_any_obs indicator
    """
    N, T, _ = shuttle_obs.shape
    prefill_all = np.empty((N, T, 2), dtype=np.float32)
    feats = np.empty((N, 8, T), dtype=np.float32)
    for i in range(N):
        pf, dtp, dtn, ho = linear_prefill_trajectory_np(shuttle_obs[i], obs_mask[i])
        prefill_all[i] = pf
        vel = np.zeros_like(pf)
        vel[1:] = (pf[1:] - pf[:-1]) * 10.0
        vel[0] = vel[1]
        feats[i, 0:2, :] = (pf - 0.5).T
        feats[i, 2, :] = obs_mask[i].astype(np.float32)
        feats[i, 3, :] = dtp
        feats[i, 4, :] = dtn
        feats[i, 5:7, :] = vel.T
        feats[i, 7, :] = ho
    return feats, prefill_all


def build_pose_context_tensor_np(
    joints_norm: np.ndarray,
    pos_filled: np.ndarray,
    pos_vis: np.ndarray,
) -> np.ndarray:
    """
    Build Stage A pose + court context channels `(N, 142, T)`:
      - joints_norm (68) + joints_vel (68) + (pos_filled - 0.5) (4) + pos_vis (2)
    """
    N, _, T = joints_norm.shape
    j_vel = np.zeros_like(joints_norm, dtype=np.float32)
    j_vel[:, :, 1:] = joints_norm[:, :, 1:] - joints_norm[:, :, :-1]
    j_vel[:, :, 0] = j_vel[:, :, 1]

    pos_c = (pos_filled.reshape(N, T, 4) - 0.5).transpose(0, 2, 1).astype(np.float32)
    pv = pos_vis.transpose(0, 2, 1).astype(np.float32)
    return np.concatenate([joints_norm.astype(np.float32), j_vel, pos_c, pv], axis=1)


# ---------------------------------------------------------------------------
# Classical Baselines for Stage A Comparison
# ---------------------------------------------------------------------------

def classical_interpolate_batch(
    shuttle_obs: np.ndarray,
    obs_mask: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    """
    Classical trajectory baselines:
      - 'nearest'      : Zero-order hold / nearest observed frame
      - 'linear'       : Piecewise linear interpolation (edge-clamped)
      - 'cubic_spline' : Natural Cubic Spline interpolation (clamped to [0, 1])
    """
    N, T, _ = shuttle_obs.shape
    out = np.empty((N, T, 2), dtype=np.float32)
    t_grid = np.arange(T, dtype=np.float64)

    for i in range(N):
        obs_idx = np.flatnonzero(obs_mask[i] > 0.5)
        if len(obs_idx) == 0:
            out[i] = 0.5
            continue
        if len(obs_idx) == 1:
            out[i] = shuttle_obs[i, obs_idx[0]]
            continue

        obs_t = obs_idx.astype(np.float64)
        obs_xy = shuttle_obs[i, obs_idx].astype(np.float64)

        if method == "nearest":
            # Nearest observed index for every frame
            dist = np.abs(t_grid[:, None] - obs_t[None, :])
            nearest_k = np.argmin(dist, axis=1)
            out[i] = obs_xy[nearest_k].astype(np.float32)
        elif method == "linear":
            out[i, :, 0] = np.interp(t_grid, obs_t, obs_xy[:, 0]).astype(np.float32)
            out[i, :, 1] = np.interp(t_grid, obs_t, obs_xy[:, 1]).astype(np.float32)
        elif method == "cubic_spline":
            if len(obs_idx) < 4:
                out[i, :, 0] = np.interp(t_grid, obs_t, obs_xy[:, 0]).astype(np.float32)
                out[i, :, 1] = np.interp(t_grid, obs_t, obs_xy[:, 1]).astype(np.float32)
            else:
                # Use clamped extrapolation outside observed span to avoid Runge explosion
                for d in range(2):
                    cs = CubicSpline(obs_t, obs_xy[:, d], bc_type="natural")
                    pred = cs(np.clip(t_grid, obs_t[0], obs_t[-1]))
                    out[i, :, d] = np.clip(pred, 0.0, 1.0).astype(np.float32)
        else:
            raise ValueError(f"Unknown classical method: {method}")
    return out


# ---------------------------------------------------------------------------
# Synthetic Degradation Simulator (Bad Lighting, Slow FPS, Detector Jitter)
# ---------------------------------------------------------------------------

def simulate_degradation_batch(
    shuttle_gt: np.ndarray,
    gt_vis: np.ndarray,
    mode: str = "random_train",
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply realistic shuttlecock degradation to `(N, T, 2)` trajectories with valid mask `gt_vis (N, T)`.

    Modes:
      - 'mild_blackout'            : 4–8 frame contiguous blackout burst
      - 'severe_bad_lighting'      : 12–16 frame contiguous blackout centered near impact (frames 7..23)
      - 'slow_fps_10fps'           : Keep every 3rd frame (30 FPS -> 10 FPS temporal super-resolution)
      - 'bad_lighting_plus_jitter' : 10–14 frame blackout + Gaussian jitter (std=0.015) + 5% outlier spikes
      - 'random_train'             : Balanced mixture for robust self-supervised Stage A training
    Returns:
      shuttle_deg : (N, T, 2) float32 degraded coordinates (0.0 where masked)
      sim_vis     : (N, T)    float32 binary mask of remaining observed frames (subset of gt_vis)
    """
    if rng is None:
        rng = np.random.default_rng()

    N, T, _ = shuttle_gt.shape
    shuttle_deg = shuttle_gt.astype(np.float32).copy()
    sim_vis = (gt_vis > 0.5).astype(np.float32).copy()

    for i in range(N):
        valid_count = int(sim_vis[i].sum())
        if valid_count <= 2:
            continue

        cur_mode = mode
        if mode == "random_train":
            p = rng.random()
            if p < 0.30:
                cur_mode = "mild_blackout"
            elif p < 0.58:
                cur_mode = "severe_bad_lighting"
            elif p < 0.78:
                cur_mode = "slow_fps_10fps"
            elif p < 0.94:
                cur_mode = "bad_lighting_plus_jitter"
            elif p < 0.97:
                cur_mode = "slow_fps_15fps"
            else:
                cur_mode = "all_masked"

        if cur_mode == "mild_blackout":
            blen = int(rng.integers(4, 9))
            start = int(rng.integers(0, T - blen + 1))
            sim_vis[i, start : start + blen] = 0.0

        elif cur_mode == "severe_bad_lighting":
            blen = int(rng.integers(12, 17))
            # Bias blackout over the central impact phase
            center = int(rng.integers(11, 20))
            start = max(0, min(T - blen, center - blen // 2))
            sim_vis[i, start : start + blen] = 0.0

        elif cur_mode == "slow_fps_10fps":
            offset = int(rng.integers(0, 3)) if mode == "random_train" else 0
            keep = np.zeros(T, dtype=np.float32)
            keep[offset::3] = 1.0
            sim_vis[i] *= keep

        elif cur_mode == "slow_fps_15fps":
            offset = int(rng.integers(0, 2))
            keep = np.zeros(T, dtype=np.float32)
            keep[offset::2] = 1.0
            sim_vis[i] *= keep

        elif cur_mode == "bad_lighting_plus_jitter":
            blen = int(rng.integers(10, 15))
            start = int(rng.integers(2, T - blen - 1))
            sim_vis[i, start : start + blen] = 0.0
            # Add Gaussian detector jitter to remaining observed frames
            obs = sim_vis[i] > 0.5
            noise = rng.normal(0.0, 0.015, size=(int(obs.sum()), 2)).astype(np.float32)
            shuttle_deg[i, obs] = np.clip(shuttle_deg[i, obs] + noise, 0.0, 1.0)
            # 5% false-positive outlier spikes on observed frames
            obs_indices = np.flatnonzero(obs)
            if len(obs_indices) > 0:
                spike_mask = rng.random(len(obs_indices)) < 0.05
                for idx in obs_indices[spike_mask]:
                    shuttle_deg[i, idx] = np.clip(
                        shuttle_deg[i, idx] + rng.uniform(-0.18, 0.18, size=2).astype(np.float32),
                        0.0,
                        1.0,
                    )

        elif cur_mode == "all_masked":
            sim_vis[i, :] = 0.0

        # Ensure masked entries are strictly zeroed
        shuttle_deg[i, sim_vis[i] < 0.5] = 0.0

    return shuttle_deg, sim_vis


# ---------------------------------------------------------------------------
# Neural Building Blocks & Stage A Inpainter Architectures
# ---------------------------------------------------------------------------

class SEBlock1D(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention for 1D sequences."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class DilatedResBlock1D(nn.Module):
    """Bidirectional multi-scale dilated residual block with SE recalibration."""

    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return self.act(x + h)


class ShuttleOnlyInpainter(nn.Module):
    """Ablation Stage A model: Bidirectional Dilated TCN using shuttle stream ONLY (no pose/pos)."""

    def __init__(self, shuttle_ch: int = 8, hidden_dim: int = 112, dropout: float = 0.15) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(shuttle_ch, hidden_dim, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock1D(hidden_dim, dilation=1, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=2, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=4, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=1, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 2, kernel_size=1),
        )
        # Zero-init final layer so epoch 0 starts cleanly at linear-interpolation baseline
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        shuttle_feats: torch.Tensor,
        prefill_xy: torch.Tensor,
        pose_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.stem(shuttle_feats)
        h = self.blocks(h)
        delta = self.head(h).transpose(1, 2)  # (B, T, 2)
        return torch.clamp(prefill_xy + delta, 0.0, 1.0)


class PoseGuidedShuttleInpainter(nn.Module):
    """
    Proposed Stage A model: Pose-Guided Bidirectional Dilated Residual TCN.
    Conditions shuttle trajectory reconstruction on both players' 2D skeletons + velocities
    and court positions so sharp racket-impact bends are accurately inferred during
    bad-lighting blackouts and slow-FPS gaps.
    """

    def __init__(
        self,
        shuttle_ch: int = 8,
        pose_ctx_ch: int = 142,
        pose_emb_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pose_encoder = nn.Sequential(
            nn.Conv1d(pose_ctx_ch, 96, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(96, pose_emb_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(pose_emb_dim),
            nn.GELU(),
        )
        self.shuttle_stem = nn.Sequential(
            nn.Conv1d(shuttle_ch, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        # Cross-context fusion gate modulating pose features based on shuttle visibility/gaps
        self.fuse_proj = nn.Sequential(
            nn.Conv1d(64 + pose_emb_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock1D(hidden_dim, dilation=1, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=2, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=4, dropout=dropout),
            DilatedResBlock1D(hidden_dim, dilation=1, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 2, kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        shuttle_feats: torch.Tensor,
        prefill_xy: torch.Tensor,
        pose_ctx: torch.Tensor,
    ) -> torch.Tensor:
        hs = self.shuttle_stem(shuttle_feats)       # (B, 64, T)
        hp = self.pose_encoder(pose_ctx)            # (B, 64, T)
        h = self.fuse_proj(torch.cat([hs, hp], dim=1))  # (B, 128, T)
        h = self.blocks(h)
        delta = self.head(h).transpose(1, 2)        # (B, T, 2)
        return torch.clamp(prefill_xy + delta, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Physics-Informed Multi-Term Loss
# ---------------------------------------------------------------------------

class TrajectoryRecoveryLoss(nn.Module):
    """
    Physics-informed loss combining:
      1. Masked reconstruction SmoothL1 (primary focus on missing frames),
      2. Observed denoising SmoothL1 (stabilizes noisy/jittered frames),
      3. Velocity consistency SmoothL1 (first temporal derivative),
      4. Acceleration consistency SmoothL1 (second temporal derivative for smooth parabolic arcs).
    """

    def __init__(
        self,
        beta: float = 0.02,
        w_masked: float = 1.0,
        w_obs: float = 0.25,
        w_vel: float = 0.50,
        w_acc: float = 0.15,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.w_masked = w_masked
        self.w_obs = w_obs
        self.w_vel = w_vel
        self.w_acc = w_acc

    def _masked_smooth_l1(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        elem = F.smooth_l1_loss(pred, target, reduction="none", beta=self.beta).mean(dim=-1)  # (B, T)
        denom = mask.sum().clamp_min(1.0)
        return (elem * mask).sum() / denom

    def forward(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        gt_vis: torch.Tensor,
        sim_vis: torch.Tensor,
    ) -> torch.Tensor:
        masked_valid = gt_vis * (1.0 - sim_vis)
        obs_valid = gt_vis * sim_vis

        loss_m = self._masked_smooth_l1(pred, gt, masked_valid)
        loss_o = self._masked_smooth_l1(pred, gt, obs_valid)

        # First-order velocity consistency where consecutive frames are ground-truth valid
        vel_pred = pred[:, 1:, :] - pred[:, :-1, :]
        vel_gt = gt[:, 1:, :] - gt[:, :-1, :]
        vel_mask = gt_vis[:, 1:] * gt_vis[:, :-1]
        loss_v = self._masked_smooth_l1(vel_pred, vel_gt, vel_mask)

        # Second-order acceleration consistency
        acc_pred = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
        acc_gt = gt[:, 2:, :] - 2.0 * gt[:, 1:-1, :] + gt[:, :-2, :]
        acc_mask = gt_vis[:, 2:] * gt_vis[:, 1:-1] * gt_vis[:, :-2]
        loss_a = self._masked_smooth_l1(acc_pred, acc_gt, acc_mask)

        return (
            self.w_masked * loss_m
            + self.w_obs * loss_o
            + self.w_vel * loss_v
            + self.w_acc * loss_a
        )


def compute_trajectory_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    gt_vis: np.ndarray,
    sim_vis: np.ndarray,
    img_w: float = 1280.0,
    img_h: float = 720.0,
) -> Dict[str, float]:
    """Compute masked MAE, masked RMSE, Euclidean 720p pixel error, and impact-window RMSE."""
    eval_mask = (gt_vis > 0.5) & (sim_vis < 0.5)
    if not eval_mask.any():
        eval_mask = gt_vis > 0.5

    diff = pred[eval_mask] - gt[eval_mask]  # (K, 2)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    px_dx = diff[:, 0] * img_w
    px_dy = diff[:, 1] * img_h
    euclid_px = float(np.mean(np.sqrt(px_dx ** 2 + px_dy ** 2)))

    # Impact-window error (frames 10..20 around racket hit)
    imp_mask = np.zeros_like(eval_mask)
    imp_mask[:, 10:21] = eval_mask[:, 10:21]
    if imp_mask.any():
        imp_diff = pred[imp_mask] - gt[imp_mask]
        impact_rmse = float(np.sqrt(np.mean(imp_diff ** 2)))
    else:
        impact_rmse = rmse

    return {
        "masked_mae": round(mae, 5),
        "masked_rmse": round(rmse, 5),
        "mean_pixel_err_720p": round(euclid_px, 2),
        "impact_window_rmse": round(impact_rmse, 5),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    B, T = 4, 30
    s_feat = torch.randn(B, 8, T)
    pf = torch.rand(B, T, 2)
    p_ctx = torch.randn(B, 142, T)

    m_only = ShuttleOnlyInpainter()
    m_pose = PoseGuidedShuttleInpainter()
    y1 = m_only(s_feat, pf)
    y2 = m_pose(s_feat, pf, p_ctx)
    assert y1.shape == (B, T, 2) and y2.shape == (B, T, 2)
    assert y2.min().item() >= 0.0 and y2.max().item() <= 1.0
    print(f"ShuttleOnlyInpainter       OK | Params={count_parameters(m_only):,} | Out={tuple(y1.shape)}")
    print(f"PoseGuidedShuttleInpainter OK | Params={count_parameters(m_pose):,} | Out={tuple(y2.shape)}")
