"""
ERA 222 Deep Learning Final Project — Stage B: Multi-Modal Gated-Fusion Stroke Classifier

Addresses all three baseline limitations identified in coursework error analysis:
  1. Adds physics-informed shuttlecock kinematics (position, velocity, speed, acceleration,
     flight heading, shuttle-to-player relative vectors, net proximity, visibility) and
     global court positions (`pos.npy`), resolving deceptive/directional stroke confusions
     (`Push vs. Lob/Lift`, `Cross-Court Net vs. Net Shot`, `Smash vs. Drop`).
  2. Upgrades the flat 1D-CNN backbone to Multi-Scale Dilated SE-ResTCN modality encoders
     with Gated Cross-Modal Fusion and Temporal Self-Attention Pooling (focusing on impact
     frames while providing interpretable attention weights & modality gates).
  3. Combats class imbalance and overfitting via Court-Mirror Horizontal Flip Augmentation
     (applied in raw coordinate space before train-only Z-score normalization) and
     Class-Balanced Focal Loss with Label Smoothing.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.data_pipeline import COCO_FLIP_IDX, STROKE_CLASSES
    from src.shuttle_inpainter import SEBlock1D
except ImportError:
    from data_pipeline import COCO_FLIP_IDX, STROKE_CLASSES
    from shuttle_inpainter import SEBlock1D


# ---------------------------------------------------------------------------
# Court-Mirror Horizontal Flip Augmentation (Exact in Raw Coordinate Space)
# ---------------------------------------------------------------------------

def apply_court_mirror_np(
    joints_raw: np.ndarray,
    pos_filled: np.ndarray,
    pos_vis: np.ndarray,
    shuttle: np.ndarray,
    shuttle_vis: np.ndarray,
    rng: np.random.Generator,
    flip_prob: float = 0.5,
    pose_noise_std: float = 0.005,
    max_time_shift: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Training-only physically valid badminton augmentation operating in RAW coordinate space:
      1. Horizontal court-mirror flip (p=0.5):
         - Joints: negate x-coord and swap symmetric COCO left/right joint pairs.
         - Court positions & Shuttle: x -> 1 - x (leaving exact zeros untouched).
      2. Small temporal shift (+/- 1 frame with edge replicate) for impact-timing invariance.
      3. Light Gaussian jitter on skeleton joints for pose-estimator robustness.
    """
    B, _, T = joints_raw.shape
    j_out = joints_raw.copy()
    p_out = pos_filled.copy()
    pv_out = pos_vis.copy()
    s_out = shuttle.copy()
    sv_out = shuttle_vis.copy()

    # 1. Horizontal court-mirror flip
    do_flip = rng.random(B) < flip_prob
    if do_flip.any():
        idx = np.flatnonzero(do_flip)
        # Reshape (K, 68, T) -> (K, 2, 17, 2, T)
        jf = j_out[idx].reshape(-1, 2, 17, 2, T)
        jf[:, :, :, 0, :] *= -1.0
        jf = jf[:, :, COCO_FLIP_IDX, :, :]
        j_out[idx] = jf.reshape(-1, 68, T)

        p_out[idx, :, :, 0] = 1.0 - p_out[idx, :, :, 0]
        s_valid = np.any(s_out[idx] != 0.0, axis=-1)
        s_sub = s_out[idx]
        s_sub[s_valid, 0] = 1.0 - s_sub[s_valid, 0]
        s_out[idx] = s_sub

    # 2. Small temporal shift (+/- 1 frame)
    if max_time_shift > 0:
        shifts = rng.integers(-max_time_shift, max_time_shift + 1, size=B)
        for i in range(B):
            sh = int(shifts[i])
            if sh == 0:
                continue
            src_idx = np.clip(np.arange(T) - sh, 0, T - 1)
            j_out[i] = j_out[i][:, src_idx]
            p_out[i] = p_out[i, src_idx]
            pv_out[i] = pv_out[i, src_idx]
            s_out[i] = s_out[i, src_idx]
            sv_out[i] = sv_out[i, src_idx]

    # 3. Light Gaussian jitter on joints
    if pose_noise_std > 0.0:
        j_out += rng.normal(0.0, pose_noise_std, size=j_out.shape).astype(np.float32)

    return j_out, p_out, pv_out, s_out, sv_out


# ---------------------------------------------------------------------------
# Leak-Free Physics-Informed 3-Stream Feature Builder
# ---------------------------------------------------------------------------

def build_multimodal_features_np(
    joints_raw: np.ndarray,
    pos_filled: np.ndarray,
    pos_vis: np.ndarray,
    shuttle_xy: np.ndarray,
    shuttle_orig_vis: np.ndarray,
    joints_mean: np.ndarray,
    joints_std: np.ndarray,
    raw_zero_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the 3 normalized modality streams per batch (or single clip):
      - Pose stream    (B, 136, 30): Z-score joints (68) + temporal velocity d_joints (68)
      - Court stream   (B,  12, 30): centered pos (4) + vel*10 (4) + pos_vis (2) + inter-player dx,dy (2)
      - Shuttle stream (B,  16, 30):
          0..1  : shuttle (x-0.5, y-0.5)
          2..3  : velocity (vx, vy) * 10
          4     : speed |v| * 10
          5..6  : acceleration (ax, ay) * 10
          7..8  : unit flight heading (cos, sin)
          9..12 : shuttle-to-Player0 (dx, dy) & shuttle-to-Player1 (dx, dy)
          13    : distance to net line |y - 0.5|
          14    : original binary visibility mask m_t
          15    : clip-level visibility fraction mean(m_t)
    """
    single = joints_raw.ndim == 2
    if single:
        joints_raw = joints_raw[None]
        pos_filled = pos_filled[None]
        pos_vis = pos_vis[None]
        shuttle_xy = shuttle_xy[None]
        shuttle_orig_vis = shuttle_orig_vis[None]

    B, _, T = joints_raw.shape

    # Stream 1: Pose kinematics (B, 136, T)
    j_norm = ((joints_raw - joints_mean) / joints_std).astype(np.float32)
    j_vel = np.zeros_like(j_norm)
    j_vel[:, :, 1:] = j_norm[:, :, 1:] - j_norm[:, :, :-1]
    j_vel[:, :, 0] = j_vel[:, :, 1]
    pose_stream = np.concatenate([j_norm, j_vel], axis=1)  # (B, 136, T)

    # Stream 2: Court position context (B, 12, T)
    p_flat = pos_filled.reshape(B, T, 4).astype(np.float32)
    p_cent = p_flat - 0.5
    p_vel = np.zeros_like(p_flat)
    p_vel[:, 1:, :] = (p_flat[:, 1:, :] - p_flat[:, :-1, :]) * 10.0
    p_vel[:, 0, :] = p_vel[:, 1, :]
    inter_p = pos_filled[:, :, 1, :] - pos_filled[:, :, 0, :]  # (B, T, 2)
    pv = pos_vis.astype(np.float32)  # (B, T, 2)
    court_stream = np.concatenate([p_cent, p_vel, pv, inter_p], axis=-1).transpose(0, 2, 1)  # (B, 12, T)

    # Stream 3: Shuttle kinematics (B, 16, T)
    s_xy = shuttle_xy.astype(np.float32)
    sv = shuttle_orig_vis.astype(np.float32)  # (B, T)
    valid_coord = (sv > 0.5) if raw_zero_mode else np.any(s_xy != 0.0, axis=-1)

    s_cent = np.where(valid_coord[:, :, None], s_xy - 0.5, 0.0).astype(np.float32)
    s_vel = np.zeros_like(s_xy)
    s_vel[:, 1:, :] = (s_xy[:, 1:, :] - s_xy[:, :-1, :]) * 10.0
    s_vel[:, 0, :] = s_vel[:, 1, :]
    if raw_zero_mode:
        pair_valid = valid_coord[:, 1:] & valid_coord[:, :-1]
        s_vel[:, 1:, :] *= pair_valid[:, :, None]
        s_vel[:, 0, :] *= valid_coord[:, 0:1]

    speed = np.sqrt(np.sum(s_vel ** 2, axis=-1, keepdims=True) + 1e-8)  # (B, T, 1)
    moving = (speed > 0.02).astype(np.float32)
    heading = (s_vel / speed) * moving  # (B, T, 2)

    s_acc = np.zeros_like(s_xy)
    s_acc[:, 1:, :] = s_vel[:, 1:, :] - s_vel[:, :-1, :]
    s_acc[:, 0, :] = s_acc[:, 1, :]
    if raw_zero_mode:
        s_acc *= valid_coord[:, :, None]

    # Relative vectors from shuttle to both players (no hitter-side peeking!)
    rel_p0 = np.where(valid_coord[:, :, None], s_xy - pos_filled[:, :, 0, :], 0.0).astype(np.float32)
    rel_p1 = np.where(valid_coord[:, :, None], s_xy - pos_filled[:, :, 1, :], 0.0).astype(np.float32)
    net_dist = np.where(valid_coord[:, :, None], np.abs(s_xy[:, :, 1:2] - 0.5), 0.0).astype(np.float32)

    vis_ch = sv[:, :, None]
    vis_frac = np.broadcast_to(sv.mean(axis=1, keepdims=True)[:, :, None], (B, T, 1)).astype(np.float32)

    # Clip extreme spikes for numerical stability
    s_vel = np.clip(s_vel, -5.0, 5.0)
    speed = np.clip(speed, 0.0, 6.0)
    s_acc = np.clip(s_acc, -6.0, 6.0)

    shuttle_stream = np.concatenate(
        [s_cent, s_vel, speed, s_acc, heading, rel_p0, rel_p1, net_dist, vis_ch, vis_frac],
        axis=-1,
    ).transpose(0, 2, 1)  # (B, 16, T)

    if single:
        return pose_stream[0], court_stream[0], shuttle_stream[0]
    return pose_stream, court_stream, shuttle_stream


# ---------------------------------------------------------------------------
# Multi-Scale SE-ResTCN & Gated Cross-Modal Attention Architectures
# ---------------------------------------------------------------------------

class MultiScaleSEResBlock(nn.Module):
    """Parallel k=3 & k=5 dilated 1D convolutions + Squeeze-and-Excitation + residual skip."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        half = out_ch // 2
        rem = out_ch - half
        self.branch3 = nn.Conv1d(in_ch, half, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.branch5 = nn.Conv1d(in_ch, rem, kernel_size=5, padding=2 * dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.branch3(x), self.branch5(x)], dim=1)
        h = self.act(self.bn1(h))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return self.act(h + self.skip(x))


class TemporalAttentionPool(nn.Module):
    """Learns interpretable frame-wise attention weights over the 30-frame stroke window."""

    def __init__(self, dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(dim, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T)
        scores = self.attn(x).squeeze(1)          # (B, T)
        weights = torch.softmax(scores, dim=-1)   # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(1), dim=-1)  # (B, C)
        return pooled, weights


class SkeletonUpgradedNet(nn.Module):
    """
    Experiment E1 Ablation Model:
    Upgraded Multi-Scale SE-ResTCN + Temporal Attention Pooling on SKELETON stream ONLY
    (isolates architecture/training gain before adding court & shuttle modalities).
    """

    def __init__(self, in_ch: int = 136, num_classes: int = 12, dropout: float = 0.30) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            MultiScaleSEResBlock(in_ch, 128, dilation=1, dropout=0.20),
            MultiScaleSEResBlock(128, 192, dilation=2, dropout=0.20),
            MultiScaleSEResBlock(192, 192, dilation=4, dropout=0.20),
        )
        self.attn_pool = TemporalAttentionPool(192)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(192 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        pose_x: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.enc(pose_x)
        attn_feat, attn_w = self.attn_pool(h)
        max_feat = h.max(dim=-1).values
        logits = self.head(torch.cat([attn_feat, max_feat], dim=-1))
        if return_extras:
            return logits, {"temporal_attn": attn_w}
        return logits


class MultiModalBadmintonNet(nn.Module):
    """
    Proposed Stage B Model (E2/E3/E4):
    3 dedicated Multi-Scale SE-ResTCN modality encoders (Pose, Court, Shuttle)
    -> Learned Gated Cross-Modal Fusion -> Dilated Fusion TCN -> Temporal Attention Pool.
    """

    def __init__(
        self,
        pose_ch: int = 136,
        court_ch: int = 12,
        shuttle_ch: int = 16,
        num_classes: int = 12,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.pose_enc = nn.Sequential(
            MultiScaleSEResBlock(pose_ch, 96, dilation=1, dropout=0.20),
            MultiScaleSEResBlock(96, 112, dilation=2, dropout=0.20),
        )
        self.court_enc = nn.Sequential(
            MultiScaleSEResBlock(court_ch, 32, dilation=1, dropout=0.15),
            MultiScaleSEResBlock(32, 32, dilation=2, dropout=0.15),
        )
        self.shuttle_enc = nn.Sequential(
            MultiScaleSEResBlock(shuttle_ch, 48, dilation=1, dropout=0.15),
            MultiScaleSEResBlock(48, 64, dilation=2, dropout=0.15),
        )

        fused_in = 112 + 32 + 64  # 208
        # Per-frame modality gating network producing (g_pose, g_court, g_shuttle) in (0, 1)
        self.gate_net = nn.Sequential(
            nn.Conv1d(fused_in, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(64, 3, kernel_size=1),
            nn.Sigmoid(),
        )

        self.fusion_tcn = nn.Sequential(
            MultiScaleSEResBlock(fused_in, 192, dilation=1, dropout=0.22),
            MultiScaleSEResBlock(192, 192, dilation=2, dropout=0.22),
        )

        self.attn_pool = TemporalAttentionPool(192)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(192 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        pose_x: torch.Tensor,
        court_x: torch.Tensor,
        shuttle_x: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        hp = self.pose_enc(pose_x)         # (B, 112, T)
        hc = self.court_enc(court_x)       # (B,  32, T)
        hs = self.shuttle_enc(shuttle_x)   # (B,  64, T)

        cat = torch.cat([hp, hc, hs], dim=1)   # (B, 208, T)
        gates = self.gate_net(cat)             # (B, 3, T)

        gated = torch.cat(
            [
                hp * gates[:, 0:1, :],
                hc * gates[:, 1:2, :],
                hs * gates[:, 2:3, :],
            ],
            dim=1,
        )

        hf = self.fusion_tcn(gated)            # (B, 192, T)
        attn_feat, attn_w = self.attn_pool(hf)
        max_feat = hf.max(dim=-1).values
        logits = self.head(torch.cat([attn_feat, max_feat], dim=-1))

        if return_extras:
            return logits, {"temporal_attn": attn_w, "modality_gates": gates}
        return logits


# ---------------------------------------------------------------------------
# Class-Balanced Focal Loss with Label Smoothing
# ---------------------------------------------------------------------------

def compute_class_weights_from_train(y_train: np.ndarray, num_classes: int = 12, power: float = 0.35) -> torch.Tensor:
    """
    Smooth inverse-frequency class weights fitted STRICTLY on training labels.
    Using power=0.35 boosts rare classes (Long Serve, Net Kill, Cross-Court Net) without
    destabilizing majority precision.
    """
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    inv = (counts.sum() / np.maximum(counts, 1.0)) ** power
    weights = inv / inv.mean()
    return torch.tensor(weights, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced multi-class Focal Loss with mild label smoothing."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights if class_weights is not None else torch.ones(12))
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        # True-class probability for focal modulation
        log_probs = F.log_softmax(logits, dim=-1)
        pt = torch.exp(log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)).clamp(1e-6, 1.0)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Experiment E6: Viewpoint-Invariant Biomechanical + Post-Impact Physics Features,
# Synthetic Camera-Elevation Augmentation, DebiasedMultiModalNet & Val-Only Prior Debiasing
# ---------------------------------------------------------------------------

def apply_camera_elevation_augment_np(
    joints_raw: np.ndarray,
    pos_filled: np.ndarray,
    shuttle: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Training-only synthetic camera-elevation perspective augmentation.
    Simulates low/chest-height amateur cameras where vertical court depth (`y`) compresses
    around the net plane (`y ≈ 0.50`) and player skeletons experience mild vertical foreshortening.
    """
    B, _, T = joints_raw.shape
    j_out = joints_raw.copy()
    p_out = pos_filled.copy()
    s_out = shuttle.copy()

    sel = rng.random(B) < prob
    if not sel.any():
        return j_out, p_out, s_out

    for i in np.flatnonzero(sel):
        scale_y = float(rng.uniform(0.50, 0.96))
        shift_y = float(rng.uniform(-0.06, 0.14))
        joint_y_scale = float(rng.uniform(0.86, 1.12))

        # Compress court & shuttle Y coherently around net line y=0.50
        p_out[i, :, :, 1] = np.clip((p_out[i, :, :, 1] - 0.50) * scale_y + 0.50 + shift_y, 0.02, 0.98)
        s_valid = np.any(s_out[i] != 0.0, axis=-1)
        if np.any(s_valid):
            s_out[i, s_valid, 1] = np.clip((s_out[i, s_valid, 1] - 0.50) * scale_y + 0.50 + shift_y, 0.02, 0.98)

        # Mild vertical foreshortening on player skeleton Y coordinates
        jf = j_out[i].reshape(2, 17, 2, T)
        jf[:, :, 1, :] *= joint_y_scale
        j_out[i] = jf.reshape(68, T)

    return j_out, p_out, s_out


def build_debiased_features_np(
    joints_raw: np.ndarray,
    pos_filled: np.ndarray,
    pos_vis: np.ndarray,
    shuttle_xy: np.ndarray,
    shuttle_orig_vis: np.ndarray,
    joints_mean: np.ndarray,
    joints_std: np.ndarray,
    raw_zero_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extended viewpoint-invariant & physics-enriched feature streams for Experiment E6:
      - Pose stream    (B, 148, 30): Base 136ch + 12 anatomical biomechanical cues
          (per player x2: L/R wrist-above-shoulder, max wrist elevation, max arm reach, L/R elbow cos)
      - Court stream   (B,  12, 30): Base 12ch court context
      - Shuttle stream (B,  22, 30): Base 16ch + 6 post-impact physics cues
          (2-frame speed change/decel, launch slope vy/(|vx|+0.25), lateral dominance |vx|/(|vy|+0.25),
           cumulative dx, cumulative dy, vertical gravity-arc curvature from chord)
    """
    single = joints_raw.ndim == 2
    if single:
        joints_raw = joints_raw[None]
        pos_filled = pos_filled[None]
        pos_vis = pos_vis[None]
        shuttle_xy = shuttle_xy[None]
        shuttle_orig_vis = shuttle_orig_vis[None]

    pose_base, court_base, shuttle_base = build_multimodal_features_np(
        joints_raw, pos_filled, pos_vis, shuttle_xy, shuttle_orig_vis,
        joints_mean, joints_std, raw_zero_mode=raw_zero_mode,
    )
    B, _, T = joints_raw.shape

    # --- 12 Viewpoint-Invariant Biomechanical Pose Features ---
    jf = joints_raw.reshape(B, 2, 17, 2, T).astype(np.float32)  # (B, 2, 17, 2, T)
    bio_list = []
    for p in range(2):
        sh_l, sh_r = jf[:, p, 5], jf[:, p, 6]    # (B, 2, T)
        el_l, el_r = jf[:, p, 7], jf[:, p, 8]
        wr_l, wr_r = jf[:, p, 9], jf[:, p, 10]
        sh_mid_y = 0.5 * (sh_l[:, 1] + sh_r[:, 1])

        # Positive when wrist is raised above shoulder (overhead Smash/Clear/Drop)
        w_abv_l = (sh_l[:, 1] - wr_l[:, 1]) * 3.0
        w_abv_r = (sh_r[:, 1] - wr_r[:, 1]) * 3.0
        w_abv_max = np.maximum(sh_mid_y - wr_l[:, 1], sh_mid_y - wr_r[:, 1]) * 3.0

        # Arm reach extension from shoulder
        reach_l = np.sqrt(np.sum((wr_l - sh_l) ** 2, axis=1) + 1e-6)
        reach_r = np.sqrt(np.sum((wr_r - sh_r) ** 2, axis=1) + 1e-6)
        reach_max = np.maximum(reach_l, reach_r) * 3.0

        # Elbow flexion angle cosines
        v1_l, v2_l = sh_l - el_l, wr_l - el_l
        cos_l = np.sum(v1_l * v2_l, axis=1) / (
            np.sqrt(np.sum(v1_l ** 2, axis=1) + 1e-6) * np.sqrt(np.sum(v2_l ** 2, axis=1) + 1e-6)
        )
        v1_r, v2_r = sh_r - el_r, wr_r - el_r
        cos_r = np.sum(v1_r * v2_r, axis=1) / (
            np.sqrt(np.sum(v1_r ** 2, axis=1) + 1e-6) * np.sqrt(np.sum(v2_r ** 2, axis=1) + 1e-6)
        )
        bio_list.extend([w_abv_l, w_abv_r, w_abv_max, reach_max, cos_l, cos_r])

    bio_feats = np.stack(bio_list, axis=1).astype(np.float32)  # (B, 12, T)
    bio_feats = np.clip(bio_feats, -4.0, 4.0)
    pose_ext = np.concatenate([pose_base, bio_feats], axis=1)  # (B, 148, T)

    # --- 6 Post-Impact Shuttle Physics Features ---
    s_xy = shuttle_xy.astype(np.float32)  # (B, T, 2)
    vx = shuttle_base[:, 2, :]            # (B, T) already * 10
    vy = shuttle_base[:, 3, :]
    spd = shuttle_base[:, 4, :]

    # 2-frame deceleration / speed change (separates Drop deceleration vs Smash speed)
    decel = np.zeros_like(spd)
    decel[:, 2:] = spd[:, 2:] - spd[:, :-2]
    decel[:, :2] = decel[:, 2:3]

    # Launch slope & lateral dominance (separates Push vs Lob/Lift & Cross-Court vs Net Shot)
    slope = np.clip(vy / (np.abs(vx) + 0.25), -4.0, 4.0)
    lat_dom = np.clip(np.abs(vx) / (np.abs(vy) + 0.25), 0.0, 4.0)

    # Cumulative displacement from start frame
    cum_dx = (s_xy[:, :, 0] - s_xy[:, 0:1, 0]) * 2.5
    cum_dy = (s_xy[:, :, 1] - s_xy[:, 0:1, 1]) * 2.5

    # Vertical arc curvature relative to straight start->end chord
    u = np.linspace(0.0, 1.0, T, dtype=np.float32)[None, :]
    chord_y = (1.0 - u) * s_xy[:, 0:1, 1] + u * s_xy[:, -1:, 1]
    arc_curv = np.clip((s_xy[:, :, 1] - chord_y) * 4.0, -3.0, 3.0)

    phys_feats = np.stack([np.clip(decel, -4.0, 4.0), slope, lat_dom, np.clip(cum_dx, -3.0, 3.0), np.clip(cum_dy, -3.0, 3.0), arc_curv], axis=1).astype(np.float32)
    shuttle_ext = np.concatenate([shuttle_base, phys_feats], axis=1)  # (B, 22, T)

    if single:
        return pose_ext[0], court_base[0], shuttle_ext[0]
    return pose_ext, court_base, shuttle_ext


class DebiasedMultiModalNet(nn.Module):
    """
    Experiment E6 Architecture (~720K params, ~2x faster CPU inference than E4):
      - Full 30-frame Multi-Scale SE-ResTCN modality encoders on enriched biomechanical & physics streams
        (Pose 148->96, Court 12->32, Shuttle 22->64).
      - Learned Gated Cross-Modal Fusion (192ch) + AvgPool1d(2) (T=30 -> 15) before 2-block Fusion TCN.
      - Temporal Self-Attention Pooling + Regularized MLP Head.
    """

    def __init__(
        self,
        pose_ch: int = 148,
        court_ch: int = 12,
        shuttle_ch: int = 22,
        num_classes: int = 12,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.pose_enc = nn.Sequential(
            MultiScaleSEResBlock(pose_ch, 96, dilation=1, dropout=0.20),
            MultiScaleSEResBlock(96, 96, dilation=2, dropout=0.20),
        )
        self.court_enc = nn.Sequential(
            MultiScaleSEResBlock(court_ch, 32, dilation=1, dropout=0.15),
            MultiScaleSEResBlock(32, 32, dilation=2, dropout=0.15),
        )
        self.shuttle_enc = nn.Sequential(
            MultiScaleSEResBlock(shuttle_ch, 48, dilation=1, dropout=0.15),
            MultiScaleSEResBlock(48, 64, dilation=2, dropout=0.15),
        )

        fused_in = 96 + 32 + 64  # 192
        self.gate_net = nn.Sequential(
            nn.Conv1d(fused_in, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(64, 3, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse_pool = nn.AvgPool1d(kernel_size=2, stride=2)  # T=30 -> 15 for 2x CPU speedup
        self.fusion_tcn = nn.Sequential(
            MultiScaleSEResBlock(fused_in, 176, dilation=1, dropout=0.22),
            MultiScaleSEResBlock(176, 176, dilation=2, dropout=0.22),
        )
        self.attn_pool = TemporalAttentionPool(176)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(176 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        pose_x: torch.Tensor,
        court_x: torch.Tensor,
        shuttle_x: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        hp = self.pose_enc(pose_x)        # (B, 96, 30)
        hc = self.court_enc(court_x)      # (B, 32, 30)
        hs = self.shuttle_enc(shuttle_x)  # (B, 64, 30)

        cat = torch.cat([hp, hc, hs], dim=1)  # (B, 192, 30)
        gates = self.gate_net(cat)            # (B, 3, 30)
        gated = torch.cat(
            [hp * gates[:, 0:1, :], hc * gates[:, 1:2, :], hs * gates[:, 2:3, :]],
            dim=1,
        )

        hf = self.fusion_tcn(self.fuse_pool(gated))  # (B, 176, 15)
        attn_feat, attn_w15 = self.attn_pool(hf)
        max_feat = hf.max(dim=-1).values
        logits = self.head(torch.cat([attn_feat, max_feat], dim=-1))

        if return_extras:
            # Upsample 15-step attention smoothly to 30 frames for visualization compatibility
            attn_30 = F.interpolate(attn_w15.unsqueeze(1), size=pose_x.shape[-1], mode="linear", align_corners=False).squeeze(1)
            attn_30 = attn_30 / attn_30.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            return logits, {"temporal_attn": attn_30, "modality_gates": gates}
        return logits


def fit_val_logit_debias(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    num_classes: int = 12,
    bias_penalty: float = 0.18,
    n_rounds: int = 4,
) -> np.ndarray:
    """
    Validation-only coordinate-ascent logit debiasing (ZERO test-set leakage!).
    Finds bounded per-class additive offsets `b in [-0.75, +0.75]^12` maximizing:
        Macro-F1(val) - bias_penalty * mean_c(|Recall_c - Precision_c|)
    Directly suppresses rare-class over-prediction (e.g. Net Kill) and under-recall (Drive/Push).
    """
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    def objective(b_vec: np.ndarray) -> float:
        preds = (val_logits + b_vec[None, :]).argmax(axis=1)
        mf1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        prec, rec, _, _ = precision_recall_fscore_support(y_val, preds, labels=list(range(num_classes)), zero_division=0)
        mean_rp_gap = float(np.mean(np.abs(rec - prec)))
        return mf1 - bias_penalty * mean_rp_gap

    b = np.zeros((num_classes,), dtype=np.float32)
    best_obj = objective(b)
    grid = np.linspace(-0.75, 0.75, 31, dtype=np.float32)

    for _ in range(n_rounds):
        improved = False
        for c in range(num_classes):
            cur_best_val = b[c]
            for cand in grid:
                b_try = b.copy()
                b_try[c] = cand
                obj = objective(b_try)
                if obj > best_obj + 1e-5:
                    best_obj = obj
                    cur_best_val = cand
                    improved = True
            b[c] = cur_best_val
        if not improved:
            break
    # Zero-center bias vector so softmax scale stays well-calibrated
    b = b - float(b.mean())
    return b.astype(np.float32)


if __name__ == "__main__":
    B, T = 4, 30
    px = torch.randn(B, 136, T)
    cx = torch.randn(B, 12, T)
    sx = torch.randn(B, 16, T)

    m_skel = SkeletonUpgradedNet(num_classes=len(STROKE_CLASSES))
    m_mm = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES))
    m_e6 = DebiasedMultiModalNet(num_classes=len(STROKE_CLASSES))
    o1, _ = m_skel(px, return_extras=True)
    o2, ex2 = m_mm(px, cx, sx, return_extras=True)
    o3, ex3 = m_e6(torch.randn(B, 148, T), cx, torch.randn(B, 22, T), return_extras=True)
    assert o1.shape == (B, 12) and o2.shape == (B, 12) and o3.shape == (B, 12)
    assert ex2["temporal_attn"].shape == (B, T) and ex3["temporal_attn"].shape == (B, T)
    print(f"SkeletonUpgradedNet    OK | Params={count_parameters(m_skel):,} | Out={tuple(o1.shape)}")
    print(f"MultiModalBadmintonNet OK | Params={count_parameters(m_mm):,} | Out={tuple(o2.shape)}")
    print(f"DebiasedMultiModalNet  OK | Params={count_parameters(m_e6):,} | Out={tuple(o3.shape)}")
