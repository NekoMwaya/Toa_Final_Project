"""
ERA 222 Deep Learning Final Project — In-Domain BWF World Tour Broadcast Annotator (`birdeye_landscape.mp4`)

Annotates 2 full minutes (default 70s–190s, 3,000 frames @ 25 FPS) of real BWF World Tour
Men's Singles broadcast footage strictly on CPU without retraining:
  1. Automatic Full-Court Broadcast Gate: detects green BWF court mat vs. close-up / replay cuts,
     processing each continuous rally segment independently so tracks never bridge across camera cuts.
  2. Exact 3x3 Inverse BWF Court Homography: projects player feet from calibrated BWF broadcast
     doubles corners directly into ShuttleSet flat-court `pos` coordinates, while preserving raw
     16:9 normalized `shuttle` coordinates and ShuttleSet hip-midpoint skeleton alignment.
  3. High-Contrast White-Shuttle Tracker + v6 Physics Guards: positive foreground contrast against
     dark arena / red sponsor boards / emerald court, swinging-racket exclusion from high-speed
     streaks, Hampel spike removal, explicit `OUT_OF_VIEW` ceiling/side exit pausing, and strictly
     two-sided Stage A interior bridging with gravity-parabolic sanity fallback.
  4. 25 -> 30 FPS Mask-Aware Resampling (`src/data_pipeline.py`) + Live CPU Inference across all 5
     saved checkpoints (`E0 1D-CNN`, `E4 SE-ResTCN Selected`, `E6 Debiased`, `E7 BiLSTM`, `E8 TF`).

Usage:
    py -u annotate_bwf_video.py --video birdeye_landscape.mp4 --start-sec 70 --duration 120
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

from infer import COCO_EDGES, CPUInferencePipeline
from src.data_pipeline import (
    STROKE_CLASSES,
    TARGET_LEN,
    normalize_joints,
    resample_joints_clip,
    resample_masked_2d_coords,
    resample_pos_clip,
)
from src.multimodal_model import (
    MultiModalBadmintonNet,
    SkeletonUpgradedNet,
    build_debiased_features_np,
    build_multimodal_features_np,
)
from src.shuttle_inpainter import (
    build_pose_context_tensor_np,
    build_shuttle_inpainter_tensor_np,
    classical_interpolate_batch,
    fill_pos_batch_np,
)
from test_real_video import (
    OnnxPoseWithAssist,
    PoseDet,
    _blob_orientation,
    assign_two_players,
    draw_limb_tight_body_mask,
    get_racket_capsules,
    is_in_racket_zone,
    normalize_player_joints_hip_aligned,
)


ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data_cache"
RES_DIR = ROOT / "results"

# Preset BWF Broadcast Court Profiles (calibrated directly from 16:9 broadcast grids)
COURT_PRESETS: Dict[str, Dict] = {
    "hongkong_green": {
        "court_color": "green",
        "corners_uv": np.array(
            [[0.285, 0.490], [0.715, 0.490], [0.790, 0.945], [0.210, 0.945]],
            dtype=np.float32,
        ),
        "shuttle_affine": {"x_src": 0.500, "x_scale": 1.0, "x_dst": 0.500, "y_src": 0.350, "y_scale": 1.0, "y_dst": 0.350},
        "player_x_range": (0.15, 0.85),
        "play_x_range": (0.10, 0.90),
        "use_whiteness_channel": False,
        "mask_right_led": True,
        "hud_y_top": 96,
        "use_amateur_assign": False,
        "tracknet_thresh": 0.50,
    },
    "hangzhou_red": {
        "court_color": "red",
        # Far-court top baseline calibrated so P0 pos.y aligns with ShuttleSet's 0.155 +/- 0.075
        "corners_uv": np.array(
            [[0.380, 0.538], [0.812, 0.538], [0.982, 0.942], [0.210, 0.942]],
            dtype=np.float32,
        ),
        # Exact 2D camera affine mapping Hangzhou zoomed broadcast -> ShuttleSet camera space (model input only)
        "shuttle_affine": {
            "x_src": 0.615, "x_scale": 0.114 / 0.142, "x_dst": 0.478,
            "y_src": 0.382, "y_scale": 0.153 / 0.172, "y_dst": 0.332,
        },
        "player_x_range": (0.15, 0.985),
        "play_x_range": (0.04, 0.995),
        "use_whiteness_channel": True,
        "mask_right_led": False,
        "hud_y_top": 96,
        "use_amateur_assign": False,
        "tracknet_thresh": 0.50,
    },
    "amateur_gym": {
        "court_color": "none",
        # Low-angle 5-degree indoor gym camera (`real_match.mp4`): continuous single fixed camera
        "corners_uv": np.array(
            [[0.240, 0.500], [0.760, 0.500], [0.920, 0.880], [0.080, 0.880]],
            dtype=np.float32,
        ),
        "shuttle_affine": {"x_src": 0.500, "x_scale": 1.0, "x_dst": 0.500, "y_src": 0.350, "y_scale": 1.0, "y_dst": 0.350},
        "player_x_range": (0.14, 0.86),
        "play_x_range": (0.04, 0.96),
        "use_whiteness_channel": False,
        "mask_right_led": False,
        "hud_y_top": 14,
        "use_amateur_assign": True,
        "tracknet_thresh": 0.28,
    },
}


def shuttle_pixel_to_model(xy: np.ndarray, affine: Dict[str, float]) -> np.ndarray:
    """Map raw normalized pixel shuttle coordinates into ShuttleSet's camera coordinate frame."""
    out = xy.copy().astype(np.float32)
    out[..., 0] = np.clip((out[..., 0] - affine["x_src"]) * affine["x_scale"] + affine["x_dst"], 0.0, 1.0)
    out[..., 1] = np.clip((out[..., 1] - affine["y_src"]) * affine["y_scale"] + affine["y_dst"], 0.0, 1.0)
    return out


def shuttle_model_to_pixel(xy: np.ndarray, affine: Dict[str, float]) -> np.ndarray:
    """Inverse map Stage A predictions from ShuttleSet model space back to exact broadcast pixel UV."""
    out = xy.copy().astype(np.float32)
    out[..., 0] = np.clip((out[..., 0] - affine["x_dst"]) / max(affine["x_scale"], 1e-6) + affine["x_src"], 0.0, 1.0)
    out[..., 1] = np.clip((out[..., 1] - affine["y_dst"]) / max(affine["y_scale"], 1e-6) + affine["y_src"], 0.0, 1.0)
    return out


def normalize_bwf_player_joints(det: Optional[PoseDet], conf_th: float = 0.22) -> np.ndarray:
    """
    ShuttleSet hip-midpoint normalizer with anatomical head-keypoint completion for back-facing players.
    Fixes YOLO11n-Pose's 69%-81% nose/eye dropout on Bottom Player P1 (which otherwise leaves head points
    at hip level (0, 0), distorting upright strokes into false crouched Defensive Blocks / Lifts).
    """
    out = normalize_player_joints_hip_aligned(det, conf_th=conf_th)
    if det is None:
        return out
    kpts = det.keypoints
    if kpts[5, 2] >= conf_th and kpts[6, 2] >= conf_th:
        sh_mid = 0.5 * (out[5] + out[6])
        sh_w = max(abs(float(out[6, 0] - out[5, 0])), 0.09)
        torso_h = max(float(-sh_mid[1]), 0.16)
        if kpts[0, 2] < conf_th:
            out[0] = [sh_mid[0], sh_mid[1] - 0.42 * torso_h]
        if kpts[1, 2] < conf_th:
            out[1] = [sh_mid[0] - 0.12 * sh_w, sh_mid[1] - 0.48 * torso_h]
        if kpts[2, 2] < conf_th:
            out[2] = [sh_mid[0] + 0.12 * sh_w, sh_mid[1] - 0.48 * torso_h]
        if kpts[3, 2] < conf_th:
            out[3] = [sh_mid[0] - 0.28 * sh_w, sh_mid[1] - 0.42 * torso_h]
        if kpts[4, 2] < conf_th:
            out[4] = [sh_mid[0] + 0.28 * sh_w, sh_mid[1] - 0.42 * torso_h]
    return out

# Verified ShuttleSet flat-court normalized `pos` corners
_SHUTTLESET_POS_CORNERS = np.array(
    [
        [0.220, 0.010],  # Far-Left
        [0.780, 0.010],  # Far-Right
        [0.780, 0.920],  # Near-Right
        [0.220, 0.920],  # Near-Left
    ],
    dtype=np.float32,
)


def detect_court_preset_auto(frames_bgr: List[np.ndarray]) -> str:
    """Auto-detect crimson red BWF Finals court vs. emerald green BWF World Tour court."""
    idxs = np.linspace(0, len(frames_bgr) - 1, min(15, len(frames_bgr)), dtype=int)
    red_votes, green_votes = 0, 0
    for i in idxs:
        sm = cv2.resize(frames_bgr[i], (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        roi = hsv[94:162, 100:250]
        g_r = float(((roi[:, :, 0] >= 65) & (roi[:, :, 0] <= 105) & (roi[:, :, 1] >= 55) & (roi[:, :, 2] >= 55)).mean())
        r_r = float((((roi[:, :, 0] <= 12) | (roi[:, :, 0] >= 165)) & (roi[:, :, 1] >= 90) & (roi[:, :, 2] >= 90)).mean())
        if r_r > 0.45:
            red_votes += 1
        elif g_r > 0.45:
            green_votes += 1
    return "hangzhou_red" if red_votes > green_votes else "hongkong_green"


def project_foot_uv_to_shuttleset_pos(u: float, v: float, h_mat: np.ndarray) -> np.ndarray:
    pt = np.array([[[u, v]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, h_mat)[0, 0]
    return np.array([float(np.clip(out[0], 0.02, 0.98)), float(np.clip(out[1], -0.05, 1.02))], dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Full-Court Broadcast Scene-Cut Gate
# ---------------------------------------------------------------------------

def detect_full_court_mask(frames_bgr: List[np.ndarray], court_color: str = "green") -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Identify full-court BWF broadcast frames vs. close-up/replay cuts via court mat color ratio."""
    N = len(frames_bgr)
    if court_color == "none":
        return np.ones((N,), dtype=np.uint8), [(0, N)]
    raw = np.zeros((N,), dtype=np.uint8)
    for t, fr in enumerate(frames_bgr):
        sm = cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        roi = hsv[94:162, 100:250] if court_color == "red" else hsv[94:162, 90:230]
        if court_color == "red":
            mat_ratio = float((((roi[:, :, 0] <= 12) | (roi[:, :, 0] >= 165)) & (roi[:, :, 1] >= 90) & (roi[:, :, 2] >= 90)).mean())
        else:
            mat_ratio = float(((roi[:, :, 0] >= 65) & (roi[:, :, 0] <= 105) & (roi[:, :, 1] >= 55) & (roi[:, :, 2] >= 55)).mean())
        if mat_ratio > 0.50:
            raw[t] = 1

    # 3-frame smoothing + close-up guard (if full-court, top band isn't solid red mat)
    if court_color == "red":
        for t, fr in enumerate(frames_bgr):
            if raw[t] == 0:
                continue
            sm = cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
            top = hsv[10:68, 60:260]
            top_r = float((((top[:, :, 0] <= 12) | (top[:, :, 0] >= 165)) & (top[:, :, 1] >= 90) & (top[:, :, 2] >= 90)).mean())
            if top_r >= 0.25:
                raw[t] = 0

    # Smooth 5-frame morphological close/open so brief player occlusions don't split segments
    kernel = np.ones((5, 1), dtype=np.uint8)
    clean = cv2.morphologyEx(raw.reshape(-1, 1), cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel).reshape(-1)

    segments: List[Tuple[int, int]] = []
    t = 0
    while t < N:
        if clean[t] == 1:
            s0 = t
            while t < N and clean[t] == 1:
                t += 1
            if (t - s0) >= 18:
                segments.append((s0, t))
            else:
                clean[s0:t] = 0
        else:
            t += 1
    return clean, segments


# ---------------------------------------------------------------------------
# 2. Court-Polygon Singles Player Pose Extraction (Cached)
# ---------------------------------------------------------------------------

def assign_bwf_singles_players(
    dets: List[PoseDet],
    w: int,
    h: int,
    prev_centers: List[Optional[np.ndarray]],
    player_x_range: Tuple[float, float] = (0.15, 0.85),
) -> List[Optional[PoseDet]]:
    """
    Strictly select the 2 active singles players inside the BWF court area,
    eliminating the seated line judges (y_foot < 0.40), umpire (x < 0.14), and spectators.
    """
    x_lo, x_hi = player_x_range
    cands: List[PoseDet] = []
    for d in dets:
        cx = 0.5 * float(d.bbox[0] + d.bbox[2]) / w
        fy = float(d.bbox[3]) / h
        bh = float(d.bbox[3] - d.bbox[1]) / h
        if x_lo <= cx <= x_hi and 0.45 <= fy <= 0.995 and bh >= 0.085:
            cands.append(d)

    if not cands:
        return [None, None]
    if len(cands) == 1:
        d = cands[0]
        fy = float(d.bbox[3]) / h
        if fy <= 0.65:
            return [d, None]
        if fy >= 0.72:
            return [None, d]
        if prev_centers[0] is not None and prev_centers[1] is not None:
            c = np.array([0.5 * float(d.bbox[0] + d.bbox[2]) / w, fy])
            return [d, None] if np.linalg.norm(c - prev_centers[0]) < np.linalg.norm(c - prev_centers[1]) else [None, d]
        return [None, d]

    best_pair, best_sc = None, -1e9
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            pt, pb = (a, b) if a.bbox[3] <= b.bbox[3] else (b, a)
            fy_t, fy_b = float(pt.bbox[3]) / h, float(pb.bbox[3]) / h
            sep_y = fy_b - fy_t
            if sep_y < 0.06:
                continue
            sc = pt.score + pb.score + 2.2 * sep_y
            # Strong prior: Top player stands behind net (fy <= 0.71), Bottom player in front (fy >= 0.62)
            if fy_t <= 0.71 and fy_b >= 0.62:
                sc += 0.9
            if (pt.bbox[3] - pt.bbox[1]) <= (pb.bbox[3] - pb.bbox[1]) * 1.05:
                sc += 0.25
            if prev_centers[0] is not None:
                c0 = np.array([0.5 * float(pt.bbox[0] + pt.bbox[2]) / w, fy_t])
                sc -= 1.2 * float(np.linalg.norm(c0 - prev_centers[0]))
            if prev_centers[1] is not None:
                c1 = np.array([0.5 * float(pb.bbox[0] + pb.bbox[2]) / w, fy_b])
                sc -= 1.2 * float(np.linalg.norm(c1 - prev_centers[1]))
            if sc > best_sc:
                best_sc, best_pair = sc, [pt, pb]
    return best_pair if best_pair is not None else [None, None]


def load_or_extract_bwf_poses(
    frames_bgr: List[np.ndarray],
    court_mask: np.ndarray,
    segments: List[Tuple[int, int]],
    pose_onnx: Path,
    assist_onnx: Path,
    cache_path: Path,
    h_mat: np.ndarray,
    player_x_range: Tuple[float, float] = (0.15, 0.85),
    use_amateur_assign: bool = False,
) -> Tuple[List[List[Optional[PoseDet]]], np.ndarray, np.ndarray, np.ndarray, int]:
    N = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    slots_all: List[List[Optional[PoseDet]]] = [[None, None] for _ in range(N)]

    loaded_cache = False
    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        if int(c["n_frames"]) == N:
            bboxes_arr, kpts_arr, scores_arr, present_arr = c["bboxes"], c["kpts"], c["scores"], c["present"]
            for t in range(N):
                for p in range(2):
                    if present_arr[t, p] and court_mask[t]:
                        slots_all[t][p] = PoseDet(bbox=bboxes_arr[t, p], score=float(scores_arr[t, p]), keypoints=kpts_arr[t, p])
            loaded_cache = True
            print(f"  Loaded cached BWF poses from {cache_path.name} ({N} frames).")

    if not loaded_cache:
        runner = OnnxPoseWithAssist(pose_onnx, assist_onnx, conf_thresh=0.18)
        bboxes_arr = np.zeros((N, 2, 4), dtype=np.float32)
        kpts_arr = np.zeros((N, 2, 17, 3), dtype=np.float32)
        scores_arr = np.zeros((N, 2), dtype=np.float32)
        present_arr = np.zeros((N, 2), dtype=np.uint8)

        total_court = int(court_mask.sum())
        done_court = 0
        t0 = time.perf_counter()

        for seg_s, seg_e in segments:
            prev_centers: List[Optional[np.ndarray]] = [None, None]
            last_top_bbox: Optional[np.ndarray] = None
            for t in range(seg_s, seg_e):
                dets = runner._run_sess(frames_bgr[t], runner.main_sess, runner.main_in, 480, 0.18)
                slots = (
                    assign_two_players(dets, w, h, prev_centers)
                    if use_amateur_assign
                    else assign_bwf_singles_players(dets, w, h, prev_centers, player_x_range=player_x_range)
                )
                # Only invoke 320px far-court assist if Top player P0 was missed by 480px full-frame!
                if slots[0] is None:
                    dets_a = runner.detect_with_far_court_assist(frames_bgr[t], last_top_bbox)
                    slots = (
                        assign_two_players(dets_a, w, h, prev_centers)
                        if use_amateur_assign
                        else assign_bwf_singles_players(dets_a, w, h, prev_centers, player_x_range=player_x_range)
                    )

                slots_all[t] = slots
                if slots[0] is not None:
                    last_top_bbox = slots[0].bbox.copy()
                for p in range(2):
                    if slots[p] is not None:
                        bboxes_arr[t, p] = slots[p].bbox
                        kpts_arr[t, p] = slots[p].keypoints
                        scores_arr[t, p] = slots[p].score
                        present_arr[t, p] = 1
                        prev_centers[p] = np.array(
                            [0.5 * float(slots[p].bbox[0] + slots[p].bbox[2]) / w, float(slots[p].bbox[3]) / h],
                            dtype=np.float32,
                        )
                done_court += 1
                if done_court % 400 == 0 or done_court == total_court:
                    el = time.perf_counter() - t0
                    fps_p = done_court / max(el, 1e-6)
                    print(f"  BWF Pose progress: {done_court}/{total_court} court frames ({el:.1f}s, {fps_p:.1f} fps)")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, n_frames=np.int32(N), bboxes=bboxes_arr, kpts=kpts_arr, scores=scores_arr, present=present_arr)

    # Convert to ShuttleSet hip-aligned joints + exact homography-projected flat-court `pos`
    joints_seq = np.zeros((N, 2, 17, 2), dtype=np.float32)
    pos_seq = np.zeros((N, 2, 2), dtype=np.float32)
    pos_vis_seq = np.zeros((N, 2), dtype=np.uint8)
    for t in range(N):
        if not court_mask[t]:
            continue
        for p in range(2):
            det = slots_all[t][p]
            if det is not None:
                joints_seq[t, p] = normalize_bwf_player_joints(det)
                foot_u = 0.5 * float(det.bbox[0] + det.bbox[2]) / w
                foot_v = float(det.bbox[3]) / h
                pos_seq[t, p] = project_foot_uv_to_shuttleset_pos(foot_u, foot_v, h_mat)
                pos_vis_seq[t, p] = 1

    # Bridge short pose occlusion gaps <= 6 frames strictly within each full-court segment
    filled = 0
    for seg_s, seg_e in segments:
        for p in range(2):
            vis_idx = np.flatnonzero(pos_vis_seq[seg_s:seg_e, p] > 0) + seg_s
            for k in range(len(vis_idx) - 1):
                t0_i, t1_i = int(vis_idx[k]), int(vis_idx[k + 1])
                if 1 <= (t1_i - t0_i - 1) <= 6:
                    d0, d1 = slots_all[t0_i][p], slots_all[t1_i][p]
                    for t in range(t0_i + 1, t1_i):
                        a = (t - t0_i) / float(t1_i - t0_i)
                        joints_seq[t, p] = (1.0 - a) * joints_seq[t0_i, p] + a * joints_seq[t1_i, p]
                        pos_seq[t, p] = (1.0 - a) * pos_seq[t0_i, p] + a * pos_seq[t1_i, p]
                        pos_vis_seq[t, p] = 1
                        if d0 is not None and d1 is not None:
                            slots_all[t][p] = PoseDet(
                                bbox=((1.0 - a) * d0.bbox + a * d1.bbox).astype(np.float32),
                                score=0.5 * (d0.score + d1.score),
                                keypoints=((1.0 - a) * d0.keypoints + a * d1.keypoints).astype(np.float32),
                            )
                        filled += 1
    return slots_all, joints_seq, pos_seq, pos_vis_seq, filled


# ---------------------------------------------------------------------------
# 3. High-Contrast BWF White-Shuttle Tracker + v6 Physics Guards
# ---------------------------------------------------------------------------

def track_bwf_shuttle_segment(
    frames_bgr: List[np.ndarray],
    slots_all: List[List[Optional[PoseDet]]],
    seg_s: int,
    seg_e: int,
    w: int,
    h: int,
    preset_cfg: Dict,
    fps: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int | float]]:
    """
    Studio-lighting BWF white-shuttle tracker on one contiguous full-court segment `[seg_s, seg_e)`:
      - On crimson red courts (`use_whiteness_channel=True`), uses achromatic whiteness `min(B, G, R)`
        so the saturated red mat drops to ~70 while white shuttles pop at ~235 (+165 SNR jump!).
      - Low-saturation white gate rejects colorful jerseys/advertisements.
      - Masks static scoreboards + padded player bboxes + excludes swinging rackets from streak Channel B.
      - Gravity-parabolic linker + Hampel teleport filter + explicit State 3 (`OUT_OF_VIEW`).
    """
    M = seg_e - seg_s
    use_white = bool(preset_cfg.get("use_whiteness_channel", False))
    if use_white:
        luma_list = [np.minimum(np.minimum(frames_bgr[t][:, :, 0], frames_bgr[t][:, :, 1]), frames_bgr[t][:, :, 2]) for t in range(seg_s, seg_e)]
    else:
        luma_list = [cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2GRAY) for t in range(seg_s, seg_e)]
    sats = [cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2HSV)[:, :, 1] for t in range(seg_s, seg_e)]

    sample_idx = np.linspace(0, M - 1, min(35, M), dtype=int)
    bg_luma = np.median(np.stack([luma_list[i] for i in sample_idx], axis=0), axis=0).astype(np.float32)

    px_lo, px_hi = preset_cfg.get("play_x_range", (0.10, 0.90))
    static_mask = np.zeros((h, w), dtype=np.uint8)
    static_mask[int(0.01 * h) : int(0.96 * h), int(px_lo * w) : int(px_hi * w)] = 255
    static_mask[0 : int(0.15 * h), 0 : int(0.23 * w)] = 0                  # Top-left TV scorebug
    if preset_cfg.get("mask_right_led", True):
        static_mask[int(0.26 * h) : int(0.46 * h), int(0.84 * w) : w] = 0  # Right LED scorebug

    g_grav = 0.0020 if fps >= 28.0 else 0.0024
    frame_cands: List[List[Tuple[float, float, float, bool, bool, float]]] = [[] for _ in range(M)]
    held_p0: Optional[np.ndarray] = None
    p0_age = 99
    dot_total = 0
    streak_total = 0

    for i in range(1, M - 1):
        t_glob = seg_s + i
        if slots_all[t_glob][0] is not None:
            held_p0 = slots_all[t_glob][0].bbox
            p0_age = 0
        else:
            p0_age += 1

        g_cur = luma_list[i].astype(np.float32)
        d1 = np.abs(g_cur - luma_list[i - 1].astype(np.float32))
        d2 = np.abs(luma_list[i + 1].astype(np.float32) - g_cur)
        fg_3d = np.minimum(d1, d2)
        pos_bg = np.maximum(0.0, g_cur - bg_luma)

        # White shuttle must be brighter than background and low-saturation (unless clipped bright white)
        white_ok = (pos_bg >= 10.0) & ((sats[i] <= 115) | (g_cur >= 190.0))
        resp_f = np.where(white_ok, 0.58 * fg_3d + 0.42 * np.minimum(pos_bg, fg_3d * 2.5), 0.0)
        resp = np.clip(resp_f, 0, 255).astype(np.uint8)

        mask = static_mask.copy()
        draw_limb_tight_body_mask(mask, slots_all[t_glob], held_p0 if p0_age <= 12 else None)
        resp_m = cv2.bitwise_and(resp, mask)
        caps = get_racket_capsules(slots_all[t_glob], w, h)

        # Channel A: Compact white shuttle dots
        _, bw_dot = cv2.threshold(resp_m, 12, 255, cv2.THRESH_BINARY)
        bw_dot = cv2.morphologyEx(bw_dot, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(bw_dot, connectivity=8)
        dot_cands: List[Tuple[float, float, float, bool, bool, float]] = []
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw_c, bh_c = int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < 4 or area > 240 or (max(bw_c, bh_c) / max(1, min(bw_c, bh_c))) > 4.0:
                continue
            x0, y0 = int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP])
            strength = float(resp_m[y0 : y0 + bh_c, x0 : x0 + bw_c].mean())
            cx, cy = float(cents[lbl, 0]) / w, float(cents[lbl, 1]) / h
            in_rk = is_in_racket_zone(cx, cy, caps, w, h)
            dot_cands.append((cx, cy, strength, in_rk, False, 0.0))
            dot_total += 1
        dot_cands.sort(key=lambda c: c[2], reverse=True)
        dot_cands = dot_cands[:8]

        # Channel B: High-speed elongated smash streaks (strictly outside swinging-racket capsule!)
        _, bw_str = cv2.threshold(resp_m, 9, 255, cv2.THRESH_BINARY)
        n_s, labels_s, stats_s, cents_s = cv2.connectedComponentsWithStats(bw_str, connectivity=8)
        str_cands: List[Tuple[float, float, float, bool, bool, float]] = []
        for lbl in range(1, n_s):
            area = int(stats_s[lbl, cv2.CC_STAT_AREA])
            bw_c, bh_c = int(stats_s[lbl, cv2.CC_STAT_WIDTH]), int(stats_s[lbl, cv2.CC_STAT_HEIGHT])
            long_s, short_s = max(bw_c, bh_c), max(1, min(bw_c, bh_c))
            aspect = long_s / float(short_s)
            if area < 10 or area > 400 or long_s < 10 or aspect < 2.2 or aspect > 11.0:
                continue
            x0, y0 = int(stats_s[lbl, cv2.CC_STAT_LEFT]), int(stats_s[lbl, cv2.CC_STAT_TOP])
            cx, cy = float(cents_s[lbl, 0]) / w, float(cents_s[lbl, 1]) / h
            if any(abs(cx - d[0]) * w < 12 and abs(cy - d[1]) * h < 12 for d in dot_cands):
                continue
            if is_in_racket_zone(cx, cy, caps, w, h):
                continue
            patch = (labels_s[y0 : y0 + bh_c, x0 : x0 + bw_c] == lbl).astype(np.uint8)
            theta = _blob_orientation(patch)
            strength = float(resp_m[y0 : y0 + bh_c, x0 : x0 + bw_c][patch > 0].mean())
            str_cands.append((cx, cy, strength, False, True, theta))
            streak_total += 1
        str_cands.sort(key=lambda c: c[2], reverse=True)
        frame_cands[i] = dot_cands + str_cands[:3]

    # Gravity-Parabolic Ballistic Linker (g_y = +0.0024 at 25 FPS)
    active_tracks: List[List[Tuple[int, float, float, bool, float, bool, float]]] = []
    finished_tracks: List[List[Tuple[int, float, float, bool, float, bool, float]]] = []

    for i in range(1, M - 1):
        still = []
        for tr in active_tracks:
            (still if i - tr[-1][0] <= 3 else finished_tracks).append(tr)
        active_tracks = still

        cands_t = frame_cands[i]
        used = [False] * len(cands_t)
        for ti in sorted(range(len(active_tracks)), key=lambda idx: len(active_tracks[idx]), reverse=True):
            tr = active_tracks[ti]
            tl, xl, yl, _, _, last_str, last_th = tr[-1]
            dt = i - tl
            if dt <= 0 or dt > 3:
                continue
            if len(tr) >= 2:
                tp, xp, yp, _, _, _, _ = tr[-2]
                dtp = max(1, tl - tp)
                vx, vy = (xl - xp) / dtp, (yl - yp) / dtp
                px, py = xl + vx * dt, yl + vy * dt + g_grav * (dt * dt)
                cur_spd = float(np.hypot(vx, vy))
                max_err = min(0.11, max(0.032 + 0.022 * dt, 0.38 * cur_spd * dt + 0.025))
            else:
                px, py, vx, vy = xl, yl, 0.0, 0.0
                max_err = (0.16 if last_str else 0.11) * dt + 0.015

            best_ci, best_d = -1, 1e9
            for ci, (cx, cy, _st, _rk, is_str, th_str) in enumerate(cands_t):
                if used[ci]:
                    continue
                dx_n, dy_n = (cx - xl) / dt, (cy - yl) / dt
                spd = float(np.hypot(dx_n, dy_n))
                if spd < 0.0022 or spd > 0.215:
                    continue
                eff_max = max(max_err, 0.16 * dt + 0.015) if (len(tr) == 1 and is_str) else max_err
                err = float(np.hypot(cx - px, cy - py))
                if err > eff_max:
                    continue
                vel_ang = float(np.arctan2(dy_n * h, dx_n * w))
                if spd > 0.075:
                    if is_str and abs(float(np.cos(th_str - vel_ang))) < 0.68:
                        continue
                    if last_str and abs(float(np.cos(last_th - vel_ang))) < 0.68:
                        continue
                if len(tr) >= 2:
                    v1 = np.array([vx, vy], dtype=np.float32)
                    v2 = np.array([dx_n, dy_n], dtype=np.float32)
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 > 0.008 and n2 > 0.008 and float(np.dot(v1, v2) / (n1 * n2)) < 0.45:
                        continue
                if err < best_d:
                    best_d, best_ci = err, ci
            if best_ci >= 0:
                cx, cy, st, rk, is_str, th_str = cands_t[best_ci]
                tr.append((i, cx, cy, rk, st, is_str, th_str))
                used[best_ci] = True

        for ci, (cx, cy, st, rk, is_str, th_str) in enumerate(cands_t):
            if not used[ci] and not rk:
                active_tracks.append([(i, cx, cy, rk, st, is_str, th_str)])
    finished_tracks.extend(active_tracks)

    # Parabolic Acceptance Gate
    accepted = []
    for tr in finished_tracks:
        if len(tr) < 3:
            continue
        ts = np.array([p[0] for p in tr], dtype=np.float64)
        xs = np.array([p[1] for p in tr], dtype=np.float64)
        ys = np.array([p[2] for p in tr], dtype=np.float64)
        rks = np.array([p[3] for p in tr], dtype=bool)
        span = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        mean_spd = float((np.hypot(np.diff(xs), np.diff(ys)) / np.maximum(np.diff(ts), 1.0)).mean())
        free_ratio = float(1.0 - rks.mean())
        t_rel = ts - ts[0]
        deg = 2 if len(tr) >= 5 else 1
        rms = float(np.sqrt(np.mean((xs - np.polyval(np.polyfit(t_rel, xs, deg), t_rel)) ** 2 + (ys - np.polyval(np.polyfit(t_rel, ys, deg), t_rel)) ** 2)))
        is_fast = (len(tr) >= 3 and mean_spd >= 0.065 and span >= 0.13 and rms <= 0.024 and free_ratio >= 0.55)
        is_norm = (len(tr) >= 4 and span >= 0.065 and rms <= 0.026 and free_ratio >= 0.60)
        if not (is_fast or is_norm):
            continue
        accepted.append((len(tr) * span / (rms + 0.005), mean_spd, tr))

    accepted.sort(key=lambda item: item[0], reverse=True)
    s_xy = np.zeros((M, 2), dtype=np.float32)
    s_vis = np.zeros((M,), dtype=np.uint8)
    s_state = np.zeros((M,), dtype=np.uint8)
    oov_xy = np.zeros((M, 2), dtype=np.float32)

    for _sc, tr_spd, tr in accepted:
        conflict = False
        vel_allow = min(0.14, max(0.055, 1.20 * tr_spd))
        for (i_t, cx, cy, _rk, _st, _is, _th) in tr:
            t_lo, t_hi = max(0, i_t - 4), min(M, i_t + 5)
            for nb in (np.flatnonzero(s_vis[t_lo:t_hi] > 0) + t_lo):
                if float(np.hypot(cx - s_xy[nb, 0], cy - s_xy[nb, 1])) > (vel_allow * abs(int(nb - i_t)) + 0.075):
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            continue
        for (i_t, cx, cy, _rk, _st, _is, _th) in tr:
            if s_vis[i_t] == 0:
                s_xy[i_t] = [cx, cy]
                s_vis[i_t] = 1
                s_state[i_t] = 1

    # Hampel 3-point teleport spike removal
    fl_all = np.flatnonzero(s_state == 1)
    spikes_removed = 0
    for k in range(1, len(fl_all) - 1):
        tp, tc, tn = int(fl_all[k - 1]), int(fl_all[k]), int(fl_all[k + 1])
        if (tc - tp) <= 4 and (tn - tc) <= 4:
            if (
                float(np.linalg.norm(s_xy[tc] - s_xy[tp])) > 0.14
                and float(np.linalg.norm(s_xy[tc] - s_xy[tn])) > 0.14
                and float(np.linalg.norm(s_xy[tn] - s_xy[tp])) < 0.12
            ):
                s_xy[tc] = 0.0
                s_vis[tc] = 0
                s_state[tc] = 0
                spikes_removed += 1

    # Explicit State 3 (OUT_OF_VIEW) ceiling & side-border exit guard
    fl_clean = np.flatnonzero(s_state == 1)
    oov_frames = 0
    for k in range(len(fl_clean) - 1):
        t_out, t_in = int(fl_clean[k]), int(fl_clean[k + 1])
        gap = t_in - t_out - 1
        if gap < 2 or gap > 40:
            continue
        vx_out, vy_out, vx_in, vy_in = 0.0, 0.0, 0.0, 0.0
        if k >= 1 and (t_out - int(fl_clean[k - 1])) <= 3:
            dt_o = float(t_out - int(fl_clean[k - 1]))
            vx_out = float(s_xy[t_out, 0] - s_xy[int(fl_clean[k - 1]), 0]) / dt_o
            vy_out = float(s_xy[t_out, 1] - s_xy[int(fl_clean[k - 1]), 1]) / dt_o
        if (k + 2) < len(fl_clean) and (int(fl_clean[k + 2]) - t_in) <= 3:
            dt_i = float(int(fl_clean[k + 2]) - t_in)
            vx_in = float(s_xy[int(fl_clean[k + 2]), 0] - s_xy[t_in, 0]) / dt_i
            vy_in = float(s_xy[int(fl_clean[k + 2]), 1] - s_xy[t_in, 1]) / dt_i
        p_out, p_in = s_xy[t_out], s_xy[t_in]
        exits_top = (p_out[1] < 0.14 and vy_out < -0.006)
        enters_top = (p_in[1] < 0.14 and vy_in > 0.006)
        exits_side = (p_out[0] < 0.14 and vx_out < -0.008) or (p_out[0] > 0.86 and vx_out > 0.008)
        both_high = (p_out[1] < 0.15 and p_in[1] < 0.15 and gap >= 4)
        if exits_top or enters_top or exits_side or both_high:
            ax = float(np.clip(0.5 * (p_out[0] + p_in[0]), 0.12, 0.88))
            ay = 0.03 if (exits_top or enters_top or both_high) else float(np.clip(p_out[1], 0.05, 0.75))
            for tg in range(t_out + 1, t_in):
                s_state[tg] = 3
                oov_xy[tg] = [ax, ay]
                oov_frames += 1

    # Peak speed measurement
    peak_px = 0.0
    for k in range(len(fl_clean) - 1):
        t0_f, t1_f = int(fl_clean[k]), int(fl_clean[k + 1])
        dt_f = t1_f - t0_f
        if 1 <= dt_f <= 2:
            spd_px = float(np.hypot((s_xy[t1_f, 0] - s_xy[t0_f, 0]) * w, (s_xy[t1_f, 1] - s_xy[t0_f, 1]) * h)) / dt_f
            if spd_px > peak_px:
                peak_px = spd_px

    stats_d = {
        "dots": dot_total,
        "streaks": streak_total,
        "tracklets": len(accepted),
        "in_flight": int((s_state == 1).sum()),
        "spikes_removed": spikes_removed,
        "out_of_view": oov_frames,
        "peak_px_per_frame": round(peak_px, 1),
    }
    return s_xy, s_vis, s_state, oov_xy, stats_d


# ---------------------------------------------------------------------------
# 3B. Public Pretrained TrackNetV3 (ONNXRuntime CPU, Cached) + Physics Guards
# ---------------------------------------------------------------------------

def _ensure_tracknetv3_onnx(onnx_path: Path, pt_path: Path) -> Path:
    """Export pretrained TrackNetV3 (qaz812345/TrackNetV3) PyTorch checkpoint to ONNX once."""
    if onnx_path.exists():
        return onnx_path
    assert pt_path.exists(), (
        f"TrackNetV3 weights not found at {pt_path}. "
        "Clone https://github.com/qaz812345/TrackNetV3 into third_party/TrackNetV3 and place TrackNet_best.pt in ckpts/."
    )
    tn_dir = pt_path.parent.parent
    if str(tn_dir) not in sys.path:
        sys.path.insert(0, str(tn_dir))
    from model import TrackNet  # type: ignore

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    seq_len = int(ckpt["param_dict"]["seq_len"])
    bg_mode = str(ckpt["param_dict"]["bg_mode"])
    in_dim = (seq_len + 1) * 3 if bg_mode == "concat" else seq_len * 3
    model = TrackNet(in_dim=in_dim, out_dim=seq_len).eval()
    model.load_state_dict(ckpt["model"])
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, in_dim, 288, 512, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["heatmaps"],
        dynamo=False,
    )
    return onnx_path


def _heatmap_to_norm_xy(hm_2d: np.ndarray, thresh: float = 0.20) -> Tuple[float, float, int, float]:
    """Extract normalized [0, 1] shuttlecock center from a 288x512 TrackNetV3 sigmoid heatmap."""
    peak_val = float(hm_2d.max())
    if peak_val < thresh:
        return 0.0, 0.0, 0, peak_val
    # Keep contour tight around the peak even at low thresholds (e.g. 0.25-0.45 on bright amateur gym walls)
    eff_th = max(thresh, 0.55 * peak_val)
    bw = (hm_2d >= eff_th).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 0.0, 0, peak_val
    best_rect = max((cv2.boundingRect(c) for c in cnts), key=lambda r: r[2] * r[3])
    rx, ry, rw, rh = best_rect
    cx = (rx + 0.5 * rw) / float(hm_2d.shape[1])
    cy = (ry + 0.5 * rh) / float(hm_2d.shape[0])
    return float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0)), 1, peak_val


def load_or_run_tracknetv3(
    frames_bgr: List[np.ndarray],
    segments: List[Tuple[int, int]],
    w: int,
    h: int,
    cache_path: Path,
    onnx_path: Path,
    pt_path: Path,
    csv_path: Optional[Path] = None,
    tracknet_thresh: float = 0.50,
    mask_scorebug: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int | float]]:
    """
    Run public pretrained TrackNetV3 (8-frame RGB + per-segment median background) via ONNXRuntime CPU
    on full-court segments only, caching raw detections to disk, then applying Hampel spike filtering
    and explicit State 3 OUT_OF_VIEW ceiling/side exit guards.
    """
    N = len(frames_bgr)
    tn_w, tn_h, seq_len = 512, 288, 8
    raw_xy = np.zeros((N, 2), dtype=np.float32)
    raw_vis = np.zeros((N,), dtype=np.uint8)
    raw_conf = np.zeros((N,), dtype=np.float32)

    loaded = False
    if csv_path is not None and csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fi = int(float(row.get("Frame", row.get("frame", -1))))
                vi = int(float(row.get("Visibility", row.get("visibility", 0))))
                xv = float(row.get("X", row.get("x", 0.0)))
                yv = float(row.get("Y", row.get("y", 0.0)))
                if 0 <= fi < N and vi > 0 and (xv > 0.0 or yv > 0.0):
                    raw_xy[fi, 0] = np.clip(xv / float(w) if xv > 1.5 else xv, 0.0, 1.0)
                    raw_xy[fi, 1] = np.clip(yv / float(h) if yv > 1.5 else yv, 0.0, 1.0)
                    raw_vis[fi] = 1
                    raw_conf[fi] = 1.0
        loaded = True
        print(f"  Loaded TrackNetV3 CSV detections from {csv_path.name} ({int(raw_vis.sum())}/{N} frames).")
    elif cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        if int(c["n_frames"]) == N:
            raw_xy = c["raw_xy"].astype(np.float32)
            raw_vis = c["raw_vis"].astype(np.uint8)
            raw_conf = c["raw_conf"].astype(np.float32)
            loaded = True
            print(f"  Loaded cached TrackNetV3 detections from {cache_path.name} ({int(raw_vis.sum())}/{N} frames).")

    if not loaded:
        onnx_ready = _ensure_tracknetv3_onnx(onnx_path, pt_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, os.cpu_count() or 4)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_ready), sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        total_chunks = sum((seg_e - seg_s + seq_len - 1) // seq_len for seg_s, seg_e in segments)
        done_chunks = 0
        t0 = time.perf_counter()
        print(
            f"  Running pretrained TrackNetV3 (ONNXRuntime CPU, {so.intra_op_num_threads} threads) "
            f"on {total_chunks} x 8-frame full-court chunks..."
        )

        for seg_s, seg_e in segments:
            M = seg_e - seg_s
            # Per-segment RGB median background at 512x288 (clean court, zero replay contamination)
            med_idx = np.linspace(seg_s, seg_e - 1, min(45, M), dtype=int)
            med_stack = np.stack(
                [cv2.cvtColor(cv2.resize(frames_bgr[i], (tn_w, tn_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in med_idx],
                axis=0,
            )
            med_chw = np.moveaxis(np.median(med_stack, axis=0).astype(np.float32), -1, 0) / 255.0  # (3, 288, 512)

            inp = np.empty((1, (seq_len + 1) * 3, tn_h, tn_w), dtype=np.float32)
            inp[0, 0:3] = med_chw

            for rel_s in range(0, M, seq_len):
                valid_len = min(seq_len, M - rel_s)
                for k in range(seq_len):
                    fr_idx = seg_s + rel_s + min(k, valid_len - 1)
                    rgb = cv2.cvtColor(cv2.resize(frames_bgr[fr_idx], (tn_w, tn_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    inp[0, 3 + 3 * k : 3 + 3 * (k + 1)] = np.moveaxis(rgb.astype(np.float32), -1, 0) / 255.0

                hms = sess.run(None, {in_name: inp})[0][0]  # (8, 288, 512)
                for k in range(valid_len):
                    # Cache peaks down to 0.20 so future threshold tweaks run instantly from cache!
                    cx, cy, vis_k, conf_k = _heatmap_to_norm_xy(hms[k], thresh=min(0.20, tracknet_thresh))
                    g_t = seg_s + rel_s + k
                    raw_xy[g_t] = [cx, cy]
                    raw_vis[g_t] = 1 if (vis_k > 0 and conf_k >= tracknet_thresh) else 0
                    raw_conf[g_t] = conf_k

                done_chunks += 1
                if done_chunks % 30 == 0 or done_chunks == total_chunks:
                    el = time.perf_counter() - t0
                    rate = done_chunks / max(el, 1e-6)
                    eta = (total_chunks - done_chunks) / max(rate, 1e-6)
                    print(
                        f"  TrackNetV3 progress: {done_chunks}/{total_chunks} chunks "
                        f"({el:.1f}s elapsed, ETA {eta:.0f}s, dets@>={tracknet_thresh:.2f}={int(raw_vis.sum())})"
                    )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, n_frames=np.int32(N), raw_xy=raw_xy, raw_vis=raw_vis, raw_conf=raw_conf)

    # Apply requested tracknet_thresh uniformly (works both freshly run and loaded from cache!)
    raw_vis = ((raw_conf >= tracknet_thresh) & ((raw_xy[:, 0] > 0.0) | (raw_xy[:, 1] > 0.0))).astype(np.uint8)
    raw_xy[raw_vis == 0] = 0.0

    # Apply light per-segment Hampel teleport-spike removal + explicit State 3 OUT_OF_VIEW guard
    s_xy = np.zeros((N, 2), dtype=np.float32)
    s_vis = np.zeros((N,), dtype=np.uint8)
    s_state = np.zeros((N,), dtype=np.uint8)
    oov_xy = np.zeros((N, 2), dtype=np.float32)
    spikes_removed = 0
    oov_frames = 0
    peak_px = 0.0

    for seg_s, seg_e in segments:
        seg_xy = raw_xy[seg_s:seg_e].copy()
        seg_vis = raw_vis[seg_s:seg_e].copy()
        # Reject detections stuck inside top-left broadcast scorebug (BWF broadcasts only)
        if mask_scorebug:
            in_bug = (seg_vis > 0) & (seg_xy[:, 0] < 0.22) & (seg_xy[:, 1] < 0.14)
            seg_xy[in_bug] = 0.0
            seg_vis[in_bug] = 0
        seg_state = seg_vis.copy()
        seg_oov = np.zeros_like(seg_xy)

        # Hampel 3-point teleport spike removal (isolated 1-frame misfires)
        fl = np.flatnonzero(seg_state == 1)
        for k in range(1, len(fl) - 1):
            tp, tc, tn = int(fl[k - 1]), int(fl[k]), int(fl[k + 1])
            if (tc - tp) <= 4 and (tn - tc) <= 4:
                if (
                    float(np.linalg.norm(seg_xy[tc] - seg_xy[tp])) > 0.16
                    and float(np.linalg.norm(seg_xy[tc] - seg_xy[tn])) > 0.16
                    and float(np.linalg.norm(seg_xy[tn] - seg_xy[tp])) < 0.14
                ):
                    seg_xy[tc] = 0.0
                    seg_vis[tc] = 0
                    seg_state[tc] = 0
                    spikes_removed += 1

        # Also remove isolated singletons (>5 frames from any neighbor)
        fl2 = np.flatnonzero(seg_state == 1)
        for k in range(len(fl2)):
            tc = int(fl2[k])
            d_prev = (tc - int(fl2[k - 1])) if k > 0 else 99
            d_next = (int(fl2[k + 1]) - tc) if (k + 1) < len(fl2) else 99
            if d_prev > 6 and d_next > 6:
                seg_xy[tc] = 0.0
                seg_vis[tc] = 0
                seg_state[tc] = 0
                spikes_removed += 1

        # Explicit State 3 (OUT_OF_VIEW) ceiling & side-border exit guard
        fl_clean = np.flatnonzero(seg_state == 1)
        for k in range(len(fl_clean) - 1):
            t_out, t_in = int(fl_clean[k]), int(fl_clean[k + 1])
            gap = t_in - t_out - 1
            if gap < 2 or gap > 45:
                continue
            vx_out, vy_out, vx_in, vy_in = 0.0, 0.0, 0.0, 0.0
            if k >= 1 and (t_out - int(fl_clean[k - 1])) <= 3:
                dt_o = float(t_out - int(fl_clean[k - 1]))
                vx_out = float(seg_xy[t_out, 0] - seg_xy[int(fl_clean[k - 1]), 0]) / dt_o
                vy_out = float(seg_xy[t_out, 1] - seg_xy[int(fl_clean[k - 1]), 1]) / dt_o
            if (k + 2) < len(fl_clean) and (int(fl_clean[k + 2]) - t_in) <= 3:
                dt_i = float(int(fl_clean[k + 2]) - t_in)
                vx_in = float(seg_xy[int(fl_clean[k + 2]), 0] - seg_xy[t_in, 0]) / dt_i
                vy_in = float(seg_xy[int(fl_clean[k + 2]), 1] - seg_xy[t_in, 1]) / dt_i
            p_out, p_in = seg_xy[t_out], seg_xy[t_in]
            exits_top = (p_out[1] < 0.12 and vy_out < -0.005)
            enters_top = (p_in[1] < 0.12 and vy_in > 0.005)
            exits_side = (p_out[0] < 0.06 and vx_out < -0.008) or (p_out[0] > 0.94 and vx_out > 0.008)
            both_high = (p_out[1] < 0.12 and p_in[1] < 0.12 and gap >= 4)
            if exits_top or enters_top or exits_side or both_high:
                ax = float(np.clip(0.5 * (p_out[0] + p_in[0]), 0.12, 0.88))
                ay = 0.03 if (exits_top or enters_top or both_high) else float(np.clip(p_out[1], 0.05, 0.75))
                for tg in range(t_out + 1, t_in):
                    seg_state[tg] = 3
                    seg_oov[tg] = [ax, ay]
                    oov_frames += 1

        # Peak speed measurement
        for k in range(len(fl_clean) - 1):
            t0_f, t1_f = int(fl_clean[k]), int(fl_clean[k + 1])
            dt_f = t1_f - t0_f
            if 1 <= dt_f <= 2:
                spd_px = float(np.hypot((seg_xy[t1_f, 0] - seg_xy[t0_f, 0]) * w, (seg_xy[t1_f, 1] - seg_xy[t0_f, 1]) * h)) / dt_f
                if spd_px <= 160.0 and spd_px > peak_px:
                    peak_px = spd_px

        s_xy[seg_s:seg_e] = seg_xy
        s_vis[seg_s:seg_e] = seg_vis
        s_state[seg_s:seg_e] = seg_state
        oov_xy[seg_s:seg_e] = seg_oov

    stats_d = {
        "dots": int((s_state == 1).sum()),
        "streaks": 0,
        "tracklets": len(segments),
        "in_flight": int((s_state == 1).sum()),
        "spikes_removed": spikes_removed,
        "out_of_view": oov_frames,
        "peak_px_per_frame": round(peak_px, 1),
    }
    return s_xy, s_vis, s_state, oov_xy, stats_d


def bridge_bwf_segment_stage_a(
    inpainter: torch.nn.Module,
    joints_seg: np.ndarray,
    pos_seg: np.ndarray,
    pos_vis_seg: np.ndarray,
    s_xy: np.ndarray,
    s_state: np.ndarray,
    stats: Dict[str, np.ndarray],
    shuttle_affine: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Strictly two-sided interior Stage A bridging (<= 12 frames) with gravity-parabolic sanity guard."""
    M = len(s_state)
    cont_xy = s_xy.copy()
    cont_act = (s_state == 1).astype(np.uint8)
    sanitized = 0

    if M < TARGET_LEN:
        return cont_xy, cont_act, sanitized

    j_norm_all = normalize_joints(joints_seg.reshape(M, 68).T[None], stats)
    p_fill_all = fill_pos_batch_np(pos_seg[None], pos_vis_seg[None])[0]
    accum = np.zeros((M, 2), dtype=np.float64)
    w_sum = np.zeros((M,), dtype=np.float64)
    hann = np.hanning(TARGET_LEN + 2)[1:-1].astype(np.float64)

    # Apply calibrated 2D camera affine strictly inside Stage A model space, then inverse back to pixel UV!
    s_xy_model = shuttle_pixel_to_model(s_xy, shuttle_affine) if shuttle_affine is not None else s_xy.copy()

    inpainter.eval()
    with torch.no_grad():
        starts = list(range(0, max(1, M - TARGET_LEN + 1), 10))
        if starts[-1] != M - TARGET_LEN:
            starts.append(M - TARGET_LEN)
        for s0 in starts:
            s1 = s0 + TARGET_LEN
            if int((s_state[s0:s1] == 1).sum()) < 4:
                continue
            pc_w = build_pose_context_tensor_np(j_norm_all[:, :, s0:s1], p_fill_all[None, s0:s1], pos_vis_seg[None, s0:s1])
            vis_fl = (s_state[s0:s1] == 1).astype(np.float32)
            sf_w, pf_w = build_shuttle_inpainter_tensor_np((s_xy_model[s0:s1] * vis_fl[:, None])[None], vis_fl[None])
            pred_w = inpainter(torch.from_numpy(sf_w), torch.from_numpy(pf_w), torch.from_numpy(pc_w)).numpy()[0]
            if shuttle_affine is not None:
                pred_w = shuttle_model_to_pixel(pred_w, shuttle_affine)
            accum[s0:s1] += pred_w * hann[:, None]
            w_sum[s0:s1] += hann

    fl_idx = np.flatnonzero(s_state == 1)
    for k in range(len(fl_idx) - 1):
        t0_g, t1_g = int(fl_idx[k]), int(fl_idx[k + 1])
        gap = t1_g - t0_g - 1
        if gap < 1 or gap > 12 or np.any(s_state[t0_g + 1 : t1_g] == 3):
            continue
        p0, p1 = s_xy[t0_g], s_xy[t1_g]
        dt_tot = float(t1_g - t0_g)
        ts_rel = np.arange(1, gap + 1, dtype=np.float32)
        u = ts_rel / dt_tot
        para = (1.0 - u[:, None]) * p0[None, :] + u[:, None] * p1[None, :]
        para[:, 1] = np.clip(para[:, 1] - 0.5 * 0.0024 * ts_rel * (dt_tot - ts_rel), 0.02, 0.96)

        if np.all(w_sum[t0_g + 1 : t1_g] > 1e-6):
            nn_seg = (accum[t0_g + 1 : t1_g] / w_sum[t0_g + 1 : t1_g, None]).astype(np.float32)
            full_seg = np.vstack([p0[None, :], nn_seg, p1[None, :]])
            if float(np.linalg.norm(np.diff(full_seg, axis=0), axis=1).max()) > 0.13 or float(np.linalg.norm(nn_seg - para, axis=1).max()) > 0.14:
                bridge = para
                sanitized += 1
            else:
                ew = np.sin(np.pi * u)[:, None]
                bridge = (0.75 * ew + 0.25) * nn_seg + (0.75 * (1.0 - ew)) * para
        else:
            bridge = para
        cont_xy[t0_g + 1 : t1_g] = bridge
        cont_act[t0_g + 1 : t1_g] = 1
    return cont_xy, cont_act, sanitized


# ---------------------------------------------------------------------------
# 4. Active Rally Stroke Detection & Broadcast Frame Rendering
# ---------------------------------------------------------------------------

def detect_bwf_rally_events(
    joints_seq: np.ndarray,
    pos_vis_seq: np.ndarray,
    shuttle_xy: np.ndarray,
    shuttle_state: np.ndarray,
    segments: List[Tuple[int, int]],
    fps: float,
    min_gap_sec: float = 0.85,
) -> Tuple[List[Dict], int]:
    """Detect active rally strokes inside full-court segments using swing velocity + confirmed shuttle flight."""
    N = joints_seq.shape[0]
    half_win = max(12, int(round(0.5 * fps)))  # ~12 frames at 25 FPS -> 25f = 1.0s window
    min_gap = int(round(min_gap_sec * fps))

    impulse = np.zeros((N, 2), dtype=np.float32)
    for seg_s, seg_e in segments:
        for t in range(seg_s + 1, seg_e):
            for p in range(2):
                if pos_vis_seq[t, p] == 0 or pos_vis_seq[t - 1, p] == 0:
                    continue
                cur, prv = joints_seq[t, p], joints_seq[t - 1, p]
                sh_c, sh_p = 0.5 * (cur[5] + cur[6]), 0.5 * (prv[5] + prv[6])
                impulse[t, p] = float(np.linalg.norm((cur[[9, 10]] - sh_c[None]) - (prv[[9, 10]] - sh_p[None]), axis=1).max())

    k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    imp_s = np.stack([np.convolve(impulse[:, p], k, mode="same") for p in range(2)], axis=1)
    comb = imp_s.max(axis=1)
    valid_c = comb[comb > 0.005]
    thresh = max(0.052, float(np.percentile(valid_c, 68)) if len(valid_c) > 20 else 0.055)

    events: List[Dict] = []
    rejected = 0
    for seg_s, seg_e in segments:
        if (seg_e - seg_s) < (2 * half_win + 2):
            continue
        for t in range(seg_s + half_win, seg_e - half_win):
            if comb[t] < thresh or comb[t] < comb[max(seg_s, t - 7) : min(seg_e, t + 8)].max():
                continue
            w0, w1 = t - half_win, t + half_win + 1
            fl_win = shuttle_state[w0:w1] == 1
            if int(fl_win.sum()) < 4:
                rejected += 1
                continue
            pts = shuttle_xy[w0:w1][fl_win]
            span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
            if span < 0.070:
                rejected += 1
                continue
            cand = {
                "frame_idx": t,
                "impulse": round(float(comb[t]), 4),
                "active_player": "Top (P0)" if imp_s[t, 0] >= imp_s[t, 1] else "Bottom (P1)",
                "shuttle_span": round(span, 3),
                "w0": w0,
                "w1": w1,
            }
            if events and (t - events[-1]["frame_idx"]) < min_gap:
                if comb[t] > events[-1]["impulse"]:
                    events[-1] = cand
                continue
            events.append(cand)
    return events, rejected


def detect_bwf_impact_events(
    joints_seq: np.ndarray,
    pos_vis_seq: np.ndarray,
    slots_all: List[List[Optional[PoseDet]]],
    cont_xy: np.ndarray,
    cont_active: np.ndarray,
    shuttle_state: np.ndarray,
    segments: List[Tuple[int, int]],
    w: int,
    h: int,
    fps: float,
    min_gap_sec: float = 0.30,
) -> Tuple[List[Dict], int]:
    """
    High-recall physics-driven racket-shuttle contact detector for TrackNetV3 + Stage A trajectories:
      1. Scores directional reversals, acceleration surges, AND vertical flight reversals (vy_pre*vy_post < 0)
         so soft Net Shots, Drops, Short Serves, and Defensive Blocks are caught alongside Smashes & Drives.
      2. Recovers body/racket-occluded contacts across 1..6-frame track breaks where flight direction reverses.
      3. Uses short 0.30s spacing (9 frames @ 30 FPS) for rapid drive/net exchanges and edge-pads near
         rally segment boundaries so first/last strokes of a rally are never dropped.
    """
    N = len(cont_xy)
    half_win = max(12, int(round(0.5 * fps)))
    min_gap = max(8, int(round(min_gap_sec * fps)))

    # Precompute player wrist swing impulse for hitter tie-breaking
    swing = np.zeros((N, 2), dtype=np.float32)
    for seg_s, seg_e in segments:
        for t in range(seg_s + 1, seg_e):
            for p in range(2):
                if pos_vis_seq[t, p] == 0 or pos_vis_seq[t - 1, p] == 0:
                    continue
                cur, prv = joints_seq[t, p], joints_seq[t - 1, p]
                sh_c, sh_p = 0.5 * (cur[5] + cur[6]), 0.5 * (prv[5] + prv[6])
                swing[t, p] = float(np.linalg.norm((cur[[9, 10]] - sh_c[None]) - (prv[[9, 10]] - sh_p[None]), axis=1).max())

    events: List[Dict] = []
    rejected = 0

    for seg_s, seg_e in segments:
        M = seg_e - seg_s
        if M < 20:
            continue

        act = cont_active[seg_s:seg_e] > 0
        if int(act.sum()) < 10:
            continue
        xy_seg = cont_xy[seg_s:seg_e].copy()

        # Pass 1: Continuous trajectory impact scoring (includes gentle net/drop/serve vertical reversals!)
        score = np.zeros((M,), dtype=np.float32)
        exit_spd = np.zeros((M,), dtype=np.float32)
        hit_xy_ov = xy_seg.copy()
        for i in range(2, M - 2):
            if not act[i]:
                continue
            pre_i = next((i - d for d in (3, 2, 4, 1) if (i - d) >= 0 and act[i - d]), -1)
            post_i = next((i + d for d in (3, 2, 4, 1) if (i + d) < M and act[i + d]), -1)
            if pre_i < 0 or post_i < 0:
                continue
            v_pre = (xy_seg[i] - xy_seg[pre_i]) / float(i - pre_i)
            v_post = (xy_seg[post_i] - xy_seg[i]) / float(post_i - i)
            n1 = float(np.linalg.norm(v_pre))
            n2 = float(np.linalg.norm(v_post))
            if n1 > 0.22 or n2 > 0.22 or max(n1, n2) < 0.0045:
                continue
            cos_a = float(np.clip(np.dot(v_pre, v_post) / (max(n1, 1e-5) * max(n2, 1e-5)), -1.0, 1.0))
            turn = 1.0 - cos_a
            accel = float(np.linalg.norm(v_post - v_pre))
            # Downward-to-upward vertical reversal (classic soft lift, serve, or gentle net tap)
            v_flip_up = (v_pre[1] > 0.002 and v_post[1] < -0.004)
            # Upward-to-downward reversal only when sharp (pure mid-air lob apex is rejected by player proximity!)
            v_flip_dn = (v_pre[1] < -0.004 and v_post[1] > 0.006 and accel >= 0.015)
            if turn < 0.18 and accel < 0.014 and not (v_flip_up or v_flip_dn):
                continue
            bonus_flip = 0.018 if v_flip_up else 0.0
            score[i] = 0.85 * turn * max(n1, n2) + 1.35 * accel + bonus_flip
            exit_spd[i] = float(np.hypot(v_post[0] * w, v_post[1] * h))

        # Pass 2: Occluded-contact recovery across 1..6-frame track breaks near a player's body/racket
        act_idx = np.flatnonzero(act)
        for k_a in range(len(act_idx) - 1):
            t_l, t_r = int(act_idx[k_a]), int(act_idx[k_a + 1])
            gap = t_r - t_l - 1
            if gap < 1 or gap > 6:
                continue
            if np.any(shuttle_state[seg_s + t_l + 1 : seg_s + t_r] == 3):
                continue  # Ignore off-screen ceiling exits
            if k_a < 1 or (k_a + 2) >= len(act_idx):
                continue
            t_l0, t_r1 = int(act_idx[k_a - 1]), int(act_idx[k_a + 2])
            if (t_l - t_l0) > 4 or (t_r1 - t_r) > 4:
                continue
            v_in = (xy_seg[t_l] - xy_seg[t_l0]) / float(t_l - t_l0)
            v_out = (xy_seg[t_r1] - xy_seg[t_r]) / float(t_r1 - t_r)
            n1, n2 = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if max(n1, n2) < 0.005 or n1 > 0.22 or n2 > 0.22:
                continue
            cos_g = float(np.clip(np.dot(v_in, v_out) / (max(n1, 1e-5) * max(n2, 1e-5)), -1.0, 1.0))
            if cos_g < 0.65 or (v_in[1] * v_out[1] < 0):
                t_mid = (t_l + t_r) // 2
                sc_gap = 0.85 * (1.0 - cos_g) * max(n1, n2) + 1.35 * float(np.linalg.norm(v_out - v_in))
                if sc_gap > score[t_mid]:
                    score[t_mid] = sc_gap
                    hit_xy_ov[t_mid] = 0.5 * (xy_seg[t_l] + xy_seg[t_r])
                    exit_spd[t_mid] = float(np.hypot(v_out[0] * w, v_out[1] * h))

        nz = score[score > 0.010]
        if len(nz) == 0:
            continue
        # Lower percentile floor (35th instead of 65th) so soft net shots, drops, and serves are preserved!
        thresh = max(0.017, float(np.percentile(nz, 35)))

        for i in range(6, M - 6):
            if score[i] < thresh:
                continue
            if score[i] < score[max(0, i - 3) : min(M, i + 4)].max():
                continue
            t_glob = seg_s + i

            # Close-up camera guard: skip if only 1 giant close-up player fills >48% of height
            s_cur = slots_all[t_glob]
            if s_cur[0] is None and s_cur[1] is not None and (float(s_cur[1].bbox[3] - s_cur[1].bbox[1]) / h) > 0.48:
                rejected += 1
                continue

            w0 = max(seg_s, t_glob - half_win)
            w1 = min(seg_e, t_glob + half_win + 1)
            fl_win = cont_active[w0:w1] > 0
            if int(fl_win.sum()) < 5:
                rejected += 1
                continue
            pts = cont_xy[w0:w1][fl_win]
            span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
            if span < 0.055:
                rejected += 1
                continue

            # Measure distance from shuttle impact point to each player's racket reach
            sx_px, sy_px = float(hit_xy_ov[i, 0] * w), float(hit_xy_ov[i, 1] * h)
            post_k = next((i + d for d in (3, 2, 4, 1) if (i + d) < M and act[i + d]), i)
            vy_post = float(xy_seg[post_k, 1] - hit_xy_ov[i, 1]) / max(1.0, float(post_k - i))
            best_p, best_score_p, best_norm_d = -1, 1e9, 1e9
            for p in range(2):
                det = s_cur[p]
                if det is None:
                    continue
                x1, y1, x2, y2 = det.bbox
                bh_p = max(float(y2 - y1), 50.0)
                diag_p = max(float(np.hypot(x2 - x1, y2 - y1)), 60.0)
                anchors = [(0.5 * (x1 + x2), y1 + 0.25 * bh_p), (0.5 * (x1 + x2), y1 - 0.18 * bh_p)]
                for wi in (9, 10):
                    if det.keypoints[wi, 2] >= 0.25:
                        anchors.append((float(det.keypoints[wi, 0]), float(det.keypoints[wi, 1])))
                d_px = min(float(np.hypot(sx_px - ax, sy_px - ay)) for ax, ay in anchors)
                norm_d = d_px / diag_p
                sw_p = float(swing[max(seg_s, t_glob - 3) : min(seg_e, t_glob + 4), p].max())
                dir_bonus = 0.0
                if p == 0 and vy_post > 0.004:
                    dir_bonus = 28.0
                elif p == 1 and vy_post < -0.004:
                    dir_bonus = 28.0
                eff_px = d_px - 18.0 * min(sw_p / 0.15, 1.0) - dir_bonus
                if eff_px < best_score_p:
                    best_score_p = eff_px
                    best_norm_d = norm_d
                    best_p = p

            # Must happen within racket reach of a player (rejects mid-air lob apexes & distant bounces!)
            if best_p < 0 or best_norm_d > 1.85:
                rejected += 1
                continue

            cand = {
                "frame_idx": t_glob,
                "impulse": round(float(score[i]), 4),
                "active_player": "Top (P0)" if best_p == 0 else "Bottom (P1)",
                "shuttle_span": round(span, 3),
                "hit_x": round(float(hit_xy_ov[i, 0]), 4),
                "hit_y": round(float(hit_xy_ov[i, 1]), 4),
                "exit_speed_px": round(float(exit_spd[i]), 1),
                "impact_verified": True,
                "w0": t_glob - half_win,
                "w1": t_glob + half_win + 1,
                "seg_s": seg_s,
                "seg_e": seg_e,
            }
            if events and (t_glob - events[-1]["frame_idx"]) < min_gap:
                if cand["impulse"] > events[-1]["impulse"]:
                    events[-1] = cand
                continue
            events.append(cand)
    return events, rejected


def draw_impact_burst(
    img: np.ndarray,
    cx: int,
    cy: int,
    dt: int,
    stroke_label: str,
    exit_speed_px: float = 0.0,
) -> None:
    """
    Render a crisp 12-frame Hawk-Eye ball-hit impact burst right at the shuttle-racket contact point:
      - dt 0..2: Bright white-gold core flash + 8 radial starburst rays.
      - dt 0..10: Two alpha-blended expanding concentric shockwave rings (outer cyan, inner gold).
      - dt 0..14: Compact floating broadcast impact callout pill (`HIT! · <STROKE>`).
    """
    h, w = img.shape[:2]
    if dt < 0 or dt > 14:
        return

    if dt <= 10:
        alpha = float(((1.0 - dt / 11.0) ** 1.15) * 0.92)
        overlay = img.copy()

        # Expanding outer cyan & inner gold Hawk-Eye shockwave rings
        r_outer = int(round(12 + 4.2 * dt))
        r_inner = int(round(7 + 2.5 * dt))
        cv2.circle(overlay, (cx, cy), r_outer, (248, 189, 56), 3 if dt < 6 else 2, cv2.LINE_AA)   # Sky Cyan (#38BDF8)
        cv2.circle(overlay, (cx, cy), r_inner, (21, 204, 250), 2, cv2.LINE_AA)                    # Warm Gold (#FACC15)

        # Impact flash core + 8 radial starburst rays on frames 0..3
        if dt <= 3:
            r_core = max(4, 11 - 2 * dt)
            cv2.circle(overlay, (cx, cy), r_core, (230, 252, 255), -1, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), r_core + 3, (21, 204, 250), 2, cv2.LINE_AA)
            ray_in = 10 + 3 * dt
            ray_out = 22 + 5 * dt
            for k_ray in range(8):
                ang = k_ray * (np.pi / 4.0) + 0.15 * dt
                p1 = (int(round(cx + ray_in * np.cos(ang))), int(round(cy + ray_in * np.sin(ang))))
                p2 = (int(round(cx + ray_out * np.cos(ang))), int(round(cy + ray_out * np.sin(ang))))
                cv2.line(overlay, p1, p2, (160, 240, 255), 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)

    # Compact floating impact pill right above the expanding ring
    tag = f"HIT! {stroke_label.upper()}" if exit_speed_px < 10.0 else f"HIT! {stroke_label.upper()} ({exit_speed_px:.0f}px/f)"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
    bx1 = int(np.clip(cx - tw // 2 - 8, 12, w - tw - 24))
    by2 = int(np.clip(cy - 18 - min(dt, 6) * 2, th + 18, h - 18))
    by1 = by2 - th - 10
    bx2 = bx1 + tw + 16
    pill_alpha = 0.85 if dt <= 10 else max(0.25, 0.85 * (1.0 - (dt - 10) / 5.0))
    pill_ov = img.copy()
    cv2.rectangle(pill_ov, (bx1, by1), (bx2, by2), (15, 23, 42), -1)
    cv2.addWeighted(pill_ov, pill_alpha, img, 1.0 - pill_alpha, 0, img)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (21, 204, 250), 1, cv2.LINE_AA)
    cv2.putText(img, tag, (bx1 + 8, by2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 240, 255), 2, cv2.LINE_AA)


def draw_bwf_frame(
    frame_bgr: np.ndarray,
    is_court: bool,
    slots: List[Optional[PoseDet]],
    cont_xy: np.ndarray,
    cont_active: np.ndarray,
    shuttle_xy: np.ndarray,
    shuttle_state: np.ndarray,
    oov_anchor_xy: np.ndarray,
    t: int,
    hud_lines: List[str],
    active_impacts: Optional[List[Dict]] = None,
    hud_y_top: int = 96,
) -> np.ndarray:
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    if is_court:
        # Draw players
        cols = [(255, 165, 60), (60, 145, 255)]
        for p, det in enumerate(slots):
            if det is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(img, (x1, y1), (x2, y2), cols[p], 2)
            kpts = det.keypoints
            for a, b in COCO_EDGES:
                if kpts[a, 2] >= 0.22 and kpts[b, 2] >= 0.22:
                    cv2.line(img, (int(kpts[a, 0]), int(kpts[a, 1])), (int(kpts[b, 0]), int(kpts[b, 1])), cols[p], 2)
            cv2.putText(img, f"P{p} ({'Top' if p==0 else 'Bot'})", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, cols[p], 2)

        # Gradient glowing comet trail (last 16 frames, breaking cleanly on cuts/OOV/jumps)
        trail_len = 16
        t0 = max(0, t - trail_len)
        prev_pt: Optional[Tuple[int, int]] = None
        prev_n: Optional[np.ndarray] = None
        for k in range(t0, t + 1):
            ok_pt = bool(cont_active[k] and shuttle_state[k] != 3)
            if ok_pt:
                cur_pt = (int(cont_xy[k, 0] * w), int(cont_xy[k, 1] * h))
                if prev_pt is not None and prev_n is not None and float(np.linalg.norm(cont_xy[k] - prev_n)) <= 0.16:
                    age_frac = (k - t0) / float(max(1, trail_len))  # 0 (tail) -> 1 (head)
                    # Smooth cyan-to-gold comet gradient
                    b_c = int(round(250 - 210 * age_frac))
                    g_c = int(round(195 + 55 * age_frac))
                    r_c = int(round(70 + 185 * age_frac))
                    thick = max(1, int(round(1.5 + 3.0 * age_frac)))
                    cv2.line(img, prev_pt, cur_pt, (b_c, g_c, r_c), thick + 1, cv2.LINE_AA)
                    if age_frac > 0.55:
                        cv2.line(img, prev_pt, cur_pt, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
                prev_pt = cur_pt
                prev_n = cont_xy[k]
            else:
                prev_pt = None
                prev_n = None

        # Current shuttle state marker (clean gold+white halo for direct, emerald for Stage-A bridged)
        if shuttle_state[t] == 3:
            ax = int(np.clip(oov_anchor_xy[t, 0] * w, 80, w - 180))
            ay = int(np.clip(oov_anchor_xy[t, 1] * h, 26, h - 30))
            cv2.rectangle(img, (ax - 6, ay - 18), (ax + 150, ay + 8), (15, 23, 42), -1)
            cv2.rectangle(img, (ax - 6, ay - 18), (ax + 150, ay + 8), (0, 185, 255), 2)
            cv2.putText(img, "OFF-SCREEN ^", (ax + 4, ay + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 215, 255), 2, cv2.LINE_AA)
        elif cont_active[t]:
            px, py = int(cont_xy[t, 0] * w), int(cont_xy[t, 1] * h)
            if shuttle_state[t] == 1:
                cv2.circle(img, (px, py), 6, (21, 225, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 9, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.circle(img, (px, py), 6, (140, 255, 110), -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 9, (248, 189, 56), 2, cv2.LINE_AA)

        # Animated Hawk-Eye Ball-Hit Impact Bursts
        if active_impacts:
            for imp in active_impacts:
                dt_i = t - int(imp["frame_offset"])
                if 0 <= dt_i <= 14:
                    hx = int(round(float(imp["hit_x"]) * w))
                    hy = int(round(float(imp["hit_y"]) * h))
                    lbl_imp = str(imp.get("ENS_pred", imp["E4_pred"]))
                    draw_impact_burst(img, hx, hy, dt_i, lbl_imp, float(imp.get("exit_speed_px", 0.0)))

    # Top-left broadcast telemetry HUD (neatly tucked right below BWF TV scorebug or flush top-left for amateur gym!)
    box_h = 18 + 22 * len(hud_lines)
    y_top = int(hud_y_top)
    box_w = 640
    overlay = img.copy()
    cv2.rectangle(overlay, (14, y_top), (14 + box_w, y_top + box_h), (11, 17, 32), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
    cv2.rectangle(img, (14, y_top), (14 + box_w, y_top + box_h), (56, 189, 248) if is_court else (148, 163, 184), 1)
    for idx_l, txt in enumerate(hud_lines):
        if idx_l == 0:
            col_t = (125, 211, 252)
        elif txt.startswith("Ensemble"):
            col_t = (134, 239, 172)
        else:
            col_t = (240, 248, 255)
        cv2.putText(img, txt, (24, y_top + 22 + 22 * idx_l), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col_t, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="2-Minute BWF World Tour Broadcast Annotator (CPU).")
    parser.add_argument("--video", type=Path, default=ROOT / "birdeye_landscape.mp4")
    parser.add_argument("--preset", type=str, default="auto", choices=["auto", "hongkong_green", "hangzhou_red", "amateur_gym"])
    parser.add_argument("--out-prefix", type=str, default="birdeye_bwf")
    parser.add_argument("--pose-onnx", type=Path, default=ROOT / "weights" / "yolo11n-pose_480.onnx")
    parser.add_argument("--assist-onnx", type=Path, default=ROOT / "weights" / "yolo11n-pose_320.onnx")
    parser.add_argument("--pose-cache", type=Path, default=None)
    parser.add_argument("--shuttle-tracker", type=str, default="auto", choices=["auto", "tracknetv3", "cv"])
    parser.add_argument("--tracknet-onnx", type=Path, default=ROOT / "weights" / "tracknetv3.onnx")
    parser.add_argument("--tracknet-pt", type=Path, default=ROOT / "third_party" / "TrackNetV3" / "ckpts" / "TrackNet_best.pt")
    parser.add_argument("--tracknet-thresh", type=float, default=None, help="Heatmap probability threshold (default: preset-specific, 0.50 BWF / 0.28 amateur_gym).")
    parser.add_argument("--shuttle-csv", type=Path, default=None)
    parser.add_argument("--start-sec", type=float, default=70.0)
    parser.add_argument("--duration", type=float, default=120.0)
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert args.video.exists(), f"Video not found: {args.video}"

    t_all0 = time.perf_counter()
    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(args.start_sec * fps)))
    n_req = int(round(args.duration * fps))
    frames_720: List[np.ndarray] = []
    for _ in range(n_req):
        ok, fr = cap.read()
        if not ok:
            break
        frames_720.append(cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_AREA))
    cap.release()
    N = len(frames_720)
    h, w = 720, 1280

    preset_name = detect_court_preset_auto(frames_720) if args.preset == "auto" else args.preset
    preset_cfg = COURT_PRESETS[preset_name]
    h_mat = cv2.getPerspectiveTransform(preset_cfg["corners_uv"], _SHUTTLESET_POS_CORNERS)
    shuttle_affine = preset_cfg["shuttle_affine"]
    print(
        f"[BWF Broadcast Annotator] {args.video.name} (1280x720 @ {fps:.2f} FPS) | "
        f"{args.start_sec:.0f}s–{args.start_sec+args.duration:.0f}s ({N} frames) | preset={preset_name} "
        f"(x_scale={shuttle_affine['x_scale']:.3f}, y_scale={shuttle_affine['y_scale']:.3f})"
    )

    # 1. Full-Court Broadcast Scene-Cut Gate
    print("Step 1/5: Detecting full-court BWF rally segments vs. close-up/replay cuts...")
    court_mask, segments = detect_full_court_mask(frames_720, court_color=preset_cfg["court_color"])
    court_pct = round(float(court_mask.mean() * 100.0), 1)
    print(f"  Full-court coverage: {int(court_mask.sum())}/{N} frames ({court_pct}%) across {len(segments)} continuous rally segments.")

    # 2. YOLO11n-Pose ONNX (CPU) + Court-Polygon Player Filter + Exact 3x3 Homography `pos`
    print("Step 2/5: Extracting 2-player poses (ONNX CPU) + exact BWF court homography...")
    pose_cache = args.pose_cache if args.pose_cache is not None else (CACHE_DIR / f"{args.out_prefix}_pose_cache_{int(args.start_sec)}_{int(args.duration)}.npz")
    slots_all, joints_seq, pos_seq, pos_vis_seq, filled_slots = load_or_extract_bwf_poses(
        frames_720, court_mask, segments, args.pose_onnx, args.assist_onnx, pose_cache,
        h_mat=h_mat, player_x_range=preset_cfg["player_x_range"],
        use_amateur_assign=bool(preset_cfg.get("use_amateur_assign", False)),
    )
    court_idx = court_mask > 0
    p0_rate = float(pos_vis_seq[court_idx, 0].mean() * 100.0) if np.any(court_idx) else 0.0
    p1_rate = float(pos_vis_seq[court_idx, 1].mean() * 100.0) if np.any(court_idx) else 0.0
    print(f"  BWF Full-Court Pose Recall: Top(P0)={p0_rate:.1f}% | Bottom(P1)={p1_rate:.1f}% (interp={filled_slots})")

    # 3. Shuttle Tracking (Pretrained TrackNetV3 ONNX CPU OR Classical CV) + Our Two-Sided Stage A Inpainter
    use_tn = (
        args.shuttle_tracker == "tracknetv3"
        or args.shuttle_csv is not None
        or (args.shuttle_tracker == "auto" and (args.tracknet_onnx.exists() or args.tracknet_pt.exists()))
    )
    tracker_label = "TrackNetV3 (ONNX CPU) + Stage A Inpainter" if use_tn else "BWF High-Contrast CV + Stage A Inpainter"
    print(f"Step 3/5: Running {tracker_label}...")
    pipe = CPUInferencePipeline(ROOT)
    shuttle_xy = np.zeros((N, 2), dtype=np.float32)
    shuttle_vis = np.zeros((N,), dtype=np.uint8)
    shuttle_state = np.zeros((N,), dtype=np.uint8)
    oov_anchor_xy = np.zeros((N, 2), dtype=np.float32)
    cont_xy = np.zeros((N, 2), dtype=np.float32)
    cont_active = np.zeros((N,), dtype=np.uint8)

    agg_diag = Counter()
    peak_px_all = 0.0
    sanitized_total = 0

    if use_tn:
        tn_thresh = float(args.tracknet_thresh) if args.tracknet_thresh is not None else float(preset_cfg.get("tracknet_thresh", 0.50))
        tn_cache = CACHE_DIR / f"{args.out_prefix}_tracknetv3_cache_{int(args.start_sec)}_{int(args.duration)}.npz"
        shuttle_xy, shuttle_vis, shuttle_state, oov_anchor_xy, sd_tn = load_or_run_tracknetv3(
            frames_720, segments, w, h, tn_cache, args.tracknet_onnx, args.tracknet_pt,
            csv_path=args.shuttle_csv, tracknet_thresh=tn_thresh, mask_scorebug=(preset_name != "amateur_gym"),
        )
        for k_d in ("dots", "streaks", "tracklets", "in_flight", "spikes_removed", "out_of_view"):
            agg_diag[k_d] = int(sd_tn[k_d])
        peak_px_all = float(sd_tn["peak_px_per_frame"])
        for seg_s, seg_e in segments:
            c_xy, c_act, san = bridge_bwf_segment_stage_a(
                pipe.inpainter, joints_seq[seg_s:seg_e], pos_seq[seg_s:seg_e], pos_vis_seq[seg_s:seg_e],
                shuttle_xy[seg_s:seg_e], shuttle_state[seg_s:seg_e], pipe.stats, shuttle_affine=shuttle_affine,
            )
            cont_xy[seg_s:seg_e] = c_xy
            cont_active[seg_s:seg_e] = c_act
            sanitized_total += san
    else:
        for seg_s, seg_e in segments:
            s_xy, s_v, s_st, o_xy, sd = track_bwf_shuttle_segment(frames_720, slots_all, seg_s, seg_e, w, h, preset_cfg=preset_cfg, fps=fps)
            c_xy, c_act, san = bridge_bwf_segment_stage_a(
                pipe.inpainter, joints_seq[seg_s:seg_e], pos_seq[seg_s:seg_e], pos_vis_seq[seg_s:seg_e],
                s_xy, s_st, pipe.stats, shuttle_affine=shuttle_affine,
            )
            shuttle_xy[seg_s:seg_e] = s_xy
            shuttle_vis[seg_s:seg_e] = s_v
            shuttle_state[seg_s:seg_e] = s_st
            oov_anchor_xy[seg_s:seg_e] = o_xy
            cont_xy[seg_s:seg_e] = c_xy
            cont_active[seg_s:seg_e] = c_act
            for k_d in ("dots", "streaks", "tracklets", "in_flight", "spikes_removed", "out_of_view"):
                agg_diag[k_d] += int(sd[k_d])
            peak_px_all = max(peak_px_all, float(sd["peak_px_per_frame"]))
            sanitized_total += san

    direct_cov_court = round(float((shuttle_vis[court_idx] > 0).mean() * 100.0), 2) if np.any(court_idx) else 0.0
    cont_cov_court = round(float((cont_active[court_idx] > 0).mean() * 100.0), 2) if np.any(court_idx) else 0.0
    print(
        f"  BWF Shuttle ({'TrackNetV3' if use_tn else 'CV'}): IN_FLIGHT={agg_diag['in_flight']}f "
        f"({direct_cov_court:.1f}% of court frames, peak={peak_px_all:.1f} px/f) | "
        f"OUT_OF_VIEW={agg_diag['out_of_view']}f | Spikes removed={agg_diag['spikes_removed']} | "
        f"Stage-A bridged={int((cont_active[court_idx] > 0).sum() - (shuttle_vis[court_idx] > 0).sum())}f "
        f"(sanitized={sanitized_total}) | Continuous={cont_cov_court:.1f}%"
    )

    # 4. Detect Active Rally Strokes & Evaluate All 8 Saved CPU Checkpoints + Multimodal Ensemble!
    print("Step 4/5: Detecting physical racket-shuttle impacts & evaluating all 8 saved CPU models (E0–E4, E6–E8) + Ensemble...")
    if use_tn:
        events, rejected_idle = detect_bwf_impact_events(
            joints_seq, pos_vis_seq, slots_all, cont_xy, cont_active, shuttle_state, segments, w, h, fps=fps
        )
    else:
        events, rejected_idle = detect_bwf_rally_events(joints_seq, pos_vis_seq, shuttle_xy, shuttle_state, segments, fps=fps)
    print(f"  Detected {len(events)} active BWF rally strokes ({rejected_idle} non-contact peaks rejected).")

    # Also load intermediate ablation checkpoints (E1, E2, E3) so ALL 8 trained models are evaluated & logged!
    ablation_models: Dict[str, torch.nn.Module] = {}
    ckpt_dir = ROOT / "checkpoints"
    if (ckpt_dir / "best_E1_skeleton.pt").exists():
        m1 = SkeletonUpgradedNet(num_classes=len(STROKE_CLASSES)).eval()
        m1.load_state_dict(torch.load(ckpt_dir / "best_E1_skeleton.pt", map_location="cpu", weights_only=True))
        ablation_models["E1"] = m1
    for ak, fname in (("E2", "best_E2_raw_shuttle.pt"), ("E3", "best_E3_linear_shuttle.pt")):
        if (ckpt_dir / fname).exists():
            ma = MultiModalBadmintonNet(num_classes=len(STROKE_CLASSES)).eval()
            ma.load_state_dict(torch.load(ckpt_dir / fname, map_location="cpu", weights_only=True))
            ablation_models[ak] = ma

    event_results: List[Dict] = []
    all_model_keys = ["E0", "E1", "E2", "E3", "E4", "E6", "E7", "E8", "ENS"]
    lat_ms = {k: [] for k in all_model_keys}

    for ei, ev in enumerate(events):
        w0, w1, f_pk = ev["w0"], ev["w1"], ev["frame_idx"]
        seg_s_ev = int(ev.get("seg_s", 0))
        seg_e_ev = int(ev.get("seg_e", N))
        # Edge-safe index array inside the rally segment so boundary hits stay centered on frame 15!
        idx_win = np.clip(np.arange(w0, w1), seg_s_ev, seg_e_ev - 1)

        j_30 = resample_joints_clip(joints_seq[idx_win], TARGET_LEN)                      # (68, 30)
        p_30, pv_30 = resample_pos_clip(pos_seq[idx_win], TARGET_LEN)                     # (30, 2, 2), (30, 2)

        # Calibrated model-space shuttle coordinates for Stage A + Stage B (video overlay stays in pixel UV!)
        s_in = shuttle_pixel_to_model(cont_xy[idx_win], shuttle_affine)
        s_in[cont_active[idx_win] == 0] = 0.0
        s_30, sv_30 = resample_masked_2d_coords(s_in, TARGET_LEN)                         # (30, 2), (30,)

        # Raw TrackNetV3 / CV shuttle (without Stage A) for E2 raw & E3 linear ablation models
        s_raw_in = shuttle_pixel_to_model(shuttle_xy[idx_win], shuttle_affine)
        s_raw_in[shuttle_vis[idx_win] == 0] = 0.0
        s_raw_30, sv_raw_30 = resample_masked_2d_coords(s_raw_in, TARGET_LEN)

        all_res = pipe.run_all_models(j_30, p_30, pv_30, s_30, sv_30, blackout_frames=0, slow_fps=30)
        r4 = all_res["E4"]
        lat_ms["E0"].append(float(r4["latency_ms"]["baseline_e0"]))
        for mk in ("E4", "E6", "E7", "E8"):
            lat_ms[mk].append(float(all_res[mk]["latency_ms"]["stage_b_classifier"]))

        # Evaluate E1, E2, E3 ablation checkpoints cleanly on CPU
        p_fill_30 = fill_pos_batch_np(p_30[None], pv_30[None])
        abl_preds: Dict[str, Tuple[str, float]] = {}
        with torch.no_grad():
            if "E1" in ablation_models:
                px1, _, _ = build_multimodal_features_np(
                    j_30[None], p_fill_30, pv_30[None], s_30[None], sv_30[None],
                    pipe.stats["joints_mean"], pipe.stats["joints_std"], raw_zero_mode=False,
                )
                t_a = time.perf_counter()
                l1 = ablation_models["E1"](torch.from_numpy(px1))
                lat_ms["E1"].append((time.perf_counter() - t_a) * 1000.0)
                pr1 = torch.softmax(l1, dim=-1).numpy()[0]
                abl_preds["E1"] = (STROKE_CLASSES[int(pr1.argmax())], float(pr1.max()))
            if "E2" in ablation_models:
                px2, cx2, sx2 = build_multimodal_features_np(
                    j_30[None], p_fill_30, pv_30[None], s_raw_30[None], sv_raw_30[None],
                    pipe.stats["joints_mean"], pipe.stats["joints_std"], raw_zero_mode=True,
                )
                t_a = time.perf_counter()
                l2 = ablation_models["E2"](torch.from_numpy(px2), torch.from_numpy(cx2), torch.from_numpy(sx2))
                lat_ms["E2"].append((time.perf_counter() - t_a) * 1000.0)
                pr2 = torch.softmax(l2, dim=-1).numpy()[0]
                abl_preds["E2"] = (STROKE_CLASSES[int(pr2.argmax())], float(pr2.max()))
            if "E3" in ablation_models:
                s_lin_30 = classical_interpolate_batch(s_raw_30[None], sv_raw_30[None], method="linear")[0]
                px3, cx3, sx3 = build_multimodal_features_np(
                    j_30[None], p_fill_30, pv_30[None], s_lin_30[None], sv_raw_30[None],
                    pipe.stats["joints_mean"], pipe.stats["joints_std"], raw_zero_mode=False,
                )
                t_a = time.perf_counter()
                l3 = ablation_models["E3"](torch.from_numpy(px3), torch.from_numpy(cx3), torch.from_numpy(sx3))
                lat_ms["E3"].append((time.perf_counter() - t_a) * 1000.0)
                pr3 = torch.softmax(l3, dim=-1).numpy()[0]
                abl_preds["E3"] = (STROKE_CLASSES[int(pr3.argmax())], float(pr3.max()))

        # Multimodal Ensemble soft probability average across the 4 distinct paradigms (E4 + E6 + E7 + E8)
        ens_probs = 0.25 * (
            all_res["E4"]["e4_probs"] + all_res["E6"]["e4_probs"] + all_res["E7"]["e4_probs"] + all_res["E8"]["e4_probs"]
        )
        ens_id = int(ens_probs.argmax())
        lat_ms["ENS"].append(sum(lat_ms[mk][-1] for mk in ("E4", "E6", "E7", "E8")))

        ts = args.start_sec + f_pk / fps
        fl_cnt = int((shuttle_state[idx_win] == 1).sum())
        oov_cnt = int((shuttle_state[idx_win] == 3).sum())
        if fl_cnt >= 8 and oov_cnt == 0:
            rel_tag = "HIGH"
        elif fl_cnt >= 5 and oov_cnt <= 8:
            rel_tag = "MODERATE"
        else:
            rel_tag = "LOW (OFF-SCREEN/BLUR)"

        hit_x = float(ev["hit_x"]) if "hit_x" in ev else float(cont_xy[f_pk, 0])
        hit_y = float(ev["hit_y"]) if "hit_y" in ev else float(cont_xy[f_pk, 1])
        row = {
            "event_id": ei + 1,
            "timestamp_sec": round(ts, 2),
            "frame_offset": f_pk,
            "active_player": ev["active_player"],
            "hit_x": round(hit_x, 4),
            "hit_y": round(hit_y, 4),
            "exit_speed_px": float(ev.get("exit_speed_px", 0.0)),
            "impact_verified": bool(ev.get("impact_verified", False)),
            "in_flight_obs": fl_cnt,
            "out_of_view_obs": oov_cnt,
            "track_reliability": rel_tag,
            "shuttle_span": ev["shuttle_span"],
            "E0_pred": r4["e0_pred_name"],
            "E0_conf": round(float(r4["e0_probs"][r4["e0_pred_id"]]), 4),
            "E1_pred": abl_preds.get("E1", ("N/A", 0.0))[0],
            "E1_conf": round(abl_preds.get("E1", ("N/A", 0.0))[1], 4),
            "E2_pred": abl_preds.get("E2", ("N/A", 0.0))[0],
            "E2_conf": round(abl_preds.get("E2", ("N/A", 0.0))[1], 4),
            "E3_pred": abl_preds.get("E3", ("N/A", 0.0))[0],
            "E3_conf": round(abl_preds.get("E3", ("N/A", 0.0))[1], 4),
            "E4_pred": r4["e4_pred_name"],
            "E4_conf": round(float(r4["e4_probs"][r4["e4_pred_id"]]), 4),
            "E6_pred": all_res["E6"]["e4_pred_name"],
            "E6_conf": round(float(all_res["E6"]["e4_probs"][all_res["E6"]["e4_pred_id"]]), 4),
            "E7_pred": all_res["E7"]["e4_pred_name"],
            "E7_conf": round(float(all_res["E7"]["e4_probs"][all_res["E7"]["e4_pred_id"]]), 4),
            "E8_pred": all_res["E8"]["e4_pred_name"],
            "E8_conf": round(float(all_res["E8"]["e4_probs"][all_res["E8"]["e4_pred_id"]]), 4),
            "ENS_pred": STROKE_CLASSES[ens_id],
            "ENS_conf": round(float(ens_probs[ens_id]), 4),
        }
        event_results.append(row)
        if ei < 20 or ei == len(events) - 1:
            print(
                f"  #{ei+1:02d} t={ts:5.1f}s ({ev['active_player']:<11}, fl={fl_cnt:2d}, {rel_tag:<4}) | "
                f"ENS:{row['ENS_pred']:<14}({row['ENS_conf']*100:2.0f}%) | "
                f"E0:{row['E0_pred']:<14}({row['E0_conf']*100:2.0f}%) | "
                f"E4:{row['E4_pred']:<14}({row['E4_conf']*100:2.0f}%) | "
                f"E6:{row['E6_pred']:<14}({row['E6_conf']*100:2.0f}%) | "
                f"E7:{row['E7_pred']:<14}({row['E7_conf']*100:2.0f}%) | "
                f"E8:{row['E8_pred']:<14}({row['E8_conf']*100:2.0f}%)"
            )

    # 5. Render 8-Panel Diagnostic Contact Sheet & 2-Minute 1280x720 Annotated MP4
    print("Step 5/5: Rendering 8-panel BWF contact sheet & 2-minute annotated MP4...")
    safe_vname = args.video.name.replace("：", ":")
    hud_y_top = int(preset_cfg.get("hud_y_top", 96))
    if event_results:
        tiles_idx = np.linspace(0, len(event_results) - 1, min(8, len(event_results)), dtype=int)
        fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.4), dpi=180)
        for ax_i, ax in enumerate(axes.flat):
            if ax_i >= len(tiles_idx):
                ax.axis("off")
                continue
            r = event_results[int(tiles_idx[ax_i])]
            # Show frame t_hit + 2 so the animated Hawk-Eye shockwave ring + starburst is clearly visible!
            fi = min(N - 1, r["frame_offset"] + 2)
            ann = draw_bwf_frame(
                frames_720[fi], True, slots_all[fi], cont_xy, cont_active, shuttle_xy, shuttle_state, oov_anchor_xy, fi,
                [
                    f"BWF #{r['event_id']} t={r['timestamp_sec']:.1f}s | ENS: {r['ENS_pred']} ({r['ENS_conf']*100:.0f}%)",
                    f"E0:{r['E0_pred']} | E4:{r['E4_pred']} | E7:{r['E7_pred']}",
                ],
                active_impacts=[r],
                hud_y_top=hud_y_top,
            )
            ax.imshow(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"#{r['event_id']} ({r['timestamp_sec']:.1f}s) | ENS: {r['ENS_pred']} ({r['ENS_conf']*100:.0f}%) | {r['active_player']}\n"
                f"E0: {r['E0_pred']} ({r['E0_conf']*100:.0f}%) | E4: {r['E4_pred']} ({r['E4_conf']*100:.0f}%) | E6: {r['E6_pred']} ({r['E6_conf']*100:.0f}%)\n"
                f"E7 BiLSTM: {r['E7_pred']} ({r['E7_conf']*100:.0f}%) | E8 TF: {r['E8_pred']} ({r['E8_conf']*100:.0f}%)",
                fontsize=7.6,
            )
            ax.axis("off")
        fig.suptitle(
            f"In-Domain BWF Broadcast Annotation (`{safe_vname}`, {args.start_sec:.0f}s–{args.start_sec+args.duration:.0f}s, {fps:.0f} FPS | {tracker_label})\n"
            f"Full-Court={court_pct}% | Pose Top={p0_rate:.1f}% Bot={p1_rate:.1f}% | "
            f"Shuttle Direct={direct_cov_court:.1f}% Stage-A Cont={cont_cov_court:.1f}% (Peak={peak_px_all:.0f} px/f) | Strokes={len(event_results)}",
            fontsize=10.0, fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(RES_DIR / f"{args.out_prefix}_diagnostic_sheet.png")
        plt.close(fig)

    out_mp4 = RES_DIR / f"{args.out_prefix}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    active_ev = None
    ptr = 0
    for t in range(N):
        while ptr < len(event_results) and event_results[ptr]["frame_offset"] - 10 <= t:
            active_ev = event_results[ptr]
            ptr += 1
        cur_impacts = [ev_i for ev_i in event_results if 0 <= (t - int(ev_i["frame_offset"])) <= 14]
        is_c = bool(court_mask[t])
        if not is_c:
            hud = [f"BWF Broadcast AI | t={args.start_sec+t/fps:5.1f}s | BROADCAST REPLAY / CLOSE-UP — TRACKING PAUSED"]
        else:
            if shuttle_state[t] == 1:
                st_lbl = "TRACKNETV3 LOCK" if use_tn else "IN_FLIGHT"
            elif shuttle_state[t] == 3:
                st_lbl = "OUT_OF_VIEW (OFF-SCREEN ^)"
            elif cont_active[t]:
                st_lbl = "STAGE_A_INPAINTED"
            else:
                st_lbl = "IDLE / OCCLUDED"

            if active_ev is not None and -10 <= (t - active_ev["frame_offset"]) <= 20:
                rel_s = "" if active_ev["track_reliability"] == "HIGH" else f" [{active_ev['track_reliability']}]"
                hud = [
                    f"BWF Broadcast AI | t={args.start_sec+t/fps:5.1f}s | {st_lbl} | #{active_ev['event_id']} ({active_ev['active_player']}){rel_s}",
                    f"Ensemble (E4+6+7+8) : {active_ev['ENS_pred']} ({active_ev['ENS_conf']*100:.1f}%)",
                    f"E0 (1D-CNN Base)    : {active_ev['E0_pred']} ({active_ev['E0_conf']*100:.1f}%)",
                    f"E4 (SE-ResTCN)      : {active_ev['E4_pred']} ({active_ev['E4_conf']*100:.0f}%) | E6: {active_ev['E6_pred']} ({active_ev['E6_conf']*100:.0f}%)",
                    f"E7 (BiLSTM)         : {active_ev['E7_pred']} ({active_ev['E7_conf']*100:.0f}%) | E8: {active_ev['E8_pred']} ({active_ev['E8_conf']*100:.0f}%)",
                ]
            else:
                hud = [f"BWF Broadcast AI | t={args.start_sec+t/fps:5.1f}s | Shuttle: {st_lbl} | Pose P0={p0_rate:.0f}% P1={p1_rate:.0f}%"]

        writer.write(
            draw_bwf_frame(
                frames_720[t], is_c, slots_all[t], cont_xy, cont_active, shuttle_xy, shuttle_state, oov_anchor_xy, t, hud,
                active_impacts=cur_impacts,
                hud_y_top=hud_y_top,
            )
        )
    writer.release()

    # Quantitative BWF Report JSON (All 8 Trained Checkpoints E0-E4, E6-E8 + Multimodal Ensemble!)
    n_ev = max(1, len(event_results))
    model_keys = [m for m in ("E0", "E1", "E2", "E3", "E4", "E6", "E7", "E8", "ENS") if event_results and event_results[0].get(f"{m}_pred", "N/A") != "N/A"]
    dists = {m: dict(Counter(r[f"{m}_pred"] for r in event_results)) for m in model_keys}
    per_model_summary = {}
    for m in model_keys:
        confs = [r[f"{m}_conf"] for r in event_results]
        per_model_summary[m] = {
            "class_dist": dists[m],
            "unique_classes": len(dists[m]),
            "net_kill_count": int(dists[m].get("Net Kill", 0)),
            "net_kill_pct": round(100.0 * dists[m].get("Net Kill", 0) / n_ev, 1),
            "mean_confidence": round(float(np.mean(confs)) if confs else 0.0, 4),
            "mean_cpu_ms": round(float(np.mean(lat_ms[m])) if lat_ms[m] else 0.0, 3),
        }
    pairwise_agreement = {}
    core_keys = [m for m in ("E0", "E4", "E6", "E7", "E8", "ENS") if m in model_keys]
    for i, m1 in enumerate(core_keys):
        for m2 in core_keys[i + 1 :]:
            ag = round(100.0 * sum(1 for r in event_results if r[f"{m1}_pred"] == r[f"{m2}_pred"]) / n_ev, 1)
            pairwise_agreement[f"{m1}_vs_{m2}_pct"] = ag

    report = {
        "version": "bwf_in_domain_2min_tracknetv3_stage_a" if use_tn else "bwf_in_domain_2min_broadcast",
        "shuttle_tracker": tracker_label,
        "video": str(args.video.name),
        "fps": round(fps, 3),
        "segment_sec": [args.start_sec, args.start_sec + args.duration],
        "frames_processed": N,
        "full_court_frames": int(court_mask.sum()),
        "full_court_pct": court_pct,
        "num_rally_segments": len(segments),
        "pose_stats": {"top_p0_pct": round(p0_rate, 2), "bottom_p1_pct": round(p1_rate, 2), "interp_slots": filled_slots},
        "shuttle_3state_stats": {
            "in_flight_frames": int(agg_diag["in_flight"]),
            "out_of_view_frames": int(agg_diag["out_of_view"]),
            "spikes_removed": int(agg_diag["spikes_removed"]),
            "stage_a_sanitized_gaps": sanitized_total,
            "peak_tracked_speed_px_per_frame": round(peak_px_all, 1),
            "direct_coverage_pct": direct_cov_court,
            "continuous_stage_a_coverage_pct": cont_cov_court,
        },
        "prediction_summary": {
            "active_rally_events": len(event_results),
            "rejected_idle_swings": rejected_idle,
            "per_model": per_model_summary,
            "pairwise_agreement": pairwise_agreement,
        },
        "events": event_results,
    }
    with open(RES_DIR / f"{args.out_prefix}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== BWF 2-Minute In-Domain Broadcast Summary ({time.perf_counter()-t_all0:.1f}s total) ===")
    for m in model_keys:
        s = per_model_summary[m]
        print(
            f"  {m:<3} | Unique={s['unique_classes']:2d} | NetKill={s['net_kill_pct']:5.1f}% | "
            f"Conf={s['mean_confidence']*100:5.1f}% | CPU={s['mean_cpu_ms']:5.2f}ms | {s['class_dist']}"
        )
    print("  Pairwise Agreement:", pairwise_agreement)
    print(f"[Complete] Saved {out_mp4}, results/{args.out_prefix}_report.json, and results/{args.out_prefix}_diagnostic_sheet.png.")


if __name__ == "__main__":
    main()
