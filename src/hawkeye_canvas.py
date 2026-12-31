"""
ERA 222 Deep Learning Final Project — 60-FPS BWF Broadcast 3D-Perspective Hawk-Eye Court (Streamlit CCv2)

Custom interactive HTML5 Canvas component built strictly with `st.components.v2.component()`:
  - Exact 3x3 projective homography (`cv2.getPerspectiveTransform`) mapping the physical
    6.10m x 13.40m regulation BWF badminton court into a real 1280x720 BWF World Tour
    rear-elevated broadcast camera perspective.
  - Painter's-order 3D depth layering:
      Arena Backdrop -> Perspective Court Mat & BWF Markings -> Far Player (P0, ankle-planted)
      -> 3D Rising Net Mesh (1.55m posts / 1.524m center, translucent grid + white top tape)
      -> Near Player (P1, ankle-planted, depth-scaled) -> Glowing Shuttle Comet Trail & Impact Ring.
  - Display-only 1-frame TrackNet TV-scoreboard glitch filter (e.g., ShuttleSet's (0.318, 0.062)
    outlier spikes) so the ground-truth trajectory stays true to the rally.
  - One-click toolbar toggle between `BWF Broadcast 3D` (default, aligned) and `Raw Tensor 2D`
    (unprojected dataset space for technical Q&A).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st

from infer import COCO_EDGES


# Regulation BWF court dimensions in meters (doubles outer court: 6.10m x 13.40m)
COURT_W_M = 6.10
COURT_L_M = 13.40

# Empirically calibrated 1280x720 BWF World Tour broadcast camera 4-corner court footprint
# Matches ShuttleSet's 20,668 real BWF impact coordinates (Net Shot median y=0.447, Clear/Smash y=0.17..0.51)
_BWF_SRC_CORNERS_M = np.array(
    [
        [0.0, 0.0],              # Far-Left
        [COURT_W_M, 0.0],        # Far-Right
        [COURT_W_M, COURT_L_M],  # Near-Right
        [0.0, COURT_L_M],        # Near-Left
    ],
    dtype=np.float32,
)
_BWF_DST_CORNERS_UV = np.array(
    [
        [0.305, 0.425],          # Far-Left in 16:9 normalized broadcast image
        [0.695, 0.425],          # Far-Right
        [0.835, 0.895],          # Near-Right
        [0.165, 0.895],          # Near-Left
    ],
    dtype=np.float32,
)
_H_METERS_TO_UV = cv2.getPerspectiveTransform(_BWF_SRC_CORNERS_M, _BWF_DST_CORNERS_UV)


def _project_meters_to_uv(pts_m: np.ndarray) -> np.ndarray:
    """Apply exact 3x3 projective homography from (X_m, Y_m) meters to (u, v) 16:9 broadcast UV."""
    arr = np.asarray(pts_m, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(arr, _H_METERS_TO_UV).reshape(-1, 2)
    return out


def _build_bwf_court_geometry() -> Dict[str, Any]:
    """Precompute exact 3D-projected regulation BWF court polygons, lines, and 3D net geometry."""
    # Regulation markings in meters:
    # X: 0.00 (L doubles), 0.46 (L singles), 3.05 (center), 5.64 (R singles), 6.10 (R doubles)
    # Y: 0.00 (far back), 0.76 (far doubles long service), 4.72 (far short service),
    #    6.70 (net), 8.68 (near short service), 12.64 (near doubles long service), 13.40 (near back)
    outer_quad = _project_meters_to_uv(_BWF_SRC_CORNERS_M)

    # Subtle green apron surrounding the court mat
    apron_m = np.array(
        [[-0.85, -0.95], [COURT_W_M + 0.85, -0.95], [COURT_W_M + 0.85, COURT_L_M + 0.85], [-0.85, COURT_L_M + 0.85]],
        dtype=np.float32,
    )
    apron_quad = _project_meters_to_uv(apron_m)

    line_segs_m = [
        # Outer doubles boundary
        ([0.0, 0.0], [6.10, 0.0]),
        ([6.10, 0.0], [6.10, 13.40]),
        ([6.10, 13.40], [0.0, 13.40]),
        ([0.0, 13.40], [0.0, 0.0]),
        # Singles sidelines
        ([0.46, 0.0], [0.46, 13.40]),
        ([5.64, 0.0], [5.64, 13.40]),
        # Doubles long service lines
        ([0.0, 0.76], [6.10, 0.76]),
        ([0.0, 12.64], [6.10, 12.64]),
        # Short service lines
        ([0.0, 4.72], [6.10, 4.72]),
        ([0.0, 8.68], [6.10, 8.68]),
        # Center service lines
        ([3.05, 0.0], [3.05, 4.72]),
        ([3.05, 8.68], [3.05, 13.40]),
    ]
    lines_uv = []
    for p0, p1 in line_segs_m:
        uv = _project_meters_to_uv(np.array([p0, p1], dtype=np.float32))
        lines_uv.append([round(float(uv[0, 0]), 4), round(float(uv[0, 1]), 4), round(float(uv[1, 0]), 4), round(float(uv[1, 1]), 4)])

    # 3D Net along Y = 6.70m, slightly outside doubles sidelines (posts at X=-0.06 and X=6.16)
    net_floor = _project_meters_to_uv(np.array([[-0.06, 6.70], [3.05, 6.70], [6.16, 6.70]], dtype=np.float32))
    # Net vertical height on 1280x720 broadcast view: posts 1.55m -> dv ≈ 0.118, center 1.524m -> dv ≈ 0.114
    net_top_l = [float(net_floor[0, 0]), float(net_floor[0, 1] - 0.118)]
    net_top_c = [float(net_floor[1, 0]), float(net_floor[1, 1] - 0.114)]
    net_top_r = [float(net_floor[2, 0]), float(net_floor[2, 1] - 0.118)]
    # Net lower tape sits 0.76m above floor (~half height)
    net_bot_l = [float(net_floor[0, 0]), float(net_floor[0, 1] - 0.056)]
    net_bot_c = [float(net_floor[1, 0]), float(net_floor[1, 1] - 0.054)]
    net_bot_r = [float(net_floor[2, 0]), float(net_floor[2, 1] - 0.056)]

    return {
        "apron": np.round(apron_quad, 4).tolist(),
        "outer": np.round(outer_quad, 4).tolist(),
        "lines": lines_uv,
        "net": {
            "floor_l": np.round(net_floor[0], 4).tolist(),
            "floor_r": np.round(net_floor[2], 4).tolist(),
            "top_l": [round(v, 4) for v in net_top_l],
            "top_c": [round(v, 4) for v in net_top_c],
            "top_r": [round(v, 4) for v in net_top_r],
            "bot_l": [round(v, 4) for v in net_bot_l],
            "bot_c": [round(v, 4) for v in net_bot_c],
            "bot_r": [round(v, 4) for v in net_bot_r],
        },
    }


_BWF_COURT_GEOM = _build_bwf_court_geometry()


def _detect_gt_outlier_spikes(shuttle_gt: np.ndarray, vis_gt: np.ndarray) -> np.ndarray:
    """
    Display-only detector for single-frame ShuttleSet TrackNet TV-scoreboard spikes
    (e.g., sudden 1-frame jump to (0.318, 0.062) and immediate return).
    Does NOT modify any model inputs — only prevents false green diagonal spikes on canvas.
    """
    T = len(shuttle_gt)
    is_spike = np.zeros((T,), dtype=np.uint8)
    valid_idx = np.flatnonzero(vis_gt > 0.5)
    if len(valid_idx) < 3:
        return is_spike

    for k in range(len(valid_idx)):
        t = int(valid_idx[k])
        # Known ShuttleSet scoreboard glitch corner check + neighbor jump check
        if 0 < k < len(valid_idx) - 1:
            tp, tn = int(valid_idx[k - 1]), int(valid_idx[k + 1])
            d_prev = float(np.linalg.norm(shuttle_gt[t] - shuttle_gt[tp]))
            d_next = float(np.linalg.norm(shuttle_gt[t] - shuttle_gt[tn]))
            d_span = float(np.linalg.norm(shuttle_gt[tn] - shuttle_gt[tp]))
            if d_prev > 0.20 and d_next > 0.20 and d_span < 0.14:
                is_spike[t] = 1
        elif k == 0 and len(valid_idx) >= 2:
            tn = int(valid_idx[1])
            if float(np.linalg.norm(shuttle_gt[t] - shuttle_gt[tn])) > 0.30 and shuttle_gt[t, 1] < 0.08:
                is_spike[t] = 1
        elif k == len(valid_idx) - 1 and len(valid_idx) >= 2:
            tp = int(valid_idx[-2])
            if float(np.linalg.norm(shuttle_gt[t] - shuttle_gt[tp])) > 0.30 and shuttle_gt[t, 1] < 0.08:
                is_spike[t] = 1
    return is_spike


def _project_player_skeletons(
    joints: np.ndarray,
    pos_filled: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build:
      1) `skel_bwf` (30, 2, 17, 2) + `feet_bwf` (30, 2, 2): exact 3x3 BWF homography foot projection
         with ankle-grounded, perspective-depth-scaled 16:9 broadcast skeletons.
      2) `skel_raw` (30, 2, 17, 2): unprojected ShuttleSet normalized tensor overlay for Raw mode.
      3) `pose_valid` (30, 2): 1 where raw joints are observed, 0 on broadcast pose-dropout frames.
         On display-only dropout frames (e.g., Clips 06 & 07), skeletons hold/interpolate smoothly
         from valid frames instead of collapsing onto a single floor pixel.
    """
    T = joints.shape[1]
    pts_all = joints.T.reshape(T, 2, 17, 2).copy()  # (T, 2, 17, 2)
    pose_valid = np.zeros((T, 2), dtype=np.uint8)
    for t in range(T):
        for p in range(2):
            if np.any(pts_all[t, p] != 0.0):
                pose_valid[t, p] = 1

    # Display-only pose interpolation/hold across all-zero broadcast pose-dropout frames
    for p in range(2):
        valid_ts = np.flatnonzero(pose_valid[:, p] > 0)
        if len(valid_ts) == 0 or len(valid_ts) == T:
            continue
        for t in range(T):
            if pose_valid[t, p] == 0:
                if t <= valid_ts[0]:
                    pts_all[t, p] = pts_all[valid_ts[0], p]
                elif t >= valid_ts[-1]:
                    pts_all[t, p] = pts_all[valid_ts[-1], p]
                else:
                    hi_pos = int(np.searchsorted(valid_ts, t))
                    t0, t1 = int(valid_ts[hi_pos - 1]), int(valid_ts[hi_pos])
                    alpha = (t - t0) / float(t1 - t0)
                    pts_all[t, p] = (1.0 - alpha) * pts_all[t0, p] + alpha * pts_all[t1, p]

    skel_bwf = np.zeros((T, 2, 17, 2), dtype=np.float32)
    feet_bwf = np.zeros((T, 2, 2), dtype=np.float32)
    skel_raw = np.zeros((T, 2, 17, 2), dtype=np.float32)

    for t in range(T):
        for p in range(2):
            anc = pos_filled[t, p]
            pts_p = pts_all[t, p]
            skel_raw[t, p] = pts_p * 0.22 + anc[None, :]

            # Map normalized court coords to meters
            x_m = float(np.clip((anc[0] - 0.22) / 0.56, -0.18, 1.18)) * COURT_W_M
            y_m = float(np.clip((anc[1] - 0.01) / 0.91, -0.10, 1.10)) * COURT_L_M
            foot_uv = _project_meters_to_uv(np.array([[x_m, y_m]], dtype=np.float32))[0]
            feet_bwf[t, p] = foot_uv

            # Perspective depth scale: far baseline (v≈0.43) -> smaller, near baseline (v≈0.89) -> larger
            depth_t = float(np.clip((foot_uv[1] - 0.425) / (0.895 - 0.425), 0.0, 1.15))
            scale_y = 0.205 + 0.145 * depth_t   # vertical height in normalized 720p space
            scale_x = scale_y * (9.0 / 16.0)    # true 16:9 pixel-square proportion!

            # Ground player's ankles directly onto foot_uv so feet rest on the court floor
            ankles = 0.5 * (pts_p[15] + pts_p[16])
            rel = pts_p - ankles[None, :]
            skel_bwf[t, p, :, 0] = foot_uv[0] + rel[:, 0] * scale_x
            skel_bwf[t, p, :, 1] = foot_uv[1] + rel[:, 1] * scale_y

    return skel_bwf, feet_bwf, skel_raw, pose_valid


_HAWKEYE_HTML = """
<div class="he-shell">
  <div class="he-topbar">
    <div class="he-hud-left">
      <span class="he-badge he-badge-live" id="he-frame-badge">FRAME 15 / 29</span>
      <span class="he-badge he-badge-state" id="he-obs-badge">OBSERVED</span>
      <span class="he-badge he-badge-speed" id="he-speed-badge">0.0 px/f</span>
    </div>
    <div class="he-mode-switch">
      <button type="button" class="he-mode-btn active" id="mode-bwf">BWF Broadcast 3D</button>
      <button type="button" class="he-mode-btn" id="mode-raw">Raw Tensor 2D</button>
    </div>
  </div>

  <div class="he-toggles-bar">
    <label class="he-chip"><input type="checkbox" id="tog-gt" checked /> <span class="dot dot-gt"></span>Ground Truth</label>
    <label class="he-chip"><input type="checkbox" id="tog-lin" checked /> <span class="dot dot-lin"></span>Linear Interp</label>
    <label class="he-chip"><input type="checkbox" id="tog-rec" checked /> <span class="dot dot-rec"></span>Pose-Guided Arc</label>
    <label class="he-chip"><input type="checkbox" id="tog-obs" checked /> <span class="dot dot-obs"></span>Observed Pts</label>
    <span class="he-spike-note" id="he-spike-note"></span>
  </div>

  <div class="he-canvas-wrap">
    <canvas id="he-canvas"></canvas>
  </div>

  <div class="he-timeline-wrap">
    <div class="he-timeline-meta">
      <span class="he-tl-title">30-Frame Visibility Timeline</span>
      <span class="he-tl-legend">
        <span class="tl-sw tl-obs"></span>Observed
        <span class="tl-sw tl-miss"></span>Blackout / Missing
        <span class="tl-sw tl-imp"></span>Impact (F15)
      </span>
    </div>
    <div class="he-timeline" id="he-timeline"></div>
  </div>

  <div class="he-controls">
    <div class="he-btn-group">
      <button type="button" class="he-btn he-btn-primary" id="btn-play">Pause</button>
      <button type="button" class="he-btn" id="btn-prev" title="Previous frame">-1</button>
      <button type="button" class="he-btn" id="btn-next" title="Next frame">+1</button>
      <button type="button" class="he-btn" id="btn-impact" title="Jump to impact frame 15">Impact (F15)</button>
    </div>
    <div class="he-speed-group">
      <span class="he-speed-lbl">Speed</span>
      <button type="button" class="he-btn he-spd" data-spd="0.25">0.25x</button>
      <button type="button" class="he-btn he-spd active" data-spd="0.5">0.5x</button>
      <button type="button" class="he-btn he-spd" data-spd="1.0">1x</button>
    </div>
    <div class="he-err-pill" id="he-err-pill">Linear 0.0px -> Ours 0.0px</div>
  </div>
</div>
"""

_HAWKEYE_CSS = """
.he-shell {
  font-family: var(--st-font, Inter, system-ui, -apple-system, sans-serif);
  color: var(--st-text-color, #F1F5F9);
  background: #0B1120;
  border: 1px solid #1E293B;
  border-radius: 12px;
  padding: 12px 14px;
  box-sizing: border-box;
  user-select: none;
}
.he-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.he-hud-left {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.he-badge {
  font-family: var(--st-code-font, "JetBrains Mono", monospace);
  font-size: 11px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 6px;
  letter-spacing: 0.03em;
}
.he-badge-live {
  background: rgba(56, 189, 248, 0.16);
  color: #7DD3FC;
  border: 1px solid rgba(56, 189, 248, 0.35);
}
.he-badge-state.obs {
  background: rgba(16, 185, 129, 0.16);
  color: #6EE7B7;
  border: 1px solid rgba(16, 185, 129, 0.38);
}
.he-badge-state.miss {
  background: rgba(244, 63, 94, 0.18);
  color: #FDA4AF;
  border: 1px solid rgba(244, 63, 94, 0.45);
}
.he-badge-speed {
  background: rgba(245, 158, 11, 0.14);
  color: #FCD34D;
  border: 1px solid rgba(245, 158, 11, 0.35);
}
.he-mode-switch {
  display: inline-flex;
  background: #0F172A;
  border: 1px solid #1E293B;
  border-radius: 8px;
  padding: 2px;
  gap: 2px;
}
.he-mode-btn {
  background: transparent;
  color: #94A3B8;
  border: none;
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.he-mode-btn.active {
  background: #0284C7;
  color: #FFFFFF;
}
.he-toggles-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}
.he-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  color: #CBD5E1;
  background: #111C2E;
  border: 1px solid #1E293B;
  border-radius: 999px;
  padding: 3px 9px;
  cursor: pointer;
}
.he-chip input {
  margin: 0;
  accent-color: #38BDF8;
  cursor: pointer;
}
.he-spike-note {
  margin-left: auto;
  font-size: 10.5px;
  color: #FCD34D;
  font-family: var(--st-code-font, "JetBrains Mono", monospace);
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}
.dot-gt { background: #4ADE80; }
.dot-lin { background: #94A3B8; }
.dot-rec { background: #38BDF8; }
.dot-obs { background: #F43F5E; }

.he-canvas-wrap {
  position: relative;
  width: 100%;
  height: 410px;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid #1E293B;
  background: #060D18;
}
#he-canvas {
  width: 100%;
  height: 100%;
  display: block;
}

.he-timeline-wrap {
  margin-top: 9px;
}
.he-timeline-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  color: #94A3B8;
  margin-bottom: 5px;
}
.he-tl-title { font-weight: 600; color: #CBD5E1; }
.he-tl-legend { display: inline-flex; align-items: center; gap: 8px; }
.tl-sw { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: -4px; }
.tl-obs { background: #10B981; }
.tl-miss { background: #F43F5E; }
.tl-imp { background: #FACC15; }

.he-timeline {
  display: grid;
  grid-template-columns: repeat(30, 1fr);
  gap: 3px;
  height: 22px;
}
.he-tl-cell {
  border-radius: 4px;
  cursor: pointer;
  position: relative;
  transition: transform 0.08s ease;
  opacity: 0.72;
}
.he-tl-cell.obs { background: #10B981; }
.he-tl-cell.miss { background: #F43F5E; }
.he-tl-cell.impact::after {
  content: "";
  position: absolute;
  inset: -2px;
  border: 1.5px solid #FACC15;
  border-radius: 5px;
  pointer-events: none;
}
.he-tl-cell.active {
  opacity: 1.0;
  transform: scaleY(1.18);
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.9);
  outline: 2px solid #FFFFFF;
  z-index: 2;
}

.he-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 9px;
}
.he-btn-group, .he-speed-group { display: flex; align-items: center; gap: 5px; }
.he-speed-lbl { font-size: 11px; color: #94A3B8; margin-right: 2px; }
.he-btn {
  background: #111C2E;
  color: #E2E8F0;
  border: 1px solid #334155;
  border-radius: 7px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.he-btn:hover { border-color: #38BDF8; color: #FFFFFF; }
.he-btn-primary { background: #0284C7; border-color: #38BDF8; color: #FFFFFF; min-width: 68px; }
.he-btn.active { background: rgba(56, 189, 248, 0.22); border-color: #38BDF8; color: #7DD3FC; }
.he-err-pill {
  font-family: var(--st-code-font, "JetBrains Mono", monospace);
  font-size: 11px;
  color: #6EE7B7;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.32);
  border-radius: 8px;
  padding: 4px 10px;
}
"""

_HAWKEYE_JS = """
const instances = new WeakMap();

export default function (component) {
  const { data, parentElement } = component;
  if (!data || !parentElement) return;

  const canvas = parentElement.querySelector("#he-canvas");
  const timelineEl = parentElement.querySelector("#he-timeline");
  const frameBadge = parentElement.querySelector("#he-frame-badge");
  const obsBadge = parentElement.querySelector("#he-obs-badge");
  const speedBadge = parentElement.querySelector("#he-speed-badge");
  const errPill = parentElement.querySelector("#he-err-pill");
  const spikeNote = parentElement.querySelector("#he-spike-note");
  const btnPlay = parentElement.querySelector("#btn-play");
  const btnPrev = parentElement.querySelector("#btn-prev");
  const btnNext = parentElement.querySelector("#btn-next");
  const btnImpact = parentElement.querySelector("#btn-impact");
  const modeBwfBtn = parentElement.querySelector("#mode-bwf");
  const modeRawBtn = parentElement.querySelector("#mode-raw");
  const speedBtns = Array.from(parentElement.querySelectorAll(".he-spd"));
  const togGt = parentElement.querySelector("#tog-gt");
  const togLin = parentElement.querySelector("#tog-lin");
  const togRec = parentElement.querySelector("#tog-rec");
  const togObs = parentElement.querySelector("#tog-obs");

  if (!canvas || !timelineEl) return;

  let st = instances.get(parentElement);
  if (!st) {
    st = {
      frame: 0,
      playing: true,
      speed: 0.5,
      viewMode: "bwf",
      lastTs: 0,
      accumMs: 0,
      rafId: null,
      data: null,
      clipSig: "",
      resizeObs: null,
      tlCells: [],
    };
    instances.set(parentElement, st);

    const drawSkeleton = (ctx, sk, edges, color, label, toX, toY, footUv, isBwf, isPoseValid) => {
      const ghost = isPoseValid === 0;
      // Subtle floor contact shadow under ankles in BWF 3D view
      if (isBwf && footUv) {
        ctx.save();
        ctx.fillStyle = ghost ? "rgba(0, 0, 0, 0.16)" : "rgba(0, 0, 0, 0.36)";
        ctx.beginPath();
        ctx.ellipse(toX(footUv[0]), toY(footUv[1]), 14, 4.5, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      ctx.save();
      if (ghost) {
        ctx.globalAlpha = 0.38;
        ctx.setLineDash([4, 3]);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = isBwf ? 2.5 : 2.1;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let e = 0; e < edges.length; e++) {
        const [a, b] = edges[e];
        ctx.moveTo(toX(sk[a][0]), toY(sk[a][1]));
        ctx.lineTo(toX(sk[b][0]), toY(sk[b][1]));
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = color;
      for (let j = 0; j < sk.length; j++) {
        ctx.beginPath();
        ctx.arc(toX(sk[j][0]), toY(sk[j][1]), j === 0 ? 4.3 : 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      // Highlight racket wrists (joints 9 & 10)
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.2;
      for (const wIdx of [9, 10]) {
        ctx.beginPath();
        ctx.arc(toX(sk[wIdx][0]), toY(sk[wIdx][1]), 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Player tag above head (notes held ghost pose during raw dataset pose dropout)
      ctx.globalAlpha = 1.0;
      const tagText = ghost ? `${label} · DROPOUT` : label;
      const tagW = ghost ? 104 : 50;
      const tx = toX(sk[0][0]);
      const ty = toY(sk[0][1]) - 13;
      ctx.font = "700 9.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = ghost ? "rgba(127, 29, 29, 0.85)" : "rgba(11, 17, 32, 0.82)";
      ctx.fillRect(tx - tagW * 0.5, ty - 9, tagW, 13);
      ctx.fillStyle = ghost ? "#FCA5A5" : color;
      ctx.fillText(tagText, tx, ty + 1);
      ctx.restore();
    };

    const draw3DNet = (ctx, net, toX, toY) => {
      const fl = [toX(net.floor_l[0]), toY(net.floor_l[1])];
      const fr = [toX(net.floor_r[0]), toY(net.floor_r[1])];
      const tl = [toX(net.top_l[0]), toY(net.top_l[1])];
      const tc = [toX(net.top_c[0]), toY(net.top_c[1])];
      const tr = [toX(net.top_r[0]), toY(net.top_r[1])];
      const bl = [toX(net.bot_l[0]), toY(net.bot_l[1])];
      const bc = [toX(net.bot_c[0]), toY(net.bot_c[1])];
      const br = [toX(net.bot_r[0]), toY(net.bot_r[1])];

      ctx.save();
      // Floor shadow line under net
      ctx.strokeStyle = "rgba(0,0,0,0.35)";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(fl[0], fl[1]);
      ctx.lineTo(fr[0], fr[1]);
      ctx.stroke();

      // Translucent net mesh body
      ctx.fillStyle = "rgba(15, 23, 42, 0.34)";
      ctx.beginPath();
      ctx.moveTo(tl[0], tl[1]);
      ctx.quadraticCurveTo(tc[0], tc[1], tr[0], tr[1]);
      ctx.lineTo(br[0], br[1]);
      ctx.quadraticCurveTo(bc[0], bc[1], bl[0], bl[1]);
      ctx.closePath();
      ctx.fill();

      // Fine vertical & horizontal mesh strings
      ctx.strokeStyle = "rgba(226, 232, 240, 0.22)";
      ctx.lineWidth = 0.8;
      const nCols = 22;
      for (let i = 1; i < nCols; i++) {
        const u = i / nCols;
        const dip = 4 * u * (1 - u);
        const xTop = tl[0] + (tr[0] - tl[0]) * u;
        const yTop = tl[1] + (tr[1] - tl[1]) * u + (tc[1] - 0.5 * (tl[1] + tr[1])) * dip;
        const yBot = bl[1] + (br[1] - bl[1]) * u + (bc[1] - 0.5 * (bl[1] + br[1])) * dip;
        ctx.beginPath();
        ctx.moveTo(xTop, yTop);
        ctx.lineTo(xTop, yBot);
        ctx.stroke();
      }
      for (let r = 1; r <= 3; r++) {
        const v = r / 4;
        ctx.beginPath();
        ctx.moveTo(tl[0], tl[1] + (bl[1] - tl[1]) * v);
        ctx.quadraticCurveTo(tc[0], tc[1] + (bc[1] - tc[1]) * v, tr[0], tr[1] + (br[1] - tr[1]) * v);
        ctx.stroke();
      }

      // White BWF top tape
      ctx.strokeStyle = "#F8FAFC";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(tl[0], tl[1]);
      ctx.quadraticCurveTo(tc[0], tc[1], tr[0], tr[1]);
      ctx.stroke();

      // Vertical net posts (dark metallic + golden cap)
      ctx.strokeStyle = "#94A3B8";
      ctx.lineWidth = 3.0;
      ctx.beginPath();
      ctx.moveTo(fl[0], fl[1]); ctx.lineTo(tl[0], tl[1]);
      ctx.moveTo(fr[0], fr[1]); ctx.lineTo(tr[0], tr[1]);
      ctx.stroke();
      ctx.fillStyle = "#FACC15";
      ctx.beginPath();
      ctx.arc(tl[0], tl[1], 3.2, 0, Math.PI * 2);
      ctx.arc(tr[0], tr[1], 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    const draw = () => {
      const d = st.data;
      if (!d) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.round(rect.width * dpr);
      const ch = Math.round(rect.height * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const ctx = canvas.getContext("2d");
      ctx.save();
      ctx.scale(dpr, dpr);
      const W = rect.width;
      const H = rect.height;

      const isBwf = st.viewMode === "bwf";

      // Coordinate projection onto Canvas:
      // BWF Broadcast 3D preserves true 16:9 TV frame (1280x720) inside the canvas!
      let toX, toY;
      if (isBwf) {
        const pad = 10;
        const aspect = 16.0 / 9.0;
        let vw = W - pad * 2;
        let vh = vw / aspect;
        if (vh > H - pad * 2) {
          vh = H - pad * 2;
          vw = vh * aspect;
        }
        const ox = (W - vw) * 0.5;
        const oy = (H - vh) * 0.5;
        toX = (u) => ox + u * vw;
        toY = (v) => oy + v * vh;
      } else {
        const pad = 18;
        const scale = Math.min(W - pad * 2, H - pad * 2);
        const ox = (W - scale) * 0.5;
        const oy = (H - scale) * 0.5;
        toX = (u) => ox + u * scale;
        toY = (v) => oy + v * scale;
      }

      // 1. Arena Background
      const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
      bgGrad.addColorStop(0, "#050B16");
      bgGrad.addColorStop(0.45, "#0B1528");
      bgGrad.addColorStop(1, "#07101E");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, W, H);

      if (isBwf) {
        // Subtle stadium upper horizon / LED sponsor board strip
        const g = d.court_geom;
        const horizonY = toY(0.39);
        ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
        ctx.fillRect(toX(0.02), horizonY - 18, toX(0.98) - toX(0.02), 18);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(toX(0.02), horizonY);
        ctx.lineTo(toX(0.98), horizonY);
        ctx.stroke();
        ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
        ctx.font = "700 9px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("BWF BROADCAST 16:9 CAMERA PERSPECTIVE  ·  HAWK-EYE TELEMETRY", toX(0.50), horizonY - 6);

        // Court outer dark-teal arena apron
        ctx.fillStyle = "#082F2A";
        ctx.beginPath();
        g.apron.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(toX(pt[0]), toY(pt[1]));
          else ctx.lineTo(toX(pt[0]), toY(pt[1]));
        });
        ctx.closePath();
        ctx.fill();

        // Regulation BWF Emerald Mat (perspective trapezoid)
        const matGrad = ctx.createLinearGradient(0, toY(0.425), 0, toY(0.895));
        matGrad.addColorStop(0, "#047857");
        matGrad.addColorStop(0.5, "#059669");
        matGrad.addColorStop(1, "#047857");
        ctx.fillStyle = matGrad;
        ctx.beginPath();
        g.outer.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(toX(pt[0]), toY(pt[1]));
          else ctx.lineTo(toX(pt[0]), toY(pt[1]));
        });
        ctx.closePath();
        ctx.fill();

        // Perspective BWF White Markings
        ctx.strokeStyle = "rgba(248, 250, 252, 0.78)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (const seg of g.lines) {
          ctx.moveTo(toX(seg[0]), toY(seg[1]));
          ctx.lineTo(toX(seg[2]), toY(seg[3]));
        }
        ctx.stroke();
      } else {
        // Raw Tensor 2D inspection grid
        ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
        ctx.lineWidth = 1;
        for (let k = 1; k < 10; k++) {
          const v = k / 10;
          ctx.beginPath();
          ctx.moveTo(toX(v), toY(0)); ctx.lineTo(toX(v), toY(1));
          ctx.moveTo(toX(0), toY(v)); ctx.lineTo(toX(1), toY(v));
          ctx.stroke();
        }
        ctx.strokeStyle = "rgba(250, 204, 21, 0.5)";
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(toX(0.20), toY(0.50)); ctx.lineTo(toX(0.80), toY(0.50));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(148, 163, 184, 0.7)";
        ctx.font = "600 10px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("RAW SHUTTLESET TENSOR SPACE [0..1] x [0..1]", toX(0.03), toY(0.05));
      }

      const t = st.frame;
      const edges = d.edges;
      const skels = isBwf ? d.skel_bwf : d.skel_raw;

      // 2. Painter's Depth Order: Far Player (P0) -> 3D Net -> Near Player (P1)
      const pvT = d.pose_valid ? d.pose_valid[t] : [1, 1];
      drawSkeleton(ctx, skels[t][0], edges, "#60A5FA", "TOP (P0)", toX, toY, d.feet_bwf[t][0], isBwf, pvT[0]);
      if (isBwf) {
        draw3DNet(ctx, d.court_geom.net, toX, toY);
      }
      drawSkeleton(ctx, skels[t][1], edges, "#FB923C", "BOT (P1)", toX, toY, d.feet_bwf[t][1], isBwf, pvT[1]);

      // Helper for polylines (skips vis=0 or flagged GT outlier spikes when desired)
      const drawPath = (pts, visMask, spikeMask, color, width, dash, alpha) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.globalAlpha = alpha;
        if (dash) ctx.setLineDash(dash);
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < pts.length; i++) {
          if ((visMask && visMask[i] < 0.5) || (spikeMask && spikeMask[i] > 0.5)) {
            started = false;
            continue;
          }
          const px = toX(pts[i][0]);
          const py = toY(pts[i][1]);
          if (!started) {
            ctx.moveTo(px, py);
            started = true;
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
        ctx.restore();
      };

      // 3. Trajectories (in exact 16:9 BWF camera UV space!)
      const spikeMask = isBwf ? d.gt_spikes : null;
      if (togGt && togGt.checked) {
        drawPath(d.shuttle_gt, d.vis_gt, spikeMask, "#4ADE80", 2.0, [5, 4], 0.85);
        // Subtle indicator for any filtered TrackNet TV-scoreboard glitch point
        if (isBwf && d.gt_spikes) {
          for (let i = 0; i < d.gt_spikes.length; i++) {
            if (d.gt_spikes[i] > 0.5) {
              const sx = toX(d.shuttle_gt[i][0]);
              const sy = toY(d.shuttle_gt[i][1]);
              ctx.save();
              ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
              ctx.lineWidth = 1.4;
              ctx.beginPath();
              ctx.arc(sx, sy, 5, 0, Math.PI * 2);
              ctx.stroke();
              ctx.fillStyle = "rgba(250, 204, 21, 0.72)";
              ctx.font = "600 9px Inter, sans-serif";
              ctx.fillText(`GT Spike (F${i})`, sx + 8, sy + 3);
              ctx.restore();
            }
          }
        }
      }
      if (togLin && togLin.checked) {
        drawPath(d.shuttle_linear, null, null, "#CBD5E1", 1.7, [2, 4], 0.65);
      }
      if (togRec && togRec.checked) {
        drawPath(d.shuttle_recovered, null, null, "#38BDF8", 1.8, null, 0.28);
        const trail = d.shuttle_recovered.slice(0, t + 1);
        drawPath(trail, null, null, "#22D3EE", 7.0, null, 0.26);
        drawPath(trail, null, null, "#38BDF8", 3.5, null, 0.88);
        drawPath(trail, null, null, "#FFFFFF", 1.5, null, 0.96);
      }

      // 4. Surviving Observed Points (red X)
      if (togObs && togObs.checked) {
        ctx.strokeStyle = "#F43F5E";
        ctx.lineWidth = 2.0;
        for (let i = 0; i < d.shuttle_deg.length; i++) {
          if (d.vis_sim[i] > 0.5 && !(isBwf && d.gt_spikes && d.gt_spikes[i] > 0.5)) {
            const ox = toX(d.shuttle_deg[i][0]);
            const oy = toY(d.shuttle_deg[i][1]);
            ctx.beginPath();
            ctx.moveTo(ox - 4, oy - 4); ctx.lineTo(ox + 4, oy + 4);
            ctx.moveTo(ox + 4, oy - 4); ctx.lineTo(ox - 4, oy + 4);
            ctx.stroke();
          }
        }
      }

      // 5. Impact-Frame Shockwave Ring (frames 13..17)
      const curRec = d.shuttle_recovered[t];
      const bx = toX(curRec[0]);
      const by = toY(curRec[1]);
      if (t >= 13 && t <= 17) {
        const phase = (t - 13) / 4.0;
        const rad = 11 + phase * 18;
        ctx.save();
        ctx.strokeStyle = "#FACC15";
        ctx.lineWidth = 2.2;
        ctx.globalAlpha = 0.9 - phase * 0.55;
        ctx.beginPath();
        ctx.arc(bx, by, rad, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "#FACC15";
        ctx.font = "700 10px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("IMPACT", bx + rad + 5, by + 3);
        ctx.restore();
      }

      // 6. Current Shuttlecock Beacon
      ctx.save();
      ctx.shadowColor = "#FACC15";
      ctx.shadowBlur = 14;
      ctx.fillStyle = "#FACC15";
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(bx, by, 6.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      if (togGt && togGt.checked && d.vis_gt[t] > 0.5 && !(isBwf && d.gt_spikes && d.gt_spikes[t] > 0.5)) {
        const gx = toX(d.shuttle_gt[t][0]);
        const gy = toY(d.shuttle_gt[t][1]);
        ctx.strokeStyle = "#4ADE80";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(gx, gy, 5.0, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.restore();

      const isObs = d.vis_sim[t] > 0.5;
      frameBadge.textContent = `FRAME ${String(t).padStart(2, "0")} / 29${t === 15 ? " · IMPACT" : ""}`;
      obsBadge.textContent = isObs ? "OBSERVED" : "STAGE-A RECOVERED";
      obsBadge.className = "he-badge he-badge-state " + (isObs ? "obs" : "miss");
      speedBadge.textContent = `${d.shuttle_speed_px[t].toFixed(1)} px/f`;

      for (let i = 0; i < st.tlCells.length; i++) {
        st.tlCells[i].classList.toggle("active", i === t);
      }
    };

    st.draw = draw;

    const tick = (ts) => {
      if (!st.lastTs) st.lastTs = ts;
      const dt = ts - st.lastTs;
      st.lastTs = ts;
      if (st.playing && st.data) {
        const frameMs = 1000.0 / (30.0 * st.speed);
        st.accumMs += dt;
        if (st.accumMs >= frameMs) {
          const steps = Math.min(3, Math.floor(st.accumMs / frameMs));
          st.accumMs -= steps * frameMs;
          st.frame = (st.frame + steps) % 30;
          st.draw();
        }
      }
      st.rafId = requestAnimationFrame(tick);
    };
    st.rafId = requestAnimationFrame(tick);

    st.resizeObs = new ResizeObserver(() => st.draw());
    st.resizeObs.observe(canvas);

    modeBwfBtn.onclick = () => {
      st.viewMode = "bwf";
      modeBwfBtn.classList.add("active");
      modeRawBtn.classList.remove("active");
      st.draw();
    };
    modeRawBtn.onclick = () => {
      st.viewMode = "raw";
      modeRawBtn.classList.add("active");
      modeBwfBtn.classList.remove("active");
      st.draw();
    };

    btnPlay.onclick = () => {
      st.playing = !st.playing;
      btnPlay.textContent = st.playing ? "Pause" : "Play";
    };
    btnPrev.onclick = () => {
      st.playing = false;
      btnPlay.textContent = "Play";
      st.frame = (st.frame + 29) % 30;
      st.draw();
    };
    btnNext.onclick = () => {
      st.playing = false;
      btnPlay.textContent = "Play";
      st.frame = (st.frame + 1) % 30;
      st.draw();
    };
    btnImpact.onclick = () => {
      st.playing = false;
      btnPlay.textContent = "Play";
      st.frame = 15;
      st.draw();
    };
    speedBtns.forEach((b) => {
      b.onclick = () => {
        st.speed = parseFloat(b.dataset.spd || "0.5");
        speedBtns.forEach((x) => x.classList.toggle("active", x === b));
      };
    });
    [togGt, togLin, togRec, togObs].forEach((el) => {
      if (el) el.onchange = () => st.draw();
    });
  }

  st.data = data;
  errPill.textContent = `720p Err: Linear ${data.meta.lin_err_px.toFixed(1)}px -> Ours ${data.meta.rec_err_px.toFixed(1)}px (${data.meta.obs_count}/30 obs)`;
  spikeNote.textContent = data.meta.gt_spike_count > 0
    ? `Filtered ${data.meta.gt_spike_count} raw TrackNet glitch frame(s) for display`
    : "";

  const newSig = `${data.meta.clip_id}_${data.vis_sim.join("")}`;
  if (st.clipSig !== newSig) {
    st.clipSig = newSig;
    timelineEl.innerHTML = "";
    st.tlCells = [];
    for (let i = 0; i < 30; i++) {
      const cell = document.createElement("div");
      const obs = data.vis_sim[i] > 0.5;
      cell.className = `he-tl-cell ${obs ? "obs" : "miss"}${i === 15 ? " impact" : ""}`;
      cell.title = `Frame ${i}: ${obs ? "Observed" : "Missing (Recovered by Stage A)"}`;
      cell.onclick = () => {
        st.playing = false;
        btnPlay.textContent = "Play";
        st.frame = i;
        st.draw();
      };
      timelineEl.appendChild(cell);
      st.tlCells.push(cell);
    }
  }
  st.draw();

  return () => {
    const inst = instances.get(parentElement);
    if (inst) {
      if (inst.rafId) cancelAnimationFrame(inst.rafId);
      if (inst.resizeObs) inst.resizeObs.disconnect();
      instances.delete(parentElement);
    }
  };
}
"""

_HAWKEYE_COURT = st.components.v2.component(
    "badminton_hawkeye_court",
    html=_HAWKEYE_HTML,
    css=_HAWKEYE_CSS,
    js=_HAWKEYE_JS,
)


def render_hawkeye_court(
    *,
    joints: np.ndarray,
    res: Dict[str, Any],
    clip_id: str,
    key: str = "hawkeye_court",
) -> None:
    """Serialize 3D-projected BWF skeletons & trajectories and mount the 60-FPS CCv2 court."""
    skel_bwf, feet_bwf, skel_raw, pose_valid = _project_player_skeletons(joints, res["pos_filled"])
    gt_spikes = _detect_gt_outlier_spikes(res["shuttle_gt"], res["vis_gt"])

    payload = {
        "court_geom": _BWF_COURT_GEOM,
        "edges": COCO_EDGES,
        "skel_bwf": np.round(skel_bwf, 4).tolist(),
        "feet_bwf": np.round(feet_bwf, 4).tolist(),
        "skel_raw": np.round(skel_raw, 4).tolist(),
        "pose_valid": pose_valid.tolist(),
        "shuttle_gt": np.round(res["shuttle_gt"], 4).tolist(),
        "vis_gt": [int(v > 0.5) for v in res["vis_gt"]],
        "gt_spikes": [int(v) for v in gt_spikes],
        "shuttle_deg": np.round(res["shuttle_deg"], 4).tolist(),
        "vis_sim": [int(v > 0.5) for v in res["vis_sim"]],
        "shuttle_linear": np.round(res["shuttle_linear"], 4).tolist(),
        "shuttle_recovered": np.round(res["shuttle_recovered"], 4).tolist(),
        "shuttle_speed_px": np.round(res["shuttle_speed_px"], 2).tolist(),
        "meta": {
            "clip_id": clip_id,
            "lin_err_px": float(res["linear_metrics"]["mean_pixel_err_720p"]),
            "rec_err_px": float(res["recovered_metrics"]["mean_pixel_err_720p"]),
            "obs_count": int(np.sum(res["vis_sim"] > 0.5)),
            "gt_spike_count": int(gt_spikes.sum()),
        },
    }

    _HAWKEYE_COURT(
        data=payload,
        key=key,
        width="stretch",
        height=575,
    )
