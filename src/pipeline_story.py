"""
ERA 222 Deep Learning Final Project — Scrollable Visual Animated "Pipeline Story" (Start to Finish)

Designed for the 10-minute presentation to the lecturer:
  - 7 spacious, full-width scrollable stages (one clear story beat per screen)
  - Each stage pairs a custom 60-FPS HTML5 Canvas animation (via Streamlit CCv2
    `st.components.v2.component`) on the left with structured engineering explanations,
    tensor shapes, anti-leakage safeguards, and verified metrics on the right.
"""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st


_SCENE_HTML = """
<div class="ps-card">
  <div class="ps-hdr">
    <span class="ps-pill" id="ps-step">STAGE</span>
    <span class="ps-sub" id="ps-caption"></span>
  </div>
  <div class="ps-wrap">
    <canvas id="ps-canvas"></canvas>
  </div>
</div>
"""

_SCENE_CSS = """
.ps-card {
  font-family: var(--st-font, Inter, system-ui, sans-serif);
  background: #08101E;
  border: 1px solid #1E293B;
  border-radius: 12px;
  padding: 10px 12px;
  box-sizing: border-box;
  user-select: none;
}
.ps-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.ps-pill {
  font-family: var(--st-code-font, "JetBrains Mono", monospace);
  font-size: 11px;
  font-weight: 700;
  color: #7DD3FC;
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.35);
  border-radius: 6px;
  padding: 2px 8px;
}
.ps-sub {
  font-size: 11px;
  color: #94A3B8;
}
.ps-wrap {
  width: 100%;
  height: 295px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #1E293B;
  background: #050B16;
}
#ps-canvas {
  width: 100%;
  height: 100%;
  display: block;
}
"""

_SCENE_JS = """
const instMap = new WeakMap();

export default function (component) {
  const { data, parentElement } = component;
  if (!data || !parentElement) return;

  const canvas = parentElement.querySelector("#ps-canvas");
  const stepEl = parentElement.querySelector("#ps-step");
  const capEl = parentElement.querySelector("#ps-caption");
  if (!canvas) return;

  stepEl.textContent = data.badge || "STAGE";
  capEl.textContent = data.caption || "";

  let st = instMap.get(parentElement);
  if (!st) {
    st = { scene: data.scene, raf: null, t0: performance.now(), ro: null };
    instMap.set(parentElement, st);

    const drawBox = (ctx, x, y, w, h, title, sub, fill, stroke) => {
      ctx.save();
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#F8FAFC";
      ctx.font = "700 11.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(title, x + w * 0.5, y + h * 0.44);
      if (sub) {
        ctx.fillStyle = "#94A3B8";
        ctx.font = "500 10px Inter, sans-serif";
        ctx.fillText(sub, x + w * 0.5, y + h * 0.72);
      }
      ctx.restore();
    };

    const drawArrow = (ctx, x0, y0, x1, y1, color, pulsePhase) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      const ang = Math.atan2(y1 - y0, x1 - x0);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 7 * Math.cos(ang - 0.45), y1 - 7 * Math.sin(ang - 0.45));
      ctx.lineTo(x1 - 7 * Math.cos(ang + 0.45), y1 - 7 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
      if (pulsePhase !== undefined) {
        const px = x0 + (x1 - x0) * pulsePhase;
        const py = y0 + (y1 - y0) * pulsePhase;
        ctx.fillStyle = "#FFFFFF";
        ctx.shadowColor = color;
        ctx.shadowBlur = 8;
        ctx.beginPath();
        ctx.arc(px, py, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    const drawMiniSkeleton = (ctx, cx, cy, scale, color, swingPhase) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2.2;
      ctx.lineCap = "round";
      const s = scale;
      const armAng = -1.2 + Math.sin(swingPhase) * 0.85;
      // Head, torso, legs, swinging racket arm
      ctx.beginPath();
      ctx.arc(cx, cy - 28 * s, 5.5 * s, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(cx, cy - 22 * s); ctx.lineTo(cx, cy + 4 * s);
      ctx.moveTo(cx, cy + 4 * s); ctx.lineTo(cx - 10 * s, cy + 28 * s);
      ctx.moveTo(cx, cy + 4 * s); ctx.lineTo(cx + 10 * s, cy + 28 * s);
      // Left arm
      ctx.moveTo(cx, cy - 16 * s); ctx.lineTo(cx - 14 * s, cy - 4 * s);
      // Right swinging arm + racket
      const ex = cx + Math.cos(armAng) * 14 * s;
      const ey = cy - 16 * s + Math.sin(armAng) * 14 * s;
      const wx = ex + Math.cos(armAng - 0.3) * 12 * s;
      const wy = ey + Math.sin(armAng - 0.3) * 12 * s;
      ctx.moveTo(cx, cy - 16 * s); ctx.lineTo(ex, ey); ctx.lineTo(wx, wy);
      ctx.stroke();
      // Keypoint dots
      ctx.fillStyle = "#F8FAFC";
      for (const [jx, jy] of [[cx, cy - 16 * s], [cx, cy + 4 * s], [ex, ey], [wx, wy], [cx - 10 * s, cy + 28 * s], [cx + 10 * s, cy + 28 * s]]) {
        ctx.beginPath();
        ctx.arc(jx, jy, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    const render = (now) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 10 && rect.height > 10) {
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
        const sec = (now - st.t0) * 0.001;
        const cyc = (sec % 4.0) / 4.0;

        // Clean dark canvas backdrop
        ctx.fillStyle = "#060D1A";
        ctx.fillRect(0, 0, W, H);

        if (st.scene === "yolo_deglare") {
          // Scene 1: Raw Glare Frame -> Optical De-Glaring + YOLO11n-Pose (480px + 320px Zoom)
          const fx = 16, fy = 22, fw = W * 0.56, fh = H - 44;
          ctx.fillStyle = "#0D2420";
          ctx.strokeStyle = "#1E293B";
          ctx.lineWidth = 1.4;
          ctx.fillRect(fx, fy, fw, fh);
          ctx.strokeRect(fx, fy, fw, fh);

          // Perspective mini court inside video frame
          ctx.fillStyle = "#047857";
          ctx.beginPath();
          ctx.moveTo(fx + fw * 0.28, fy + fh * 0.44);
          ctx.lineTo(fx + fw * 0.72, fy + fh * 0.44);
          ctx.lineTo(fx + fw * 0.88, fy + fh * 0.92);
          ctx.lineTo(fx + fw * 0.12, fy + fh * 0.92);
          ctx.closePath();
          ctx.fill();

          // Animated de-glare scan wipe
          const wipeX = fx + fw * ((sec * 0.25) % 1.0);
          ctx.fillStyle = "rgba(255, 255, 255, 0.22)";
          ctx.fillRect(wipeX, fy, fx + fw - wipeX, fh * 0.45);
          ctx.strokeStyle = "#38BDF8";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(wipeX, fy); ctx.lineTo(wipeX, fy + fh);
          ctx.stroke();

          // Far-court zoom assist box around P0
          const p0x = fx + fw * 0.44, p0y = fy + fh * 0.45;
          ctx.strokeStyle = "#38BDF8";
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(p0x - 28, p0y - 34, 56, 66);
          ctx.setLineDash([]);
          drawMiniSkeleton(ctx, p0x, p0y, 0.75, "#60A5FA", sec * 2.5);

          // Near player P1 bbox + skeleton
          const p1x = fx + fw * 0.58, p1y = fy + fh * 0.73;
          ctx.strokeStyle = "#FB923C";
          ctx.strokeRect(p1x - 28, p1y - 42, 56, 82);
          drawMiniSkeleton(ctx, p1x, p1y, 1.05, "#FB923C", sec * 2.5 + 1.8);

          ctx.fillStyle = "#7DD3FC";
          ctx.font = "700 10px Inter, sans-serif";
          ctx.fillText("RETINEX DE-GLARE + YOLO11n-POSE", fx + 8, fy + 15);

          // Output tensor cards on right
          const rx = fx + fw + 26, rw = W - rx - 16;
          drawArrow(ctx, fx + fw + 4, H * 0.30, rx - 4, H * 0.26, "#60A5FA", cyc);
          drawArrow(ctx, fx + fw + 4, H * 0.55, rx - 4, H * 0.54, "#10B981", (cyc + 0.3) % 1);
          drawArrow(ctx, fx + fw + 4, H * 0.78, rx - 4, H * 0.80, "#F59E0B", (cyc + 0.6) % 1);

          drawBox(ctx, rx, 26, rw, 58, "joints (68, 30)", "2 players x 17 COCO x (x,y)", "#0F1D32", "#60A5FA");
          drawBox(ctx, rx, 114, rw, 58, "pos (30, 2, 2)", "Court floor positions", "#0B2420", "#10B981");
          drawBox(ctx, rx, 202, rw, 58, "shuttle (30, 2)", "16:9 trajectory + vis mask", "#251B0C", "#F59E0B");
        } else if (st.scene === "tracking_v6") {
          // Scene 2: 4-State Real-Video Shuttle Tracking (IN_FLIGHT, OUT_OF_VIEW, Blur Guard, Stage A)
          const pad = 20;
          ctx.strokeStyle = "#334155";
          ctx.setLineDash([5, 4]);
          ctx.strokeRect(pad, 40, W - pad * 2, H - 72);
          ctx.setLineDash([]);
          ctx.fillStyle = "#94A3B8";
          ctx.font = "700 10px Inter, sans-serif";
          ctx.fillText("CAMERA SCREEN TOP BORDER (y = 0)  —  OFF-SCREEN ZONE ABOVE", pad + 8, 32);

          // Parabolic trajectory going above ceiling and re-entering
          const pts = [];
          for (let i = 0; i <= 40; i++) {
            const u = i / 40;
            const x = pad + 20 + u * (W - pad * 2 - 40);
            const y = H - 62 - Math.sin(u * Math.PI) * (H - 36);
            pts.push([x, y]);
          }
          // Draw full faint physics arc
          ctx.strokeStyle = "rgba(56,189,248,0.28)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
          ctx.stroke();

          // Highlight blurred racket impact zone near start
          ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
          ctx.strokeStyle = "rgba(244, 63, 94, 0.55)";
          ctx.beginPath();
          ctx.arc(pts[5][0], pts[5][1], 24, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#FDA4AF";
          ctx.font = "700 9.5px Inter, sans-serif";
          ctx.fillText("Racket Blur Masked", pts[5][0] - 42, pts[5][1] + 38);

          // Animated shuttle along arc
          const idx = Math.floor(cyc * (pts.length - 1));
          const [sx, sy] = pts[idx];
          const isOff = sy < 40;
          const isBlur = idx >= 3 && idx <= 7;

          // Draw visible trail segments
          for (let i = 1; i <= idx; i++) {
            if (pts[i][1] < 40) continue;
            ctx.strokeStyle = (i >= 3 && i <= 7) ? "#10B981" : "#38BDF8";
            ctx.lineWidth = 3.0;
            ctx.beginPath();
            ctx.moveTo(pts[i - 1][0], Math.max(40, pts[i - 1][1]));
            ctx.lineTo(pts[i][0], pts[i][1]);
            ctx.stroke();
          }

          if (isOff) {
            ctx.fillStyle = "#F59E0B";
            ctx.font = "700 11px Inter, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("STATE 3: OUT_OF_VIEW (PAUSED — ZERO HALLUCINATION)", sx, 58);
            ctx.beginPath();
            ctx.arc(sx, 40, 6, 0, Math.PI * 2);
            ctx.fill();
          } else {
            ctx.fillStyle = isBlur ? "#10B981" : "#FACC15";
            ctx.shadowColor = ctx.fillStyle;
            ctx.shadowBlur = 12;
            ctx.beginPath();
            ctx.arc(sx, sy, 6, 0, Math.PI * 2);
            ctx.fill();
            ctx.shadowBlur = 0;
            ctx.fillStyle = "#F8FAFC";
            ctx.font = "700 10px Inter, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(isBlur ? "STAGE-A INTERPOLATED" : "STATE 1: IN_FLIGHT", sx, sy - 12);
          }
        } else if (st.scene === "dataset_split") {
          // Scene 3: Leak-Free 40-Match Split (30 Train / 5 Val / 5 Locked Test) + Mask-Aware Resample
          drawBox(ctx, 16, 28, 128, 72, "ShuttleSet Raw", "32,203 clips · 40 matches", "#111C2E", "#38BDF8");
          drawBox(ctx, 16, 134, 128, 58, "Strip Top_/Bot_", "Zero label-side peeking", "#1E1B2E", "#A78BFA");
          drawBox(ctx, 16, 214, 128, 56, "Mask-Aware 30f", "(0,0) dropouts isolated", "#0B2420", "#10B981");

          const mx = 186, mw = W - mx - 18;
          drawArrow(ctx, 146, 64, mx - 6, 56, "#38BDF8", cyc);
          drawArrow(ctx, 146, 64, mx - 6, 142, "#10B981", (cyc + 0.33) % 1);
          drawArrow(ctx, 146, 64, mx - 6, 230, "#F43F5E", (cyc + 0.66) % 1);

          drawBox(ctx, mx, 22, mw, 68, "TRAIN: 30 Matches (24,866 clips)", "Fits norm_stats.npz + MirrorAug + Focal weights", "#0D2137", "#38BDF8");
          drawBox(ctx, mx, 108, mw, 68, "VAL: 5 Matches (4,000 clips) · 0 Overlap", "Model selection + E6 logit debiasing ONLY", "#0A2620", "#10B981");
          drawBox(ctx, mx, 194, mw, 72, "LOCKED TEST: 5 Unseen Matches (3,337 clips)", "Matches [39, 40, 42, 43, 44] — One-shot evaluation", "#2A121B", "#F43F5E");
        } else if (st.scene === "baseline_e0") {
          // Scene 4: E0 Badminton1DCNN Flow + Why Skeleton-Only Confuses Push vs Lob
          const y0 = 32;
          drawBox(ctx, 14, y0, 92, 54, "Joints Only", "(B, 68, 30)", "#111C2E", "#94A3B8");
          drawArrow(ctx, 108, y0 + 27, 128, y0 + 27, "#94A3B8", cyc);
          drawBox(ctx, 132, y0, 122, 54, "3x Conv1D + Pool", "128 -> 256 -> 256", "#111C2E", "#64748B");
          drawArrow(ctx, 256, y0 + 27, 276, y0 + 27, "#94A3B8", (cyc + 0.35) % 1);
          drawBox(ctx, 280, y0, 104, 54, "GAP + MLP", "374K params", "#111C2E", "#94A3B8");
          drawArrow(ctx, 386, y0 + 27, 406, y0 + 27, "#F43F5E", (cyc + 0.7) % 1);
          drawBox(ctx, 410, y0, Math.max(88, W - 424), 54, "77.70% Acc", "75.54% F1", "#2A121B", "#F43F5E");

          // Bottom visual: Identical skeleton pose -> two different shuttle trajectories!
          const by = 112, bh = H - by - 16;
          ctx.fillStyle = "#0C1524";
          ctx.strokeStyle = "#1E293B";
          ctx.fillRect(14, by, W - 28, bh);
          ctx.strokeRect(14, by, W - 28, bh);

          drawMiniSkeleton(ctx, 74, by + bh * 0.58, 0.95, "#60A5FA", sec * 2.2);
          // Flat Push arc vs High Lob arc
          const pProgress = Math.min(1, cyc * 1.3);
          ctx.strokeStyle = "#38BDF8";
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          for (let i = 0; i <= 25 * pProgress; i++) {
            const u = i / 25;
            const x = 104 + u * (W - 180);
            const y = by + bh * 0.52 - Math.sin(u * Math.PI) * 16;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();

          ctx.strokeStyle = "#F59E0B";
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          for (let i = 0; i <= 25 * pProgress; i++) {
            const u = i / 25;
            const x = 104 + u * (W - 180);
            const y = by + bh * 0.52 - Math.sin(u * Math.PI) * 68;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "#7DD3FC";
          ctx.font = "700 10.5px Inter, sans-serif";
          ctx.fillText("Flat Push Trajectory (Shuttle Needed!)", 160, by + bh * 0.72);
          ctx.fillStyle = "#FCD34D";
          ctx.fillText("High Lob/Lift Trajectory — Same Pose -> E0 Confuses 42.1%!", 140, by + 24);
        } else if (st.scene === "stage_a") {
          // Scene 5: Stage A Pose-Guided Shuttle Inpainter (Blackout Recovery vs Linear Failure)
          const pad = 24;
          const bx0 = W * 0.30, bx1 = W * 0.72;
          // Shaded 14-frame blackout zone
          ctx.fillStyle = "rgba(244, 63, 94, 0.14)";
          ctx.fillRect(bx0, 26, bx1 - bx0, H - 56);
          ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(bx0, 26, bx1 - bx0, H - 56);
          ctx.setLineDash([]);
          ctx.fillStyle = "#FDA4AF";
          ctx.font = "700 10px Inter, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("14-FRAME BAD-LIGHT BLACKOUT (IMPACT HIDDEN)", (bx0 + bx1) * 0.5, 42);

          // Racket player inside blackout
          drawMiniSkeleton(ctx, W * 0.52, H * 0.66, 0.95, "#60A5FA", sec * 2.4);

          // Sharp V-bend ground truth trajectory (incoming -> racket impact -> outgoing)
          const pA = [pad + 15, H * 0.72];
          const pPre = [bx0, H * 0.58];
          const pImp = [W * 0.52, H * 0.38];
          const pPost = [bx1, H * 0.60];
          const pB = [W - pad - 15, H * 0.78];

          // Linear baseline cuts straight across blackout (huge error!)
          ctx.strokeStyle = "#94A3B8";
          ctx.setLineDash([3, 4]);
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.moveTo(pPre[0], pPre[1]);
          ctx.lineTo(pPost[0], pPost[1]);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "#CBD5E1";
          ctx.font = "600 10px Inter, sans-serif";
          ctx.fillText("Linear Baseline (73.2 px err)", W * 0.52, H * 0.67);

          // Pose-Guided TCN animated bend curving up to racket impact
          const bend = 0.5 - 0.5 * Math.cos(Math.min(1, cyc * 1.4) * Math.PI);
          const curY = H * 0.59 + (pImp[1] - H * 0.59) * bend;
          ctx.strokeStyle = "#38BDF8";
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          ctx.moveTo(pA[0], pA[1]);
          ctx.lineTo(pPre[0], pPre[1]);
          ctx.quadraticCurveTo(pImp[0], curY - 12 * bend, pPost[0], pPost[1]);
          ctx.lineTo(pB[0], pB[1]);
          ctx.stroke();

          ctx.fillStyle = "#4ADE80";
          ctx.beginPath();
          ctx.arc(pImp[0], curY, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#7DD3FC";
          ctx.font = "700 10.5px Inter, sans-serif";
          ctx.fillText("Pose-Guided Dilated TCN: 44.9 px (-38.6%)", W * 0.52, H * 0.25);
        } else if (st.scene === "stage_b") {
          // Scene 6: Stage B 3-Stream Encoders -> Dynamic Modality Gates -> Temporal Attention -> 12 Classes
          drawBox(ctx, 14, 24, 114, 58, "Pose Stream", "136ch SE-ResTCN", "#0F1D32", "#60A5FA");
          drawBox(ctx, 14, 114, 114, 58, "Court Stream", "12ch SE-ResTCN", "#0B2420", "#10B981");
          drawBox(ctx, 14, 204, 114, 58, "Shuttle Stream", "16ch Recovered", "#251B0C", "#F59E0B");

          const gx = 166, gw = 112;
          drawArrow(ctx, 130, 53, gx - 4, 118, "#60A5FA", cyc);
          drawArrow(ctx, 130, 143, gx - 4, 143, "#10B981", (cyc + 0.25) % 1);
          drawArrow(ctx, 130, 233, gx - 4, 168, "#F59E0B", (cyc + 0.5) % 1);

          drawBox(ctx, gx, 86, gw, 114, "Cross-Modal", "Learned Gates", "#151E32", "#38BDF8");
          // Animated pulsing gate bars inside gate box
          const gVals = [0.65 + 0.2 * Math.sin(sec * 2), 0.72, 0.45 + 0.35 * Math.cos(sec * 2)];
          const gCols = ["#60A5FA", "#10B981", "#F59E0B"];
          for (let i = 0; i < 3; i++) {
            ctx.fillStyle = gCols[i];
            ctx.fillRect(gx + 14, 152 + i * 13, (gw - 28) * gVals[i], 7);
          }

          const ax = 314, aw = 104;
          drawArrow(ctx, gx + gw + 4, 143, ax - 4, 143, "#38BDF8", (cyc + 0.3) % 1);
          drawBox(ctx, ax, 86, aw, 114, "Temporal Attn", "Peaks @ Impact", "#1B1633", "#A78BFA");

          // Mini attention bell curve inside box
          ctx.strokeStyle = "#C4B5FD";
          ctx.lineWidth = 2;
          ctx.beginPath();
          for (let i = 0; i <= 20; i++) {
            const u = i / 20;
            const y = 186 - Math.exp(-Math.pow((u - 0.5) * 4.5, 2)) * 28;
            const x = ax + 12 + u * (aw - 24);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();

          const ox = 446, ow = Math.max(82, W - ox - 14);
          drawArrow(ctx, ax + aw + 4, 143, ox - 4, 143, "#10B981", (cyc + 0.65) % 1);
          drawBox(ctx, ox, 86, ow, 114, "12 Strokes", "84.03% Acc", "#0A2620", "#10B981");
        } else {
          // Scene 7: Zero-Retraining CPU Deployment (<6 MB Checkpoints -> 21.2 ms Live Inference)
          drawBox(ctx, 14, 34, 122, 74, "checkpoints/*.pt", "5.96 MB total", "#111C2E", "#38BDF8");
          drawBox(ctx, 14, 140, 122, 74, "sample_inputs/", "Unseen .npz clips", "#0B2420", "#10B981");

          const cx = 176, cw = 152;
          drawArrow(ctx, 138, 71, cx - 4, 110, "#38BDF8", cyc);
          drawArrow(ctx, 138, 177, cx - 4, 140, "#10B981", (cyc + 0.3) % 1);

          drawBox(ctx, cx, 64, cw, 126, "CPU Inference Engine", "AMD Ryzen 5 (No GPU)", "#151E32", "#A78BFA");
          // Animated latency meter bar
          const fillW = (cw - 28) * (0.35 + 0.65 * Math.abs(Math.sin(sec * 1.4)));
          ctx.fillStyle = "#1E293B";
          ctx.fillRect(cx + 14, 152, cw - 28, 12);
          ctx.fillStyle = "#10B981";
          ctx.fillRect(cx + 14, 152, fillW, 12);
          ctx.fillStyle = "#6EE7B7";
          ctx.font = "700 10px JetBrains Mono, monospace";
          ctx.textAlign = "center";
          ctx.fillText("E4: 21.2ms | E7: 13.2ms", cx + cw * 0.5, 180);

          const rx = 364, rw = Math.max(120, W - rx - 14);
          drawArrow(ctx, cx + cw + 4, 100, rx - 4, 72, "#38BDF8", (cyc + 0.5) % 1);
          drawArrow(ctx, cx + cw + 4, 148, rx - 4, 182, "#F59E0B", (cyc + 0.75) % 1);

          drawBox(ctx, rx, 34, rw, 74, "Hawk-Eye Studio", "60-FPS 3D BWF UI", "#0D2137", "#38BDF8");
          drawBox(ctx, rx, 140, rw, 74, "CLI & Real Video", "infer.py + v6 MP4", "#251B0C", "#F59E0B");
        }

        ctx.restore();
      }
      st.raf = requestAnimationFrame(render);
    };
    st.raf = requestAnimationFrame(render);
    st.ro = new ResizeObserver(() => {});
    st.ro.observe(canvas);
  }
  st.scene = data.scene;

  return () => {
    const inst = instMap.get(parentElement);
    if (inst) {
      if (inst.raf) cancelAnimationFrame(inst.raf);
      if (inst.ro) inst.ro.disconnect();
      instMap.delete(parentElement);
    }
  };
}
"""

_STORY_SCENE = st.components.v2.component(
    "pipeline_story_scene",
    html=_SCENE_HTML,
    css=_SCENE_CSS,
    js=_SCENE_JS,
)


STAGES: List[Dict[str, Any]] = [
    {
        "scene": "yolo_deglare",
        "badge": "STAGE 1 / 7",
        "caption": "Optical De-Glaring + YOLO11n-Pose (480px + 320px Far-Court Zoom)",
        "title": "1. Video Capture, Optical De-Glaring & YOLO11n-Pose Extraction",
        "subtitle": "Turning raw 1280x720 broadcast & gym footage into clean 2-player skeleton + court + shuttle tensors",
        "bullets": [
            "**Optical De-Glaring (Real Gym Video):** Soft-knee highlight compression on LAB luminance (`L > 172` rolloff) + Single-Scale Retinex removes shining window & white-wall glare so white shuttlecocks stay separable.",
            "**Dual-Scale YOLO11n-Pose (`ONNX` CPU):** Runs `yolo11n-pose_480.onnx` full-frame plus a `320px` far-court zoom crop whenever the far player (`P0`) is occluded or small — lifting Top-player pose recall to **93.2%** and Bottom-player to **100%**.",
            "**Hip-Midpoint Alignment:** Every player's 17 COCO keypoints are centered on their pelvis midpoint and normalized by torso scale (`torso / 0.226`), matching ShuttleSet's verified convention.",
        ],
        "tags": ["Input: 1280x720 @ 30 FPS", "Output: joints (68,30) + pos (30,2,2) + shuttle (30,2)", "CPU ONNX Runtime"],
    },
    {
        "scene": "tracking_v6",
        "badge": "STAGE 2 / 7",
        "caption": "v6 4-State Shuttle Tracker: IN_FLIGHT, IN_HAND, OUT_OF_VIEW & Blur Guard",
        "title": "2. Physics-Guarded 4-State Shuttle Tracking (Real Video v6)",
        "subtitle": "Preventing erratic tracking when the shuttle leaves the ceiling or blurs during a racket hit",
        "bullets": [
            "**State 1 (`IN_FLIGHT`):** Combines 3-frame Retinex motion difference, wooden-floor shadow polarity rejection, and a gravity-constrained parabolic tracker (`g_y > 0`) with Hampel spike filtering.",
            "**Racket-Hit Blur Guard:** Excludes swinging racket capsules from high-speed streak linking so the tracker never jumps onto a blurred racket shaft during impact.",
            "**State 3 (`OUT_OF_VIEW`):** Detects ceiling/side exits (`y < 0.11`, upward velocity) and explicitly **pauses tracking (`OFF-SCREEN`)** instead of hallucinating wild arcs — plus Stage A only bridges **two-sided interior gaps** with a velocity/jerk sanity guard.",
        ],
        "tags": ["4 States: IN_FLIGHT / IN_HAND / OCCLUDED / OUT_OF_VIEW", "Zero One-Sided Extrapolation", "Track Reliability Gating"],
    },
    {
        "scene": "dataset_split",
        "badge": "STAGE 3 / 7",
        "caption": "Zero-Leakage 30 / 5 / 5 Match-Disjoint Split Across 32,203 ShuttleSet Clips",
        "title": "3. Leak-Free Dataset Preparation & Anti-Leakage Protocol",
        "subtitle": "Ensuring fair, reproducible comparison against the group-agreed coursework baseline",
        "bullets": [
            "**Match-Disjoint Split (Programmatic Assertions):** `30` train matches (`24,866` clips), `5` validation matches (`4,000` clips), and `5` locked unseen test matches (`3,337` clips: Matches `39, 40, 42, 43, 44`) — **0 shared matches**.",
            "**Zero Label-Side Peeking:** `Top_`/`Bottom_` folder prefixes are stripped at load time; both players' skeletons and positions are always preserved.",
            "**Mask-Aware Resampling (`24/25/31 -> 30` frames):** Missing `(0, 0)` shuttle frames are **never blended** into valid coordinates during resampling; Z-score `norm_stats.npz` and Court-Mirror Horizontal Flip augmentation are fitted strictly on `train`.",
        ],
        "tags": ["32,203 Clips (12 Stroke Classes)", "38.7%–44.4% Real Shuttle Dropouts", "Train-Only Normalization"],
    },
    {
        "scene": "baseline_e0",
        "badge": "STAGE 4 / 7",
        "caption": "Exact Coursework Baseline E0 (Badminton1DCNN, 374,156 Params)",
        "title": "4. Coursework Baseline Reproduction (`E0: Badminton1DCNN`) & Bottleneck",
        "subtitle": "Establishing a verified skeleton-only benchmark before introducing substantive improvements",
        "bullets": [
            "**Exact Architecture:** 3-block 1D-CNN (`68 -> 128 -> 256 -> 256`) with `BatchNorm1d`, `MaxPool1d(2)`, `AdaptiveAvgPool1d(1)`, `Dropout(0.3)`, and a 2-layer MLP head (`374,156` trainable parameters).",
            "**Holdout Result:** Achieves **77.70% Test Accuracy** and **75.54% Macro-F1** (`CE = 0.6420`), but clearly overfits after Epoch 12 (`Train Acc -> 96%`, `Val CE -> 0.91`).",
            "**Core Physical Bottleneck:** Skeleton-only inputs cannot distinguish strokes with near-identical swings (`Push -> Lob/Lift` confused **42.1%** of the time; `Smash -> Drop` confused **9.7%**; `Cross-Court Net -> Net Shot` confused **27%**).",
        ],
        "tags": ["E0 Acc: 77.70%", "E0 Macro-F1: 75.54%", "CPU Latency: 2.36 ms"],
    },
    {
        "scene": "stage_a",
        "badge": "STAGE 5 / 7",
        "caption": "Stage A: PoseGuidedShuttleInpainter (592,450 Params, Dilated Residual TCN)",
        "title": "5. Stage A — Pose-Guided Shuttlecock Trajectory Recovery",
        "subtitle": "Reconstructing sharp racket-impact bends across bad-lighting blackouts & 10-FPS slow video",
        "bullets": [
            "**Why Linear Interpolation Fails:** When the shuttle disappears for 12–16 frames around racket impact, linear interpolation draws a straight line right across the impact bend (`73.17 px` error at 720p).",
            "**Pose-Guided Dilated Residual TCN (`d = 1, 2, 4`):** Conditions bidirectional shuttle residual prediction on **both players' 142-channel pose + velocity + court context** so the network knows *when and where* the racket bent the shuttle's arc.",
            "**Verified Stress Benchmark (`n = 2,038` clean unseen clips):** Cuts 720p error by **-38.6%** under severe 12–16f blackouts (`73.17 px -> 44.93 px`), **-33.8%** under blackout + jitter, and **-12.4%** at 10 FPS.",
        ],
        "tags": ["592,450 Params (2.30 MB)", "CPU Latency: 6.67 ms", "-38.6% Severe Blackout Error"],
    },
    {
        "scene": "stage_b",
        "badge": "STAGE 6 / 7",
        "caption": "Stage B: Multi-Modal Gated Fusion & 4-Paradigm WP2 Comparison (E4/E6/E7/E8)",
        "title": "6. Stage B — Gated Multi-Modal Fusion & 4-Paradigm Training",
        "subtitle": "Fusing pose, court, and recovered shuttle kinematics with dynamic confidence gating",
        "bullets": [
            "**Selected Final Model (`E4: MultiModalBadmintonNet`, `938K` params):** 3 parallel Multi-Scale SE-ResTCN encoders -> **Learned Per-Frame Cross-Modal Gates** (automatically down-weights noisy shuttle frames) -> **Temporal Self-Attention Pooling** -> Focal Loss + Label Smoothing. Achieves **84.03% Acc (+6.33%)** and **83.09% Macro-F1 (+7.55%)**.",
            "**E5 Harsh-Video Resilience:** Under **70% bad-lighting blackout**, naive multi-modal models (`E2/E3`) collapse to `70.5%` (worse than skeleton-only!), whereas `Stage A + E4` holds **81.81% (+11.27% over Linear)**.",
            "**WP2 Architecture Trade-Offs:** `E7 BiLSTM` runs **2.24x faster** (`6.49 ms` classifier, lowest `CE = 0.4447`); `E8 Cross-Modal Transformer` adds global `30x30` self-attention explainability; `E6 Debiased TCN` eliminates zero-shot `Net Kill` bias (`70.6% -> 17.6%`) on amateur chest-height video.",
        ],
        "tags": ["E4 Selected: 84.03% Acc / 83.09% F1", "Net Kill +16.4% · Cross-Court +14.4% · Push +14.0%", "Val-Only Selection"],
    },
    {
        "scene": "deploy_cpu",
        "badge": "STAGE 7 / 7",
        "caption": "Zero-Retraining CPU Deployment (<6 MB Checkpoints, 47–76 Clips/Sec)",
        "title": "7. Zero-Retraining CPU Deployment & Live Verification",
        "subtitle": "Self-contained, reproducible inference package ready for live classroom Q&A",
        "bullets": [
            "**Ultra-Compact Checkpoints:** Entire end-to-end pipeline (`Stage A 2.30 MB` + `E4 3.66 MB` + `norm_stats.npz 3 KB`) fits in **5.96 MB** — committed directly to GitHub without Git LFS.",
            "**Real-Time CPU Speed (`AMD Ryzen 5 7520U`, No GPU):** Controlled single-session benchmark measures **21.22 ms/clip (47.1 clips/s)** end-to-end for `Stage A + E4`, and **13.15 ms/clip (76.0 clips/s)** for `Stage A + E7`.",
            "**3 Runnable Interfaces:** Interactive **Broadcast Hawk-Eye Studio** (`app.py`), one-command **CPU CLI** (`infer.py --all-models`), and offline desktop fallback (`demo_app.py`) — all runnable on bundled unseen holdout clips (`sample_inputs/`) or custom `.npz` uploads without downloading the dataset.",
        ],
        "tags": ["End-to-End CPU: 21.22 ms (E4) / 13.15 ms (E7)", "Total Model Size: 5.96 MB", "Zero Retraining Required"],
    },
]


def render_pipeline_story() -> None:
    """Render the spacious 7-stage scrollable visual walkthrough for lecturer presentation."""
    st.markdown("### :material/auto_stories: End-to-end deep learning pipeline (scroll stage by stage)")
    st.caption(
        "Walk through every engineering decision from raw video & YOLO11n-Pose to leak-free splits, Stage A trajectory recovery, Stage B multi-modal training, and live CPU deployment."
    )

    # Quick jump indicator strip
    with st.container(horizontal=True):
        for idx, stg in enumerate(STAGES, start=1):
            st.badge(f"{idx}. {stg['title'].split('. ', 1)[1].split(' (')[0].split(' —')[0]}", color="blue")

    st.space("small")

    for idx, stg in enumerate(STAGES):
        with st.container(border=True):
            st.markdown(f"#### {stg['title']}")
            st.caption(stg["subtitle"])

            left, right = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
            with left:
                _STORY_SCENE(
                    data={
                        "scene": stg["scene"],
                        "badge": stg["badge"],
                        "caption": stg["caption"],
                    },
                    key=f"story_scene_{idx}_{stg['scene']}",
                    width="stretch",
                    height=360,
                )
            with right:
                for b in stg["bullets"]:
                    st.markdown(f"- {b}")
                st.space("small")
                with st.container(horizontal=True):
                    for tag in stg["tags"]:
                        st.badge(tag, color="green" if idx >= 4 else "primary")

        st.space("medium")
