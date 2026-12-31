"""
ERA 222 Deep Learning Final Project — Interactive CPU Hawk-Eye Live Demo GUI

Zero-retraining interactive desktop application (Tkinter + Matplotlib) designed for the
10-minute presentation & live CPU demonstration:
  - Loads bundled unseen holdout clips from `sample_inputs/` automatically.
  - Real-time sliders for Bad-Lighting Blackout Burst (0–18 frames), Capture FPS (30/15/10),
    and Detector Jitter (0.000–0.030).
  - Live animated 2D badminton court view showing both players' COCO-17 skeletons, raw broken
    shuttle dots, linear interpolation baseline, and glowing Pose-Guided Recovered trajectory arc.
  - Side-by-side E0 Baseline vs. E4 Proposed probability bars, temporal attention curve,
    learned modality gate weights, and live CPU latency (ms).
  - One-click "Export Backup PNG/GIF" button for Part III.iii presentation backup evidence.

Launch:
    py demo_app.py
"""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from infer import COCO_EDGES, CPUInferencePipeline
from src.data_pipeline import STROKE_CLASSES, TARGET_LEN


ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_inputs"
RES_DIR = ROOT / "results"


class HawkEyeDemoApp:
    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        self.master.title("ERA 222 — Badminton Hawk-Eye: Pose-Guided Trajectory Recovery & Stroke Analyzer (CPU)")
        self.master.geometry("1360x820")
        self.master.configure(bg="#0f172a")

        self.pipe = CPUInferencePipeline(ROOT)
        self.samples = sorted(SAMPLE_DIR.glob("*.npz"))
        if not self.samples:
            raise FileNotFoundError(f"No .npz samples found in {SAMPLE_DIR}. Run evaluate_final.py first.")

        self.manifest = {}
        mf_path = SAMPLE_DIR / "manifest.json"
        if mf_path.exists():
            for row in json.loads(mf_path.read_text(encoding="utf-8")):
                self.manifest[row["file"]] = row

        self.current_clip = None
        self.current_res = None
        self.current_frame = 0
        self.is_playing = True
        self.after_id = None

        self._build_ui()
        self._load_selected_sample()
        self._schedule_tick()

    def _build_ui(self) -> None:
        # Top control bar
        top = tk.Frame(self.master, bg="#1e293b", padx=12, pady=10)
        top.pack(fill=tk.X)

        tk.Label(top, text="Clip:", fg="#e2e8f0", bg="#1e293b", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
        self.sample_var = tk.StringVar(value=self.samples[0].name)
        combo = ttk.Combobox(top, textvariable=self.sample_var, values=[s.name for s in self.samples], width=32, state="readonly")
        combo.grid(row=0, column=1, padx=(4, 10))
        combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_sample())

        # Live Model Paradigm Selector (E8 BiLSTM-Transformer / E7 BiLSTM / E4 ResTCN)
        avail = self.pipe.available_models()
        self.model_choices = [self.pipe.model_labels[k] for k in avail]
        self.label_to_key = {self.pipe.model_labels[k]: k for k in avail}
        tk.Label(top, text="Model:", fg="#a78bfa", bg="#1e293b", font=("Segoe UI", 9, "bold")).grid(row=0, column=2, sticky="e")
        self.model_var = tk.StringVar(value=self.model_choices[0])
        m_box = ttk.Combobox(top, textvariable=self.model_var, values=self.model_choices, width=21, state="readonly")
        m_box.grid(row=0, column=3, padx=(4, 12))
        m_box.bind("<<ComboboxSelected>>", lambda _e: self._run_inference())

        # Sliders for real-time degradation simulation
        tk.Label(top, text="Blackout:", fg="#f8fafc", bg="#1e293b", font=("Segoe UI", 9)).grid(row=0, column=4, sticky="e")
        self.blackout_var = tk.IntVar(value=12)
        tk.Scale(top, from_=0, to=18, orient=tk.HORIZONTAL, variable=self.blackout_var, length=105,
                 bg="#1e293b", fg="#38bdf8", highlightthickness=0, command=lambda _v: self._run_inference()).grid(row=0, column=5, padx=(2, 10))

        tk.Label(top, text="FPS:", fg="#f8fafc", bg="#1e293b", font=("Segoe UI", 9)).grid(row=0, column=6, sticky="e")
        self.fps_var = tk.IntVar(value=15)
        fps_box = ttk.Combobox(top, textvariable=self.fps_var, values=[30, 15, 10], width=4, state="readonly")
        fps_box.grid(row=0, column=7, padx=(2, 10))
        fps_box.bind("<<ComboboxSelected>>", lambda _e: self._run_inference())

        tk.Label(top, text="Noise:", fg="#f8fafc", bg="#1e293b", font=("Segoe UI", 9)).grid(row=0, column=8, sticky="e")
        self.jitter_var = tk.DoubleVar(value=0.0)
        tk.Scale(top, from_=0.0, to=0.03, resolution=0.005, orient=tk.HORIZONTAL, variable=self.jitter_var, length=85,
                 bg="#1e293b", fg="#fb923c", highlightthickness=0, command=lambda _v: self._run_inference()).grid(row=0, column=9, padx=(2, 10))

        self.play_btn = tk.Button(top, text="Pause", width=7, bg="#0284c7", fg="white", relief=tk.FLAT, command=self._toggle_play)
        self.play_btn.grid(row=0, column=10, padx=3)

        tk.Button(top, text="Export GIF", width=9, bg="#16a34a", fg="white", relief=tk.FLAT, command=self._export_backup_gif).grid(row=0, column=11, padx=3)

        # Status / Metrics Banner
        self.status_var = tk.StringVar(value="Loading CPU models...")
        status_lbl = tk.Label(self.master, textvariable=self.status_var, bg="#0f172a", fg="#38bdf8",
                              font=("Consolas", 10, "bold"), pady=6)
        status_lbl.pack(fill=tk.X)

        # Matplotlib Figure Canvas
        self.fig = plt.Figure(figsize=(13.2, 6.4), dpi=100, facecolor="#0f172a")
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], wspace=0.26, hspace=0.35)
        self.ax_court = self.fig.add_subplot(gs[:, 0])
        self.ax_probs = self.fig.add_subplot(gs[0, 1])
        self.ax_attn = self.fig.add_subplot(gs[1, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.master)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

        # Frame Scrubber at bottom
        bot = tk.Frame(self.master, bg="#1e293b", padx=12, pady=6)
        bot.pack(fill=tk.X)
        tk.Label(bot, text="Frame Timeline (0–29):", fg="#e2e8f0", bg="#1e293b").pack(side=tk.LEFT)
        self.frame_var = tk.IntVar(value=0)
        self.scrubber = tk.Scale(bot, from_=0, to=TARGET_LEN - 1, orient=tk.HORIZONTAL, variable=self.frame_var,
                                 length=750, bg="#1e293b", fg="#e2e8f0", highlightthickness=0, command=self._on_scrub)
        self.scrubber.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

    def _load_selected_sample(self) -> None:
        path = SAMPLE_DIR / self.sample_var.get()
        self.current_clip = dict(np.load(path, allow_pickle=False))
        self.current_frame = 0
        self._run_inference()

    def _run_inference(self) -> None:
        if self.current_clip is None:
            return
        m_key = self.label_to_key.get(self.model_var.get(), "auto")
        self.current_res = self.pipe.run(
            joints=self.current_clip["joints"],
            pos=self.current_clip["pos"],
            pos_vis=self.current_clip["pos_vis"],
            shuttle_gt=self.current_clip["shuttle"],
            vis_gt=self.current_clip["shuttle_vis"],
            blackout_frames=int(self.blackout_var.get()),
            slow_fps=int(self.fps_var.get()),
            jitter_std=float(self.jitter_var.get()),
            seed=42,
            model_key=m_key,
        )
        true_nm = STROKE_CLASSES[int(self.current_clip["label"])]
        r = self.current_res
        self.status_var.set(
            f"TRUE: {true_nm}  |  E0 Baseline: {r['e0_pred_name']} ({r['e0_probs'][r['e0_pred_id']]*100:.1f}%)  |  "
            f"{r['model_label']}: {r['e4_pred_name']} ({r['e4_probs'][r['e4_pred_id']]*100:.1f}%)  |  "
            f"720p Shuttle Error: Linear {r['linear_metrics']['mean_pixel_err_720p']:.1f}px -> Ours {r['recovered_metrics']['mean_pixel_err_720p']:.1f}px  |  "
            f"CPU Latency: {r['latency_ms']['total_proposed']:.2f} ms"
        )
        self._draw_frame(self.current_frame)

    def _draw_court_lines(self, ax) -> None:
        ax.set_facecolor("#0b3b2c")
        # Stylized normalized badminton court guide lines
        ax.plot([0.22, 0.78, 0.78, 0.22, 0.22], [0.12, 0.12, 0.88, 0.88, 0.12], color="#e2e8f0", lw=1.2, alpha=0.35)
        ax.plot([0.22, 0.78], [0.50, 0.50], color="#facc15", lw=1.6, ls="--", alpha=0.55)  # Net line
        ax.text(0.79, 0.50, "NET", color="#facc15", fontsize=8, va="center", alpha=0.8)

    def _draw_frame(self, t: int) -> None:
        if self.current_res is None:
            return
        r = self.current_res
        j = self.current_clip["joints"]
        true_nm = STROKE_CLASSES[int(self.current_clip["label"])]

        # 1. Left panel: Animated 2D Court + Skeletons + Shuttle Trajectories
        ax = self.ax_court
        ax.clear()
        self._draw_court_lines(ax)

        pts = j[:, t].reshape(2, 17, 2)
        for p, col, lbl in [(0, "#60a5fa", "Top Player"), (1, "#fb923c", "Bottom Player")]:
            anc = r["pos_filled"][t, p]
            xy = pts[p] * 0.24 + anc[None, :]
            for a, b in COCO_EDGES:
                ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=col, lw=2.0, alpha=0.85)
            ax.scatter(xy[:, 0], xy[:, 1], s=14, color=col, zorder=4)

        gt = r["shuttle_gt"]
        gt_v = r["vis_gt"] > 0.5
        obs = r["vis_sim"] > 0.5
        rec = r["shuttle_recovered"]
        lin = r["shuttle_linear"]

        ax.plot(gt[gt_v, 0], gt[gt_v, 1], "--", color="#4ade80", lw=1.5, alpha=0.75, label="Ground Truth")
        ax.plot(lin[:, 0], lin[:, 1], ":", color="#cbd5e1", lw=1.6, alpha=0.7, label="Linear Baseline")
        # Glowing trail up to frame t + faint full recovered arc
        ax.plot(rec[:, 0], rec[:, 1], "-", color="#38bdf8", lw=1.5, alpha=0.35)
        ax.plot(rec[: t + 1, 0], rec[: t + 1, 1], "-", color="#22d3ee", lw=4.5, alpha=0.35)
        ax.plot(rec[: t + 1, 0], rec[: t + 1, 1], "-", color="#ffffff", lw=2.0, label="Pose-Guided Recovered")
        ax.scatter(r["shuttle_deg"][obs, 0], r["shuttle_deg"][obs, 1], c="#ef4444", marker="x", s=34, zorder=5, label=f"Observed ({int(obs.sum())}/30)")
        ax.scatter([rec[t, 0]], [rec[t, 1]], c="#facc15", edgecolors="white", s=95, zorder=7)

        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0.95, 0.05)
        ax.tick_params(colors="#cbd5e1")
        ax.set_title(f"2D Court Hawk-Eye View — Frame {t:02d}/29 (Observed: {int(obs.sum())}/30)", color="#f8fafc", fontsize=11, fontweight="bold")
        ax.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

        # 2. Top-Right: Baseline E0 vs Proposed E4 Probabilities
        ax = self.ax_probs
        ax.clear()
        ax.set_facecolor("#1e293b")
        top_ids = np.argsort(r["e4_probs"] + r["e0_probs"])[::-1][:5]
        y = np.arange(len(top_ids))
        ax.barh(y + 0.18, r["e0_probs"][top_ids] * 100, 0.34, color="#94a3b8", label=f"E0 Baseline: {r['e0_pred_name']}")
        ax.barh(y - 0.18, r["e4_probs"][top_ids] * 100, 0.34, color="#38bdf8", label=f"{r['model_label']}: {r['e4_pred_name']}")
        ax.set_yticks(y)
        ax.set_yticklabels([STROKE_CLASSES[i] for i in top_ids], color="#f8fafc", fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Confidence (%)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#cbd5e1")
        ax.set_title(f"Stroke Classification (Ground Truth: {true_nm})", color="#f8fafc", fontsize=10, fontweight="bold")
        ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        ax.grid(alpha=0.2)

        # 3. Bottom-Right: Temporal Attention & Modality Gate Curves
        ax = self.ax_attn
        ax.clear()
        ax.set_facecolor("#1e293b")
        fr = np.arange(TARGET_LEN)
        attn = r["temporal_attn"]
        gates = r["modality_gates"]
        ax.fill_between(fr, 0, attn / max(attn.max(), 1e-6), color="#38bdf8", alpha=0.28, label="Temporal Attn")
        ax.plot(fr, gates[0], color="#60a5fa", lw=1.8, label="Pose Gate")
        ax.plot(fr, gates[1], color="#4ade80", lw=1.8, label="Court Gate")
        ax.plot(fr, gates[2], color="#fb923c", lw=2.0, label="Shuttle Gate")
        ax.axvline(t, color="#facc15", lw=1.5, ls="--")
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Frame (0..29)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#cbd5e1")
        ax.set_title("Explainability: Temporal Attention & Gated Cross-Modal Fusion", color="#f8fafc", fontsize=10, fontweight="bold")
        ax.legend(loc="lower left", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)
        ax.grid(alpha=0.2)

        self.canvas.draw_idle()

    def _toggle_play(self) -> None:
        self.is_playing = not self.is_playing
        self.play_btn.config(text="Pause" if self.is_playing else "Play")

    def _on_scrub(self, val: str) -> None:
        self.current_frame = int(float(val))
        self._draw_frame(self.current_frame)

    def _schedule_tick(self) -> None:
        if self.is_playing and self.current_res is not None:
            self.current_frame = (self.current_frame + 1) % TARGET_LEN
            self.frame_var.set(self.current_frame)
            self._draw_frame(self.current_frame)
        self.after_id = self.master.after(110, self._schedule_tick)

    def _export_backup_gif(self) -> None:
        if self.current_res is None:
            return
        was_playing = self.is_playing
        self.is_playing = False
        RES_DIR.mkdir(parents=True, exist_ok=True)
        out_gif = RES_DIR / f"demo_backup_{self.sample_var.get().replace('.npz', '.gif')}"

        def update(frame_idx: int):
            self._draw_frame(frame_idx)
            return []

        anim = FuncAnimation(self.fig, update, frames=TARGET_LEN, interval=100, blit=False)
        anim.save(str(out_gif), writer=PillowWriter(fps=12))
        self.is_playing = was_playing
        messagebox.showinfo("Backup Exported", f"Saved presentation backup animation:\n{out_gif}")


def main() -> None:
    root = tk.Tk()
    HawkEyeDemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
