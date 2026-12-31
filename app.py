"""
ERA 222 Deep Learning Final Project — Badminton Hawk-Eye Studio (Live CPU Demonstration)

Interactive browser-based broadcast analytics application built with Streamlit 1.67+:
  1. Live CPU Hawk-Eye Inference: Zero-retraining saved-model inference on unseen 5-match
     holdout clips (or custom uploaded .npz clips) with 60-FPS HTML5 Canvas BWF court
     animation, real-time blackout / slow-FPS / noise sliders, one-click presentation
     presets, All-5 Paradigm Arena (E0/E4/E6/E7/E8), ECharts explainability, and
     one-click backup PNG/GIF export.
  2. Real-World Match Showcase: Interactive 17-event rally browser & zero-shot domain-shift
     analysis on real amateur gym video (`real_match.mp4`).
  3. Benchmarks & Q&A Explorer: Interactive ablation ladder, WP2 latency-vs-accuracy Pareto
     chart, E5 harsh-video robustness curves, confusion matrix explorer, and unified CPU
     efficiency / hardware specs.

Launch:
    py -m streamlit run app.py
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
import streamlit as st

from infer import COCO_EDGES, CPUInferencePipeline, save_inference_figure
from src.data_pipeline import STROKE_CLASSES, TARGET_LEN
from src.hawkeye_canvas import render_hawkeye_court
from src.pipeline_story import render_pipeline_story


ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_inputs"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

st.set_page_config(
    page_title="Badminton Hawk-Eye Studio — ERA 222",
    page_icon=":material/sports_tennis:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Curated One-Click Presentation Presets
# ---------------------------------------------------------------------------

DEMO_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "preset_push",
        "label": "1. Push (E0 Fails -> Ours Passes)",
        "file": "01_push_baseline_fail_ours_pass.npz",
        "blackout": 12,
        "fps": 15,
        "jitter": 0.0,
        "model": "E4",
        "story": "Baseline skeleton-only E0 confuses flat Push with Lob/Lift; Stage A + E4 recovers the 12-frame blackout and predicts Push.",
    },
    {
        "id": "preset_crosscourt",
        "label": "2. Cross-Court Net (14f Blackout)",
        "file": "02_crosscourt_baseline_fail_ours_pass.npz",
        "blackout": 14,
        "fps": 15,
        "jitter": 0.0,
        "model": "E4",
        "story": "Severe 14-frame bad-lighting blackout around impact; Pose-Guided TCN bends the trajectory across the net while E0 mistakes it for Net Shot.",
    },
    {
        "id": "preset_smash_10fps",
        "label": "3. Smash (10 FPS Slow Camera)",
        "file": "03_smash_baseline_fail_ours_pass.npz",
        "blackout": 6,
        "fps": 10,
        "jitter": 0.0,
        "model": "E4",
        "story": "3x slow-FPS subsampling (10 FPS) plus blackout; E0 confuses Smash with Drop, whereas Stage A super-resolves the steep downward smash velocity.",
    },
    {
        "id": "preset_real_drop",
        "label": "4. Real Dataset Dropout",
        "file": "06_real_dropout_push_recovery.npz",
        "blackout": 0,
        "fps": 30,
        "jitter": 0.0,
        "model": "E4",
        "story": "Genuine ShuttleSet clip with only 16/30 natural shuttle detections (no synthetic masking) — demonstrates real-world missing-frame bridging.",
    },
    {
        "id": "preset_hard_error",
        "label": "5. Honest Hard Error Case",
        "file": "10_hard_error_case.npz",
        "blackout": 0,
        "fps": 30,
        "jitter": 0.0,
        "model": "E4",
        "story": "Transparent Task 3.iv error analysis: borderline defensive Push vs Lob/Lift where trajectory launch angle sits right on the class boundary.",
    },
]


CLIP_STORIES: Dict[str, str] = {
    "01_push_baseline_fail_ours_pass.npz": "Baseline E0 (skeleton-only) confuses flat Push with Lob/Lift; Stage A + E4 recovers the blackout arc and predicts Push.",
    "02_crosscourt_baseline_fail_ours_pass.npz": "E0 mistakes Cross-Court Net for straight Net Shot; Stage A recovers the diagonal cross-net shuttle bend so E4 classifies it accurately.",
    "03_smash_baseline_fail_ours_pass.npz": "E0 confuses overhead Smash with soft Drop; recovered steep post-impact shuttle velocity lets E4 cleanly separate Smash from Drop.",
    "04_drop_baseline_fail_ours_pass.npz": "E0 confuses controlled Drop with Smash; Stage A + E4 reads the sharp post-impact deceleration to classify Drop correctly.",
    "05_drive_baseline_fail_ours_pass.npz": "E0 confuses flat fast Drive with high Clear; recovered flat mid-court shuttle trajectory lets E4 predict Drive cleanly.",
    "06_real_dropout_push_recovery.npz": "Genuine ShuttleSet dropout clip (16/30 natural shuttle obs & 12 leading camera-cut pose-dropout frames held cleanly as translucent ghosts).",
    "07_real_dropout_smash_recovery.npz": "Genuine ShuttleSet dropout clip (21/30 natural shuttle obs & 9 mid-clip camera-cut pose-dropout frames at F15–F23 held cleanly as translucent ghosts).",
    "08_lob_lift_clean.npz": "Clean unseen Lob/Lift clip (30/30 obs) showing clear high defensive arc where both E0 and E4 agree.",
    "09_clear_clean.npz": "Clean unseen rear-court Clear clip (30/30 obs) demonstrating high baseline-to-baseline trajectory.",
    "10_hard_error_case.npz": "Intentional Task 3.iv Error Analysis case: genuine Push whose steep upward arc (y: 0.53 -> 0.12) sits right on the Push vs. Lob/Lift boundary (E4 outputs a 50/50 split).",
}


def _reset_clean_degradation() -> None:
    st.session_state.blackout_frames = 0
    st.session_state.slow_fps = 30
    st.session_state.jitter_std = 0.0

# ---------------------------------------------------------------------------
# Cached Resources & Data Loaders
# ---------------------------------------------------------------------------

@st.cache_resource(max_entries=1)
def load_pipeline() -> CPUInferencePipeline:
    return CPUInferencePipeline(ROOT)


@st.cache_data(max_entries=1)
def load_sample_catalog() -> tuple[List[str], Dict[str, Dict[str, Any]]]:
    files = sorted(p.name for p in SAMPLE_DIR.glob("*.npz"))
    mf_map: Dict[str, Dict[str, Any]] = {}
    mf_path = SAMPLE_DIR / "manifest.json"
    if mf_path.exists():
        for row in json.loads(mf_path.read_text(encoding="utf-8")):
            mf_map[row["file"]] = row
    return files, mf_map


@st.cache_data(max_entries=16)
def load_npz_clip(filename: str) -> Dict[str, Any]:
    path = SAMPLE_DIR / filename
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


@st.cache_data(max_entries=1)
def load_benchmark_artifacts() -> Dict[str, Any]:
    def _read(name: str) -> Any:
        p = RES_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return {
        "holdout": _read("final_holdout_metrics.json"),
        "e6": _read("e6_holdout_comparison.json"),
        "seq": _read("sequence_models_holdout.json"),
        "stage_a": _read("stage_a_trajectory_metrics.json"),
        "efficiency": _read("unified_efficiency_benchmark.json"),
        "env": _read("environment_info.json"),
        "audit": _read("dataset_audit.json"),
        "error_summary": _read("error_analysis_summary.json"),
        "wtf_2026": _read("wtf2026_farhan_antonsen_report.json"),
        "bwf_2min": _read("birdeye_bwf_report.json"),
        "real_filt": _read("real_match_filtered_report.json"),
        "real_v7": _read("real_match_v7_report.json"),
        "real_v6": _read("real_match_v6_all_paradigms_report.json"),
        "real_v5": _read("real_match_v5_all_paradigms_report.json"),
        "histories": {
            "E0": _read("history_E0_baseline.json"),
            "E4": _read("history_E4.json"),
            "E6": _read("history_E6.json"),
            "E7": _read("history_E7.json"),
            "E8": _read("history_E8.json"),
        },
        "exp_log_df": pd.read_csv(RES_DIR / "experiment_log.csv") if (RES_DIR / "experiment_log.csv").exists() else None,
    }


@st.cache_data(max_entries=32)
def extract_video_frame_rgb(video_path_str: str, frame_idx: int) -> np.ndarray | None:
    p = Path(video_path_str)
    if not p.exists():
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = max(0, min(total - 1, int(frame_idx)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def build_backup_png_bytes(res: Dict[str, Any], joints: np.ndarray, true_label: str) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        save_inference_figure(res, joints, true_label, tmp_path)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def build_backup_gif_bytes(res: Dict[str, Any], joints: np.ndarray, true_label: str) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=110, facecolor="#0B1120")

    def _draw(t: int):
        ax.clear()
        ax.set_facecolor("#064E3B")
        ax.plot([0.20, 0.80, 0.80, 0.20, 0.20], [0.11, 0.11, 0.89, 0.89, 0.11], color="#F1F5F9", lw=1.2, alpha=0.45)
        ax.plot([0.20, 0.80], [0.50, 0.50], color="#FACC15", lw=1.6, ls="--", alpha=0.8)
        pts = joints[:, t].reshape(2, 17, 2)
        for p_idx, col in [(0, "#60A5FA"), (1, "#FB923C")]:
            xy = pts[p_idx] * 0.23 + res["pos_filled"][t, p_idx][None, :]
            for a, b in COCO_EDGES:
                ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=col, lw=2.0)
        gt = res["shuttle_gt"]
        gt_v = res["vis_gt"] > 0.5
        obs = res["vis_sim"] > 0.5
        rec = res["shuttle_recovered"]
        ax.plot(gt[gt_v, 0], gt[gt_v, 1], "--", color="#4ADE80", lw=1.5, alpha=0.8, label="Ground Truth")
        ax.plot(res["shuttle_linear"][:, 0], res["shuttle_linear"][:, 1], ":", color="#CBD5E1", lw=1.5, label="Linear")
        ax.plot(rec[: t + 1, 0], rec[: t + 1, 1], "-", color="#38BDF8", lw=2.6, label="Pose-Guided")
        ax.scatter(res["shuttle_deg"][obs, 0], res["shuttle_deg"][obs, 1], c="#F43F5E", marker="x", s=28, zorder=5)
        ax.scatter([rec[t, 0]], [rec[t, 1]], c="#FACC15", edgecolors="white", s=80, zorder=7)
        ax.set_xlim(0.06, 0.94)
        ax.set_ylim(0.95, 0.04)
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.set_title(
            f"True: {true_label} | E0: {res['e0_pred_name']} -> {res['model_key']}: {res['e4_pred_name']} (F{t:02d})",
            color="#F8FAFC",
            fontsize=9.5,
            fontweight="bold",
        )
        return []

    anim = FuncAnimation(fig, _draw, frames=TARGET_LEN, interval=90, blit=False)
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tf:
        tmp_gif = Path(tf.name)
    try:
        anim.save(str(tmp_gif), writer=PillowWriter(fps=12))
        data = tmp_gif.read_bytes()
    finally:
        plt.close(fig)
        tmp_gif.unlink(missing_ok=True)
    return data


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

sample_files, manifest_map = load_sample_catalog()
pipe = load_pipeline()
avail_models = pipe.available_models()

if "clip_file" not in st.session_state:
    st.session_state.clip_file = sample_files[0] if sample_files else ""
if "model_key" not in st.session_state:
    st.session_state.model_key = "E4" if "E4" in avail_models else avail_models[0]
if "blackout_frames" not in st.session_state:
    st.session_state.blackout_frames = 12
if "slow_fps" not in st.session_state:
    st.session_state.slow_fps = 15
if "jitter_std" not in st.session_state:
    st.session_state.jitter_std = 0.0
if "active_story" not in st.session_state:
    st.session_state.active_story = DEMO_PRESETS[0]["story"]


def _apply_preset(preset: Dict[str, Any]) -> None:
    if preset["file"] in sample_files:
        st.session_state.clip_file = preset["file"]
    if preset["model"] in avail_models:
        st.session_state.model_key = preset["model"]
    st.session_state.blackout_frames = preset["blackout"]
    st.session_state.slow_fps = preset["fps"]
    st.session_state.jitter_std = preset["jitter"]
    st.session_state.active_story = preset["story"]


# ---------------------------------------------------------------------------
# Sidebar — Global Controls & Navigation Context
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### :material/sports_tennis: Badminton Hawk-Eye")
    st.caption("ERA 222 Deep Learning Final Project · Zero-Retraining CPU Pipeline")
    st.divider()

    st.markdown("**Inference controls**")
    st.selectbox(
        "Quick clip selector",
        options=sample_files,
        key="clip_file",
        help="10 curated clips from the locked 5-match holdout (Matches 39, 40, 42, 43, 44). Use the top bar on Live CPU Hawk-Eye to upload custom .npz files.",
    )

    st.selectbox(
        "Stage B classifier paradigm",
        options=avail_models,
        format_func=lambda k: pipe.model_labels[k],
        key="model_key",
    )

    st.slider(
        "Bad-light blackout burst (frames)",
        min_value=0,
        max_value=18,
        step=1,
        key="blackout_frames",
        help="Contiguous missing-shuttle frames centered on impact frame 15.",
    )
    st.segmented_control(
        "Simulated capture FPS",
        options=[30, 15, 10],
        format_func=lambda v: f"{v} FPS",
        key="slow_fps",
        width="stretch",
    )
    st.slider(
        "Detector jitter noise (std)",
        min_value=0.0,
        max_value=0.030,
        step=0.005,
        format="%.3f",
        key="jitter_std",
    )
    st.button(
        "Reset to clean (0f blackout, 30 FPS)",
        key="reset_clean_btn",
        on_click=_reset_clean_degradation,
        icon=":material/restart_alt:",
        width="stretch",
        help="Disable synthetic degradation so clips with natural ShuttleSet dropouts (06 & 07) are not double-masked.",
    )

    arena_mode = st.toggle(
        "Compare all 5 paradigms live",
        value=True,
        key="arena_toggle",
        help="Evaluate E0, E4, E6, E7, and E8 side-by-side on CPU.",
    )

    st.divider()
    st.caption("Selected final model: **E4 SE-ResTCN** (84.03% Acc · 83.09% Macro-F1)")
    st.caption("Device: **CPU-only** · Saved checkpoints (`checkpoints/`)")


# ---------------------------------------------------------------------------
# Top Header & View Switcher
# ---------------------------------------------------------------------------

hdr_left, hdr_right = st.columns([1.25, 1.45], vertical_alignment="center")
with hdr_left:
    st.markdown("## :material/radar: Badminton Hawk-Eye Studio")
    st.caption("Pose-guided shuttlecock trajectory recovery & multi-modal stroke recognition on CPU")
with hdr_right:
    active_view = st.segmented_control(
        "Workspace view",
        options=["Pipeline Story", "Live CPU Hawk-Eye", "Real-Match Showcase", "Benchmarks & Q&A"],
        default="Live CPU Hawk-Eye",
        key="main_view",
        label_visibility="collapsed",
        width="stretch",
    )


# ---------------------------------------------------------------------------
# VIEW 0: SCROLLABLE ANIMATED PIPELINE STORY (START TO FINISH)
# ---------------------------------------------------------------------------

if active_view == "Pipeline Story":
    render_pipeline_story()


# ---------------------------------------------------------------------------
# VIEW 1: LIVE CPU HAWK-EYE INFERENCE
# ---------------------------------------------------------------------------

elif active_view == "Live CPU Hawk-Eye":
    # Prominent Clip Source Bar (Bundled vs Upload Custom .npz right on the main stage!)
    with st.container(border=True):
        src_left, src_right = st.columns([1.0, 1.8], vertical_alignment="center")
        with src_left:
            clip_source = st.segmented_control(
                "Clip input source",
                options=["Bundled Holdout Clips (10)", "Upload Custom .npz Clip"],
                default="Bundled Holdout Clips (10)",
                key="clip_source_mode",
                width="stretch",
            )
        uploaded_npz = None
        with src_right:
            if clip_source == "Upload Custom .npz Clip":
                u_c1, u_c2 = st.columns([1.7, 1.0], vertical_alignment="bottom")
                with u_c1:
                    uploaded_npz = st.file_uploader(
                        "Drop any `.npz` clip from `sample_inputs/` (keys: joints, pos, pos_vis, shuttle, shuttle_vis, label)",
                        type=["npz"],
                        key="custom_npz_upload_main",
                    )
                with u_c2:
                    sample_dl_path = SAMPLE_DIR / st.session_state.clip_file
                    if sample_dl_path.exists():
                        st.download_button(
                            "Download sample .npz",
                            data=sample_dl_path.read_bytes(),
                            file_name=sample_dl_path.name,
                            mime="application/octet-stream",
                            icon=":material/download:",
                            width="stretch",
                            help="Download an unseen holdout .npz file to test drag-and-drop upload live.",
                        )
            else:
                st.caption(
                    "Pick any one-click presentation preset below, or switch to **Upload Custom .npz Clip** to test live inference on any saved `.npz` file from `sample_inputs/`."
                )

    # One-click presentation presets
    st.caption("One-click presentation scenarios")
    p_cols = st.columns(len(DEMO_PRESETS), gap="small")
    for col, preset in zip(p_cols, DEMO_PRESETS):
        with col:
            st.button(
                preset["label"],
                key=preset["id"],
                on_click=_apply_preset,
                args=(preset,),
                width="stretch",
            )

    # Load active clip (uploaded takes priority when valid)
    required_keys = {"joints", "pos", "pos_vis", "shuttle", "shuttle_vis", "label"}
    if uploaded_npz is not None:
        try:
            with np.load(io.BytesIO(uploaded_npz.getvalue()), allow_pickle=False) as d:
                clip = {k: d[k] for k in d.files}
            missing_k = required_keys - set(clip.keys())
            if missing_k:
                st.error(f"Uploaded `.npz` is missing required arrays: {sorted(missing_k)}. Falling back to bundled clip.")
                clip = load_npz_clip(st.session_state.clip_file)
                clip_name_disp = st.session_state.clip_file
                clip_id = st.session_state.clip_file
                story_banner = st.session_state.active_story
            else:
                clip_name_disp = f"Uploaded: {uploaded_npz.name}"
                clip_id = f"upload_{uploaded_npz.name}"
                story_banner = f"Running live zero-retraining CPU inference on uploaded file `{uploaded_npz.name}`."
        except Exception as exc:
            st.error(f"Could not read `.npz` file ({exc}). Falling back to bundled clip.")
            clip = load_npz_clip(st.session_state.clip_file)
            clip_name_disp = st.session_state.clip_file
            clip_id = st.session_state.clip_file
            story_banner = st.session_state.active_story
    else:
        clip = load_npz_clip(st.session_state.clip_file)
        clip_name_disp = st.session_state.clip_file
        clip_id = st.session_state.clip_file
        story_banner = CLIP_STORIES.get(st.session_state.clip_file, st.session_state.active_story)

    true_id = int(clip["label"])
    true_name = STROKE_CLASSES[true_id]
    match_id = int(clip["match_id"]) if "match_id" in clip else -1

    res = pipe.run(
        joints=clip["joints"],
        pos=clip["pos"],
        pos_vis=clip["pos_vis"],
        shuttle_gt=clip["shuttle"],
        vis_gt=clip["shuttle_vis"],
        blackout_frames=int(st.session_state.blackout_frames),
        slow_fps=int(st.session_state.slow_fps),
        jitter_std=float(st.session_state.jitter_std),
        seed=42,
        model_key=st.session_state.model_key,
    )

    e0_conf = float(res["e0_probs"][res["e0_pred_id"]] * 100.0)
    ours_conf = float(res["e4_probs"][res["e4_pred_id"]] * 100.0)
    e0_correct = res["e0_pred_id"] == true_id
    ours_correct = res["e4_pred_id"] == true_id
    lin_px = float(res["linear_metrics"]["mean_pixel_err_720p"])
    rec_px = float(res["recovered_metrics"]["mean_pixel_err_720p"])
    if lin_px > 0.1:
        err_pct = (rec_px - lin_px) / lin_px * 100.0
        err_delta = f"{err_pct:+.1f}% vs Linear ({lin_px:.1f}px)"
    else:
        err_delta = f"Linear {lin_px:.1f}px (clean clip)"

    # Hero KPI Verdict Strip
    with st.grid(5, gap="small"):
        st.metric(
            "Ground truth stroke",
            true_name,
            f"Unseen Match #{match_id}" if match_id >= 0 else clip_name_disp,
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "E0 baseline (1D-CNN)",
            res["e0_pred_name"],
            f"{'PASS' if e0_correct else 'FAIL'} · {e0_conf:.1f}% conf",
            delta_color="normal" if e0_correct else "inverse",
            border=True,
            height="stretch",
        )
        st.metric(
            res["model_label"],
            res["e4_pred_name"],
            f"{'PASS' if ours_correct else 'FAIL'} · {ours_conf:.1f}% conf",
            delta_color="normal" if ours_correct else "inverse",
            border=True,
            height="stretch",
        )
        st.metric(
            "Stage A 720p shuttle error",
            f"{rec_px:.1f} px",
            err_delta,
            delta_color="inverse" if lin_px > 0.1 else "off",
            border=True,
            height="stretch",
        )
        st.metric(
            "End-to-end CPU latency",
            f"{res['latency_ms']['total_proposed']:.1f} ms",
            f"Stage A {res['latency_ms']['stage_a_recovery']:.1f} + B {res['latency_ms']['stage_b_classifier']:.1f} ms",
            delta_color="off",
            border=True,
            height="stretch",
        )

    st.info(story_banner, icon=":material/lightbulb:")

    nat_obs = int(np.sum(clip["shuttle_vis"] > 0.5))
    if nat_obs < TARGET_LEN and (int(st.session_state.blackout_frames) > 0 or int(st.session_state.slow_fps) < 30):
        st.warning(
            f"This clip already has **{TARGET_LEN - nat_obs}/30 natural ShuttleSet dropout frames** (`{nat_obs}/30` observed). Your synthetic blackout/FPS sliders are stacking on top — click **Reset to clean** in the sidebar to inspect its natural recovery.",
            icon=":material/info:",
            title="Stacked degradation on natural-dropout clip",
        )

    # Main 2-Column Broadcast Layout
    left_col, right_col = st.columns([1.22, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("**:material/stadium: 60-FPS BWF broadcast 3D Hawk-Eye court**")
            render_hawkeye_court(
                joints=clip["joints"],
                res=res,
                clip_id=f"{clip_id}_{st.session_state.blackout_frames}_{st.session_state.slow_fps}_{st.session_state.jitter_std}",
                key="main_hawkeye_court",
            )

            # Backup export controls for Part III.iii
            exp_c1, exp_c2, exp_c3 = st.columns([1.0, 1.0, 1.1], vertical_alignment="center")
            with exp_c1:
                png_bytes = build_backup_png_bytes(res, clip["joints"], true_name)
                st.download_button(
                    "Export backup PNG",
                    data=png_bytes,
                    file_name=f"hawkeye_{clip_id.replace('.npz', '')}_{res['model_key']}.png",
                    mime="image/png",
                    icon=":material/image:",
                    width="stretch",
                )
            with exp_c2:
                if st.button("Generate backup GIF", icon=":material/movie:", width="stretch", key="gen_gif_btn"):
                    with st.spinner("Rendering 30-frame presentation GIF..."):
                        st.session_state["last_gif_bytes"] = build_backup_gif_bytes(res, clip["joints"], true_name)
                        st.session_state["last_gif_name"] = f"hawkeye_{clip_id.replace('.npz', '')}_{res['model_key']}.gif"
            with exp_c3:
                if "last_gif_bytes" in st.session_state:
                    st.download_button(
                        "Download GIF",
                        data=st.session_state["last_gif_bytes"],
                        file_name=st.session_state["last_gif_name"],
                        mime="image/gif",
                        icon=":material/download:",
                        width="stretch",
                    )
                else:
                    obs_n = int(np.sum(res["vis_sim"] > 0.5))
                    st.caption(f"Surviving shuttle obs: **{obs_n}/30 frames**")

    with right_col:
        # Card 1: Top-6 Stroke Classification Probabilities (E0 vs Active Model)
        with st.container(border=True):
            st.markdown(f"**:material/bar_chart: Stroke confidence — E0 baseline vs. {res['model_label']}**")
            top_ids = np.argsort(res["e4_probs"] + res["e0_probs"])[::-1][:6]
            prob_df = pd.DataFrame({
                "Stroke": [STROKE_CLASSES[i] for i in top_ids][::-1],
                "E0 Baseline (%)": [round(float(res["e0_probs"][i] * 100.0), 1) for i in top_ids][::-1],
                f"{res['model_key']} Proposed (%)": [round(float(res["e4_probs"][i] * 100.0), 1) for i in top_ids][::-1],
            })
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": 118, "right": 20, "top": 32, "bottom": 24},
                    "dataset": {"source": prob_df},
                    "xAxis": {"type": "value", "max": 100, "name": "%"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "E0 Baseline (%)",
                            "encode": {"x": "E0 Baseline (%)", "y": "Stroke"},
                            "itemStyle": {"color": "#64748B", "borderRadius": [0, 4, 4, 0]},
                        },
                        {
                            "type": "bar",
                            "name": f"{res['model_key']} Proposed (%)",
                            "encode": {"x": f"{res['model_key']} Proposed (%)", "y": "Stroke"},
                            "itemStyle": {"color": "#38BDF8", "borderRadius": [0, 4, 4, 0]},
                        },
                    ],
                },
                height=255,
                alt=f"Top stroke confidence comparison between E0 baseline and {res['model_label']} for ground truth {true_name}",
            )

        # Card 2: Explainability — Temporal Attention + Modality Gates + Blackout Band
        with st.container(border=True):
            st.markdown("**:material/visibility: Temporal attention & cross-modal gates**")
            attn = res["temporal_attn"]
            attn_norm = attn / max(float(attn.max()), 1e-6)
            gates = res["modality_gates"]
            exp_df = pd.DataFrame({
                "Frame": [str(i) for i in range(TARGET_LEN)],
                "Temporal Attn": np.round(attn_norm, 3),
                "Pose Gate": np.round(gates[0], 3),
                "Court Gate": np.round(gates[1], 3),
                "Shuttle Gate": np.round(gates[2], 3),
            })

            # Find contiguous blackout regions for red markArea shading
            miss_idx = np.where(res["vis_sim"] < 0.5)[0]
            mark_areas = []
            if len(miss_idx) > 0:
                s_i = miss_idx[0]
                prev = miss_idx[0]
                for cur in miss_idx[1:]:
                    if cur != prev + 1:
                        mark_areas.append([{"xAxis": str(s_i)}, {"xAxis": str(prev)}])
                        s_i = cur
                    prev = cur
                mark_areas.append([{"xAxis": str(s_i)}, {"xAxis": str(prev)}])

            attn_series: Dict[str, Any] = {
                "type": "line",
                "name": "Temporal Attn",
                "encode": {"x": "Frame", "y": "Temporal Attn"},
                "smooth": True,
                "showSymbol": False,
                "areaStyle": {"opacity": 0.22},
                "lineStyle": {"width": 2.2, "color": "#38BDF8"},
                "itemStyle": {"color": "#38BDF8"},
                "markLine": {
                    "symbol": "none",
                    "lineStyle": {"color": "#FACC15", "type": "dashed", "width": 1.6},
                    "label": {"formatter": "Impact F15", "color": "#FACC15"},
                    "data": [{"xAxis": "15"}],
                },
            }
            if mark_areas:
                attn_series["markArea"] = {
                    "silent": True,
                    "itemStyle": {"color": "rgba(244, 63, 94, 0.14)"},
                    "data": mark_areas,
                }

            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 38, "right": 16, "top": 32, "bottom": 26},
                    "dataset": {"source": exp_df},
                    "xAxis": {"type": "category", "name": "Frame"},
                    "yAxis": {"type": "value", "min": 0, "max": 1.05},
                    "series": [
                        attn_series,
                        {
                            "type": "line",
                            "name": "Pose Gate",
                            "encode": {"x": "Frame", "y": "Pose Gate"},
                            "smooth": True,
                            "showSymbol": False,
                            "lineStyle": {"width": 2.0, "color": "#60A5FA"},
                            "itemStyle": {"color": "#60A5FA"},
                        },
                        {
                            "type": "line",
                            "name": "Court Gate",
                            "encode": {"x": "Frame", "y": "Court Gate"},
                            "smooth": True,
                            "showSymbol": False,
                            "lineStyle": {"width": 2.0, "color": "#10B981"},
                            "itemStyle": {"color": "#10B981"},
                        },
                        {
                            "type": "line",
                            "name": "Shuttle Gate",
                            "encode": {"x": "Frame", "y": "Shuttle Gate"},
                            "smooth": True,
                            "showSymbol": False,
                            "lineStyle": {"width": 2.2, "color": "#F59E0B"},
                            "itemStyle": {"color": "#F59E0B"},
                        },
                    ],
                },
                height=260,
                alt="Temporal attention and learned pose, court, and shuttle gate weights across 30 frames with missing frames shaded",
            )
            g_mean = gates.mean(axis=1)
            st.caption(
                f"Mean learned gates — **Pose:** `{g_mean[0]:.2f}` · **Court:** `{g_mean[1]:.2f}` · **Shuttle:** `{g_mean[2]:.2f}` · Shaded red = missing shuttle frames"
            )

    # All-5 Paradigm Live CPU Arena
    if arena_mode:
        with st.container(border=True):
            st.markdown("**:material/compare: All-5 paradigm live CPU arena** — same degraded clip evaluated across all saved checkpoints")
            all_res = pipe.run_all_models(
                joints=clip["joints"],
                pos=clip["pos"],
                pos_vis=clip["pos_vis"],
                shuttle_gt=clip["shuttle"],
                vis_gt=clip["shuttle_vis"],
                blackout_frames=int(st.session_state.blackout_frames),
                slow_fps=int(st.session_state.slow_fps),
                jitter_std=float(st.session_state.jitter_std),
                seed=42,
            )
            arena_rows = [
                {
                    "Model": "E0 1D-CNN (Baseline)",
                    "Paradigm": "Skeleton-Only CNN",
                    "Prediction": res["e0_pred_name"],
                    "Confidence (%)": round(e0_conf, 1),
                    "Verdict": "PASS" if e0_correct else "FAIL",
                    "CPU Time (ms)": round(float(res["latency_ms"]["baseline_e0"]), 2),
                }
            ]
            paradigm_names = {
                "E4": "Stage A + Multi-Scale SE-ResTCN (Selected)",
                "E6": "Stage A + Bio/Physics Debiased TCN",
                "E7": "Stage A + 2-Layer BiLSTM",
                "E8": "Stage A + Cross-Attn BiLSTM-Transformer",
            }
            for mk, r_m in all_res.items():
                arena_rows.append({
                    "Model": r_m["model_label"],
                    "Paradigm": paradigm_names.get(mk, mk),
                    "Prediction": r_m["e4_pred_name"],
                    "Confidence (%)": round(float(r_m["e4_probs"][r_m["e4_pred_id"]] * 100.0), 1),
                    "Verdict": "PASS" if r_m["e4_pred_id"] == true_id else "FAIL",
                    "CPU Time (ms)": round(float(r_m["latency_ms"]["total_proposed"]), 2),
                })
            arena_df = pd.DataFrame(arena_rows)
            st.dataframe(
                arena_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Confidence (%)": st.column_config.ProgressColumn(
                        "Confidence (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                },
                alt="Live side-by-side CPU predictions, confidence scores, and latencies across all 5 architectural paradigms",
            )

    # Conditional E8 30x30 Multi-Head Self-Attention Heatmap
    if res.get("self_attn") is not None:
        with st.container(border=True):
            st.markdown("**:material/grid_on: E8 Transformer global 30x30 self-attention heatmap**")
            sa = res["self_attn"]  # (30, 30)
            hm_data = [[int(k), int(q), round(float(sa[q, k]), 4)] for q in range(30) for k in range(30)]
            vmax = float(np.percentile(sa, 99))
            st.echarts_chart(
                {
                    "tooltip": {"position": "top"},
                    "grid": {"left": 50, "right": 75, "top": 18, "bottom": 38},
                    "xAxis": {"type": "category", "data": [str(i) for i in range(30)], "name": "Key Frame"},
                    "yAxis": {"type": "category", "data": [str(i) for i in range(30)], "name": "Query Frame"},
                    "visualMap": {
                        "min": 0,
                        "max": round(max(vmax, 0.05), 3),
                        "calculable": True,
                        "orient": "vertical",
                        "right": 8,
                        "top": "center",
                        "inRange": {"color": ["#0B1120", "#1E3A8A", "#7C3AED", "#F59E0B", "#FEF08A"]},
                    },
                    "series": [{"type": "heatmap", "name": "Attention", "data": hm_data}],
                },
                height=340,
                alt="E8 Transformer 30 by 30 frame-to-frame self-attention heatmap",
            )


# ---------------------------------------------------------------------------
# VIEW 2: REAL-WORLD MATCH SHOWCASE (real_match.mp4 Zero-Shot Test)
# ---------------------------------------------------------------------------

elif active_view == "Real-Match Showcase":
    artifacts = load_benchmark_artifacts()
    has_wtf = artifacts.get("wtf_2026") is not None
    has_bwf = artifacts.get("bwf_2min") is not None
    has_filt = artifacts.get("real_filt") is not None
    has_v7 = artifacts.get("real_v7") is not None
    has_v6 = artifacts.get("real_v6") is not None
    has_v5 = artifacts.get("real_v5") is not None

    if not has_wtf and not has_bwf and not has_filt and not has_v7 and not has_v6 and not has_v5:
        st.warning("Real-match evaluation reports were not found in `results/`.")
    else:
        ver_opts = []
        if has_wtf:
            ver_opts.append("BWF Finals 2026 (Farhan vs Antonsen)")
        if has_bwf:
            ver_opts.append("BWF Hong Kong Open (2-min)")
        if has_filt:
            ver_opts.append("Amateur Gym Filtered (CapCut)")
        if has_v7:
            ver_opts.append("Amateur Gym v7 (Raw 2-min)")
        if has_v6:
            ver_opts.append("Amateur Gym v6 (CV OOD)")
        if has_v5:
            ver_opts.append("Amateur Gym v5 (Legacy)")

        top_l, top_r = st.columns([1.2, 1.5], vertical_alignment="center")
        with top_r:
            chosen_ver = st.segmented_control(
                "Video study",
                options=ver_opts,
                default=ver_opts[0],
                key="real_ver_toggle",
                width="stretch",
            )

        is_wtf = chosen_ver.startswith("BWF Finals")
        is_bwf = chosen_ver.startswith("BWF")
        use_filt = "Filtered" in chosen_ver
        use_v7 = "v7" in chosen_ver
        use_v6 = "v6" in chosen_ver
        real_rep = (
            artifacts["wtf_2026"]
            if is_wtf
            else (
                artifacts["bwf_2min"]
                if is_bwf
                else (
                    artifacts["real_filt"]
                    if use_filt
                    else (artifacts["real_v7"] if use_v7 else (artifacts["real_v6"] if use_v6 else artifacts["real_v5"]))
                )
            )
        )
        s_stats = real_rep["shuttle_3state_stats"]
        p_sum = real_rep["prediction_summary"]
        per_m = p_sum["per_model"]
        vid_fps = float(real_rep.get("fps", 30.0))

        with top_l:
            if is_wtf:
                st.markdown("### :material/videocam: BWF World Tour Finals 2026 (`Farhan vs Antonsen`, 00:20–02:20)")
                st.caption(
                    "In-domain 30 FPS Hangzhou crimson-court BWF broadcast with pretrained TrackNetV3 shuttle tracking, Stage A neural gap inpainting, animated Hawk-Eye racket-hit bursts, calibrated camera alignment, and all 8 saved CPU models + Ensemble."
                )
            elif is_bwf:
                st.markdown("### :material/videocam: In-domain BWF Hong Kong Open (`birdeye_landscape.mp4`, 70s–190s)")
                st.caption(
                    "Exact ShuttleSet broadcast domain (25 FPS) with pretrained TrackNetV3 shuttle tracking, Stage A neural inpainting, animated Hawk-Eye impact bursts, automatic close-up/replay gating, and all 8 saved CPU models + Ensemble."
                )
            elif use_filt:
                st.markdown("### :material/videocam: Zero-shot OOD Amateur Gym Filtered (`real_match_but_filtered.mp4`, 35s–139s)")
                st.caption(
                    "CapCut glare-reduced amateur gym video with gym-tuned TrackNetV3 (thresh=0.28) + Stage A neural bridging (34.6% continuous, 40 strokes, 10 classes) + animated Hawk-Eye impact bursts across all 8 models + Ensemble."
                )
            elif use_v7:
                st.markdown("### :material/videocam: Zero-shot OOD Amateur Gym v7 (`real_match.mp4`, 35s–155s)")
                st.caption(
                    "2-minute zero-shot OOD test on unseen 5-degree amateur gym video using TrackNetV3 + Stage A + back-facing head completion + Hawk-Eye impact bursts across all 8 saved CPU models + Ensemble."
                )
            else:
                st.markdown("### :material/videocam: Zero-shot OOD generalization & limitation study (`real_match.mp4`)")
                st.caption(
                    "WP1 / WP2 / Task 3.vi Stress Test: evaluates overhead broadcast-trained models zero-shot on an unseen 5-degree chest-height amateur gym video to expose real-world domain shift & tracking limits."
                )

        with st.grid(4, gap="small"):
            st.metric(
                "Clean trajectory coverage",
                f"{s_stats['continuous_stage_a_coverage_pct']:.1f}%",
                f"Direct {s_stats['direct_coverage_pct']:.1f}% + Stage A interior bridge",
                delta_color="off",
                border=True,
                height="stretch",
            )
            if is_bwf or use_filt or use_v7 or use_v6:
                st.metric(
                    "Off-screen & blur guards",
                    f"{s_stats.get('out_of_view_frames', 0)} OOV frames",
                    f"{s_stats.get('spikes_removed', 0)} spikes + {s_stats.get('stage_a_sanitized_gaps', 0)} gaps sanitized",
                    border=True,
                    height="stretch",
                )
            else:
                st.metric(
                    "Active rally strokes detected",
                    f"{p_sum['active_rally_events']} strokes",
                    f"{p_sum['rejected_idle_swings']} idle swings rejected",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
            if is_bwf or use_filt or use_v7:
                st.metric(
                    "E4 Selected stroke diversity",
                    f"{per_m['E4']['unique_classes']} classes",
                    f"Net Kill only {per_m['E4']['net_kill_pct']:.1f}% (vs 63.2% legacy gym)",
                    border=True,
                    height="stretch",
                )
            else:
                st.metric(
                    "E4 vs. E6 Net Kill bias",
                    f"{per_m['E6']['net_kill_pct']:.1f}% (E6)",
                    f"Down from {per_m['E4']['net_kill_pct']:.1f}% (E4)",
                    delta_color="inverse",
                    border=True,
                    height="stretch",
                )
            st.metric(
                "Active rally strokes",
                f"{p_sum['active_rally_events']} strokes",
                f"Peak {s_stats['peak_tracked_speed_px_per_frame']:.0f} px/f · {p_sum['rejected_idle_swings']} idle rejected",
                delta_color="off",
                border=True,
                height="stretch",
            )

        events = real_rep["events"]
        if is_wtf:
            v_tag = "wtf2026"
            v_video = RES_DIR / "wtf2026_farhan_antonsen_annotated.mp4"
            sheet_img = RES_DIR / "wtf2026_farhan_antonsen_diagnostic_sheet.png"
        elif is_bwf:
            v_tag = "bwf"
            v_video = RES_DIR / "birdeye_bwf_annotated.mp4"
            sheet_img = RES_DIR / "birdeye_bwf_diagnostic_sheet.png"
        elif use_filt:
            v_tag = "filt"
            v_video = RES_DIR / "real_match_filtered_annotated.mp4"
            sheet_img = RES_DIR / "real_match_filtered_diagnostic_sheet.png"
        elif use_v7:
            v_tag = "v7"
            v_video = RES_DIR / "real_match_v7_annotated.mp4"
            sheet_img = RES_DIR / "real_match_v7_diagnostic_sheet.png"
        elif use_v6:
            v_tag = "v6"
            v_video = RES_DIR / "real_match_v6_annotated.mp4"
            sheet_img = RES_DIR / "real_match_v6_all_paradigms_sheet.png"
        else:
            v_tag = "v5"
            v_video = RES_DIR / "real_match_v5_annotated.mp4"
            sheet_img = RES_DIR / "real_match_v5_all_paradigms_sheet.png"

        left_v, right_v = st.columns([1.25, 1.0], gap="medium")

        with left_v:
            with st.container(border=True):
                st.markdown(f"**:material/photo_camera: Interactive {v_tag.upper()} rally stroke frame inspector**")
                ev_idx = st.selectbox(
                    "Select detected rally stroke event",
                    options=list(range(len(events))),
                    format_func=lambda i: (
                        f"Event #{events[i]['event_id']:02d} (t={events[i]['timestamp_sec']:.1f}s) · "
                        f"{events[i]['active_player']} · "
                        f"{events[i].get('track_reliability', 'N/A')} · "
                        f"E4: {events[i]['E4_pred']} | E6: {events[i]['E6_pred']}"
                    ),
                    key=f"real_ev_idx_{v_tag}",
                )
                ev = events[ev_idx]
                offset_delta = st.slider(
                    "Scrub frames around stroke impact",
                    min_value=-15,
                    max_value=15,
                    value=0,
                    step=1,
                    key=f"real_ev_scrub_{v_tag}",
                )
                target_frame = int(ev["frame_offset"]) + int(offset_delta)

                frame_rgb = extract_video_frame_rgb(str(v_video), target_frame)
                if frame_rgb is not None:
                    rel_note = f" · Reliability: {ev['track_reliability']}" if "track_reliability" in ev else ""
                    oov_note = f" · OOV: {ev['out_of_view_obs']}f" if "out_of_view_obs" in ev else ""
                    st.image(
                        frame_rgb,
                        caption=f"{real_rep['video']} ({v_tag}) · Frame {target_frame} (t={ev['timestamp_sec'] + offset_delta / vid_fps:.2f}s) · In-flight: {ev['in_flight_obs']}f{oov_note}{rel_note}",
                        width="stretch",
                        alt=f"Annotated {v_tag} real badminton match frame for rally event {ev['event_id']}",
                    )
                elif sheet_img.exists():
                    st.image(
                        str(sheet_img),
                        caption=f"8-panel {v_tag} 5-paradigm diagnostic storyboard (local annotated MP4 excluded from GitHub repo via .gitignore)",
                        width="stretch",
                        alt=f"Real-match {v_tag} 5-paradigm comparison diagnostic contact sheet",
                    )

                ev_df = pd.DataFrame([
                    {"Model": "E0 1D-CNN (Baseline)", "Prediction": ev["E0_pred"], "Confidence (%)": round(ev["E0_conf"] * 100, 1)},
                    {"Model": "E4 SE-ResTCN (Selected)", "Prediction": ev["E4_pred"], "Confidence (%)": round(ev["E4_conf"] * 100, 1)},
                    {"Model": "E6 Debiased TCN", "Prediction": ev["E6_pred"], "Confidence (%)": round(ev["E6_conf"] * 100, 1)},
                    {"Model": "E7 BiLSTM", "Prediction": ev["E7_pred"], "Confidence (%)": round(ev["E7_conf"] * 100, 1)},
                    {"Model": "E8 BiLSTM-Transformer", "Prediction": ev["E8_pred"], "Confidence (%)": round(ev["E8_conf"] * 100, 1)},
                ])
                st.dataframe(
                    ev_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Confidence (%)": st.column_config.ProgressColumn(
                            "Confidence (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                    },
                    alt="Five-model stroke predictions for the selected rally event",
                )

        with right_v:
            with st.container(border=True):
                st.markdown(
                    "**:material/analytics: In-domain BWF stroke diversity vs. OOD gym domain shift**"
                    if is_bwf
                    else "**:material/analytics: Zero-shot camera-elevation domain shift (WP2 insight)**"
                )
                ds_df = pd.DataFrame({
                    "Model": ["E0 1D-CNN", "E4 ResTCN", "E6 Debiased", "E7 BiLSTM", "E8 Transformer"],
                    "Net Kill Bias (%)": [per_m[k]["net_kill_pct"] for k in ("E0", "E4", "E6", "E7", "E8")],
                    "Unique Classes": [per_m[k]["unique_classes"] for k in ("E0", "E4", "E6", "E7", "E8")],
                })
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 45, "right": 45, "top": 34, "bottom": 28},
                        "dataset": {"source": ds_df},
                        "xAxis": {"type": "category"},
                        "yAxis": [
                            {"type": "value", "name": "Net Kill %", "max": 85},
                            {"type": "value", "name": "Classes", "max": 12},
                        ],
                        "series": [
                            {
                                "type": "bar",
                                "name": "Net Kill Bias (%)",
                                "yAxisIndex": 0,
                                "encode": {"x": "Model", "y": "Net Kill Bias (%)"},
                                "itemStyle": {"color": "#F43F5E", "borderRadius": [4, 4, 0, 0]},
                            },
                            {
                                "type": "line",
                                "name": "Unique Classes",
                                "yAxisIndex": 1,
                                "encode": {"x": "Model", "y": "Unique Classes"},
                                "symbolSize": 9,
                                "lineStyle": {"width": 2.5, "color": "#10B981"},
                                "itemStyle": {"color": "#10B981"},
                            },
                        ],
                    },
                    height=275,
                    alt="Comparison of Net Kill rate and predicted stroke diversity across all 5 models on live broadcast video",
                )
                if is_bwf:
                    st.success(
                        f"On real **in-domain BWF World Tour footage** (`{real_rep['full_court_pct']}%` full-court across `{real_rep['num_rally_segments']}` rally segments), **E4 SE-ResTCN** and **E6/E7/E8** predict diverse, physically consistent strokes (`{per_m['E4']['unique_classes']}`–`{max(per_m[k]['unique_classes'] for k in per_m)}` classes) without the amateur chest-height Net Kill collapse — proving the pipeline generalizes cleanly to unseen pro BWF broadcasts!",
                        icon=":material/check_circle:",
                        title="In-Domain BWF Verification",
                    )
                else:
                    st.info(
                        "Why amateur gym video is harder than BWF broadcast: (1) ShuttleSet was labeled using GPU TrackNetV2/V3 on 30-degree overhead broadcasts, whereas CPU motion-diff on a 5-degree sunlit gym faces wall glare & ceiling exits (v6 guards 57 off-screen frames); (2) camera-elevation shift causes E4 to over-fire Net Kill (63.2%), which E6's perspective augmentation + val-debiasing cuts to **10.5%** across 8 classes. Toggle to **BWF Broadcast (2-min In-Domain)** above to see the exact domain match!",
                        icon=":material/verified_user:",
                        title="WP1 / WP2 Limitation Analysis (Honest Generalization Finding)",
                    )

            if sheet_img.exists():
                with st.container(border=True):
                    st.markdown(f"**:material/grid_view: 8-panel {v_tag.upper()} diagnostic contact sheet**")
                    st.image(
                        str(sheet_img),
                        width="stretch",
                        alt=f"Eight-panel {v_tag} 5-paradigm diagnostic contact sheet",
                    )


# ---------------------------------------------------------------------------
# VIEW 3: BENCHMARKS, ABLATIONS & Q&A EXPLORER
# ---------------------------------------------------------------------------

else:
    artifacts = load_benchmark_artifacts()
    holdout = artifacts["holdout"]
    e6_data = artifacts["e6"]
    seq_data = artifacts["seq"]
    stage_a = artifacts["stage_a"]
    eff = artifacts["efficiency"]
    env_info = artifacts["env"]

    qa_tab = st.segmented_control(
        "Benchmark section",
        options=["Ablation Ladder & Pareto", "E5 Stress & Stage A", "Confusion & Per-Class F1", "Learning Curves & Specs"],
        default="Ablation Ladder & Pareto",
        key="qa_section",
        width="stretch",
    )

    if qa_tab == "Ablation Ladder & Pareto" and holdout and seq_data and e6_data:
        rows = [
            ("E0", "Badminton1DCNN (Baseline)", "Joints (68ch)", holdout["experiments"]["E0"]["test_accuracy"] * 100, holdout["experiments"]["E0"]["test_macro_f1"] * 100, holdout["experiments"]["E0"]["test_loss"], 374156, 1.44, eff["models"]["E0_Baseline_1DCNN"]["mean_ms"] if eff else 2.42),
            ("E1", "SkeletonUpgradedNet", "Joints + Vel", holdout["experiments"]["E1"]["test_accuracy"] * 100, holdout["experiments"]["E1"]["test_macro_f1"] * 100, holdout["experiments"]["E1"]["test_loss"], 739341, 2.85, eff["models"]["E1_SkeletonUpgradedNet"]["mean_ms"] if eff else 6.44),
            ("E2", "MultiModal (Raw Shuttle)", "Joints + Pos + Raw", holdout["experiments"]["E2"]["test_accuracy"] * 100, holdout["experiments"]["E2"]["test_macro_f1"] * 100, holdout["experiments"]["E2"]["test_loss"], 938532, 3.66, eff["models"]["E2_MultiModal_Raw"]["mean_ms"] if eff else 13.28),
            ("E3", "MultiModal (Linear Interp)", "Joints + Pos + Linear", holdout["experiments"]["E3"]["test_accuracy"] * 100, holdout["experiments"]["E3"]["test_macro_f1"] * 100, holdout["experiments"]["E3"]["test_loss"], 938532, 3.66, eff["models"]["E3_MultiModal_Linear"]["mean_ms"] if eff else 13.28),
            ("E4", "MultiModalBadmintonNet (Selected)", "Stage A + SE-ResTCN", holdout["experiments"]["E4"]["test_accuracy"] * 100, holdout["experiments"]["E4"]["test_macro_f1"] * 100, holdout["experiments"]["E4"]["test_loss"], 938532, 3.66, eff["models"]["E4_MultiModal_SE_ResTCN"]["mean_ms"] if eff else 13.28),
            ("E6", "DebiasedMultiModalNet", "Stage A + Bio/Phys", e6_data["E6_debiased"]["test_accuracy"] * 100, e6_data["E6_debiased"]["test_macro_f1"] * 100, e6_data["E6_debiased"]["test_loss"], 815048, 3.18, eff["models"]["E6_DebiasedMultiModalNet"]["mean_ms"] if eff else 14.81),
            ("E7", "MultiModalBiLSTM", "Stage A + BiLSTM", seq_data["E7_BiLSTM"]["holdout"]["test_accuracy"] * 100, seq_data["E7_BiLSTM"]["holdout"]["test_macro_f1"] * 100, seq_data["E7_BiLSTM"]["holdout"]["test_loss"], 781200, 3.00, eff["models"]["E7_MultiModalBiLSTM"]["mean_ms"] if eff else 8.14),
            ("E8", "CrossModalBiLSTMTransformer", "Stage A + Cross-TF", seq_data["E8_BiLSTM_Transformer"]["holdout"]["test_accuracy"] * 100, seq_data["E8_BiLSTM_Transformer"]["holdout"]["test_macro_f1"] * 100, seq_data["E8_BiLSTM_Transformer"]["holdout"]["test_loss"], 1071024, 4.12, eff["models"]["E8_CrossModalBiLSTMTransformer"]["mean_ms"] if eff else 8.89),
        ]
        ab_df = pd.DataFrame(rows, columns=["Exp", "Architecture", "Modalities", "Test Acc (%)", "Macro-F1 (%)", "Test CE", "Params", "Size (MB)", "CPU (ms)"])

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**:material/trending_up: Locked 5-match holdout progression (`n = 3,337`)**")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 45, "right": 16, "top": 34, "bottom": 28},
                        "dataset": {"source": ab_df[["Exp", "Test Acc (%)", "Macro-F1 (%)"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 72, "max": 86, "name": "%"},
                        "series": [
                            {"type": "bar", "name": "Test Acc (%)", "encode": {"x": "Exp", "y": "Test Acc (%)"}, "itemStyle": {"color": "#38BDF8", "borderRadius": [4, 4, 0, 0]}},
                            {"type": "bar", "name": "Macro-F1 (%)", "encode": {"x": "Exp", "y": "Macro-F1 (%)"}, "itemStyle": {"color": "#10B981", "borderRadius": [4, 4, 0, 0]}},
                        ],
                    },
                    height=310,
                    alt="Test accuracy and Macro-F1 progression across experiments E0 through E8 on the unseen 5-match holdout",
                )

        with c2:
            with st.container(border=True):
                st.markdown("**:material/speed: WP2 trade-off — Macro-F1 vs. unified CPU latency**")
                pareto_pts = [
                    {"value": [float(r["CPU (ms)"]), float(r["Macro-F1 (%)"]), int(r["Params"])], "name": r["Exp"]}
                    for _, r in ab_df.iterrows()
                    if r["Exp"] in ("E0", "E1", "E4", "E6", "E7", "E8")
                ]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "item", "formatter": "{b}: {c}"},
                        "grid": {"left": 50, "right": 26, "top": 24, "bottom": 38},
                        "xAxis": {"type": "value", "name": "Classifier CPU Latency (ms)", "nameLocation": "middle", "nameGap": 24},
                        "yAxis": {"type": "value", "name": "Macro-F1 (%)", "min": 74, "max": 85},
                        "series": [
                            {
                                "type": "scatter",
                                "symbolSize": 22,
                                "label": {"show": True, "formatter": "{b}", "position": "top", "color": "#F1F5F9"},
                                "itemStyle": {"color": "#38BDF8"},
                                "data": pareto_pts,
                            }
                        ],
                    },
                    height=310,
                    alt="Scatter plot of unseen holdout Macro-F1 versus controlled single-clip CPU inference latency across model paradigms",
                )

        with st.container(border=True):
            st.markdown("**:material/table_chart: Complete holdout & unified CPU efficiency summary**")
            st.dataframe(
                ab_df,
                hide_index=True,
                width="stretch",
                alt="Complete holdout accuracy, Macro-F1, cross-entropy, parameter count, size, and unified CPU latency table",
            )

    elif qa_tab == "E5 Stress & Stage A" and holdout and stage_a:
        e5 = holdout["e5_robustness"]
        scenarios = [
            ("Natural Test", "clean_natural"),
            ("30% Blackout", "blackout_30"),
            ("50% Blackout", "blackout_50"),
            ("70% Blackout", "blackout_70"),
            ("10 FPS Slow", "slow_10fps"),
            ("50% + Jitter", "blackout50_jitter"),
        ]
        e5_rows = []
        for lbl, key in scenarios:
            e2_a = e5[key]["E2_raw"]["acc"] * 100
            e3_a = e5[key]["E3_linear"]["acc"] * 100
            e4_a = e5[key]["E4_proposed"]["acc"] * 100
            e5_rows.append({"Scenario": lbl, "E2 Raw": round(e2_a, 2), "E3 Linear": round(e3_a, 2), "E4 Proposed": round(e4_a, 2)})
        e5_df = pd.DataFrame(e5_rows)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**:material/shield: E5 end-to-end robustness under bad lighting & slow FPS**")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": 45, "right": 18, "top": 34, "bottom": 34},
                        "dataset": {"source": e5_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 66, "max": 86, "name": "Acc (%)"},
                        "series": [
                            {"type": "line", "name": "E2 Raw", "encode": {"x": "Scenario", "y": "E2 Raw"}, "lineStyle": {"type": "dashed", "color": "#F43F5E"}, "itemStyle": {"color": "#F43F5E"}},
                            {"type": "line", "name": "E3 Linear", "encode": {"x": "Scenario", "y": "E3 Linear"}, "lineStyle": {"type": "dotted", "width": 2.2, "color": "#F59E0B"}, "itemStyle": {"color": "#F59E0B"}},
                            {
                                "type": "line",
                                "name": "E4 Proposed",
                                "encode": {"x": "Scenario", "y": "E4 Proposed"},
                                "lineStyle": {"width": 3, "color": "#38BDF8"},
                                "itemStyle": {"color": "#38BDF8"},
                                "markLine": {
                                    "symbol": "none",
                                    "lineStyle": {"color": "#94A3B8", "type": "dashed"},
                                    "label": {"formatter": "E0 Baseline 77.7%", "color": "#CBD5E1"},
                                    "data": [{"yAxis": 77.7}],
                                },
                            },
                        ],
                    },
                    height=320,
                    alt="End-to-end classification accuracy under increasing shuttle blackout and 10 FPS degradation showing E4 staying above 81.8 percent while E2 and E3 collapse",
                )

        with c2:
            with st.container(border=True):
                st.markdown("**:material/timeline: Stage A 720p trajectory recovery error (lower is better)**")
                sb = stage_a["stress_benchmark"]
                reg_map = [
                    ("Mild (4-8f)", "mild_blackout"),
                    ("Severe (12-16f)", "severe_bad_lighting"),
                    ("Slow 10 FPS", "slow_fps_10fps"),
                    ("Blackout+Jitter", "bad_lighting_plus_jitter"),
                ]
                sa_df = pd.DataFrame([
                    {
                        "Regime": lbl,
                        "Linear (px)": sb[k]["Linear"]["mean_pixel_err_720p"],
                        "ShuttleOnly TCN (px)": sb[k]["ShuttleOnly_TCN"]["mean_pixel_err_720p"],
                        "PoseGuided TCN (px)": sb[k]["PoseGuided_TCN"]["mean_pixel_err_720p"],
                    }
                    for lbl, k in reg_map
                ])
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 48, "right": 16, "top": 34, "bottom": 34},
                        "dataset": {"source": sa_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "720p px"},
                        "series": [
                            {"type": "bar", "name": "Linear (px)", "encode": {"x": "Regime", "y": "Linear (px)"}, "itemStyle": {"color": "#64748B"}},
                            {"type": "bar", "name": "ShuttleOnly TCN (px)", "encode": {"x": "Regime", "y": "ShuttleOnly TCN (px)"}, "itemStyle": {"color": "#F59E0B"}},
                            {"type": "bar", "name": "PoseGuided TCN (px)", "encode": {"x": "Regime", "y": "PoseGuided TCN (px)"}, "itemStyle": {"color": "#10B981"}},
                        ],
                    },
                    height=320,
                    alt="Stage A shuttlecock recovery mean pixel error across four degradation regimes comparing Linear, ShuttleOnly TCN, and PoseGuided TCN",
                )

    elif qa_tab == "Confusion & Per-Class F1" and holdout:
        c1, c2 = st.columns([1.0, 1.15], gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**:material/trending_up: Per-class F1 breakthroughs (E0 baseline -> E4 selected)**")
                e0_pc = {r["class_name"]: r["f1"] * 100 for r in holdout["experiments"]["E0"]["per_class"]}
                e4_pc = {r["class_name"]: r["f1"] * 100 for r in holdout["experiments"]["E4"]["per_class"]}
                pc_df = pd.DataFrame([
                    {"Stroke": c, "E0 F1 (%)": round(e0_pc[c], 1), "E4 F1 (%)": round(e4_pc[c], 1), "Gain": round(e4_pc[c] - e0_pc[c], 1)}
                    for c in STROKE_CLASSES
                ]).sort_values("Gain", ascending=True)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 118, "right": 18, "top": 30, "bottom": 26},
                        "dataset": {"source": pc_df[["Stroke", "E0 F1 (%)", "E4 F1 (%)"]]},
                        "xAxis": {"type": "value", "min": 40, "max": 100, "name": "F1 %"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {"type": "bar", "name": "E0 F1 (%)", "encode": {"x": "E0 F1 (%)", "y": "Stroke"}, "itemStyle": {"color": "#64748B"}},
                            {"type": "bar", "name": "E4 F1 (%)", "encode": {"x": "E4 F1 (%)", "y": "Stroke"}, "itemStyle": {"color": "#38BDF8"}},
                        ],
                    },
                    height=420,
                    alt="Per-class F1 comparison between E0 baseline and E4 selected model across all 12 badminton stroke classes",
                )

        with c2:
            with st.container(border=True):
                cm_choice = st.segmented_control(
                    "Inspect confusion matrix",
                    options=["E4 Selected (84.03%)", "E0 Baseline (77.70%)"],
                    default="E4 Selected (84.03%)",
                    key="cm_toggle",
                    width="stretch",
                )
                cm_raw = np.array(
                    holdout["experiments"]["E4" if "E4" in cm_choice else "E0"]["confusion_matrix"],
                    dtype=np.float64,
                )
                cm_pct = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1.0) * 100.0
                cm_pts = [
                    [int(c), int(r), round(float(cm_pct[r, c]), 1)]
                    for r in range(12)
                    for c in range(12)
                ]
                short_cls = [c.replace("Defensive Block", "Def Block").replace("Cross-Court Net", "Cross-Net") for c in STROKE_CLASSES]
                st.echarts_chart(
                    {
                        "tooltip": {"position": "top"},
                        "grid": {"left": 92, "right": 56, "top": 14, "bottom": 82},
                        "xAxis": {"type": "category", "data": short_cls, "axisLabel": {"rotate": 35, "fontSize": 10}},
                        "yAxis": {"type": "category", "data": short_cls, "inverse": True, "axisLabel": {"fontSize": 10}},
                        "visualMap": {
                            "min": 0,
                            "max": 100,
                            "right": 4,
                            "top": "center",
                            "inRange": {"color": ["#0B1120", "#1D4ED8", "#38BDF8", "#A5F3FC"]},
                        },
                        "series": [
                            {
                                "type": "heatmap",
                                "name": "Recall %",
                                "data": cm_pts,
                                "label": {"show": True, "fontSize": 9},
                            }
                        ],
                    },
                    height=400,
                    alt=f"Row-normalized confusion matrix heatmap for {cm_choice}",
                )

    else:
        # Learning Curves & Hardware/Environment Specs
        hists = artifacts["histories"]
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**:material/show_chart: Training & validation loss convergence (E0 vs. E4)**")
                h0, h4 = hists["E0"], hists["E4"]
                if h0 and h4:
                    max_ep = max(len(h0["epoch"]), len(h4["epoch"]))
                    lc_df = pd.DataFrame({
                        "Epoch": [str(e) for e in range(1, max_ep + 1)],
                        "E0 Train CE": h0["train_loss"] + [None] * (max_ep - len(h0["epoch"])),
                        "E0 Val CE": h0["val_loss"] + [None] * (max_ep - len(h0["epoch"])),
                        "E4 Train Focal": h4["train_loss"] + [None] * (max_ep - len(h4["epoch"])),
                        "E4 Val CE": h4["val_loss"] + [None] * (max_ep - len(h4["epoch"])),
                    })
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "legend": {"top": 0},
                            "grid": {"left": 46, "right": 16, "top": 36, "bottom": 28},
                            "dataset": {"source": lc_df},
                            "xAxis": {"type": "category", "name": "Epoch"},
                            "yAxis": {"type": "value", "name": "Loss"},
                            "series": [
                                {"type": "line", "name": "E0 Train CE", "encode": {"x": "Epoch", "y": "E0 Train CE"}, "showSymbol": False, "lineStyle": {"type": "dashed", "color": "#94A3B8"}},
                                {"type": "line", "name": "E0 Val CE", "encode": {"x": "Epoch", "y": "E0 Val CE"}, "showSymbol": False, "lineStyle": {"width": 2.2, "color": "#F43F5E"}},
                                {"type": "line", "name": "E4 Train Focal", "encode": {"x": "Epoch", "y": "E4 Train Focal"}, "showSymbol": False, "lineStyle": {"type": "dashed", "color": "#7DD3FC"}},
                                {"type": "line", "name": "E4 Val CE", "encode": {"x": "Epoch", "y": "E4 Val CE"}, "showSymbol": False, "lineStyle": {"width": 2.6, "color": "#38BDF8"}},
                            ],
                        },
                        height=300,
                        alt="Training and validation loss curves comparing E0 baseline overfitting versus E4 regularization stability",
                    )

        with c2:
            with st.container(border=True):
                st.markdown("**:material/memory: Environment & controlled CPU benchmark specs**")
                if env_info:
                    spec_rows = [
                        {"Specification": "CPU", "Value": f"{env_info['cpu_model']} ({env_info['logical_cores']} logical cores)"},
                        {"Specification": "System RAM", "Value": f"{env_info['ram_gb']} GB"},
                        {"Specification": "Accelerator", "Value": env_info["gpu_name"]},
                        {"Specification": "OS", "Value": env_info["os"]},
                        {"Specification": "Python / PyTorch", "Value": f"Python {env_info['python_version']} · PyTorch {env_info['packages']['torch']}"},
                        {"Specification": "PyTorch CPU Threads", "Value": str(env_info["torch_num_threads"])},
                    ]
                    st.table(pd.DataFrame(spec_rows))
                if eff:
                    e2e_rows = [
                        {
                            "Pipeline": k.replace("EndToEnd_", ""),
                            "Params": f"{v['total_params']:,}",
                            "Size (MB)": v["total_checkpoint_mb"],
                            "Mean (ms)": v["mean_ms"],
                            "P95 (ms)": v["p95_ms"],
                            "Clips/s": v["throughput_clips_per_sec"],
                        }
                        for k, v in eff["end_to_end_pipelines"].items()
                    ]
                    st.dataframe(
                        pd.DataFrame(e2e_rows),
                        hide_index=True,
                        width="stretch",
                        alt="Controlled single-session end-to-end CPU latency and throughput table",
                    )
