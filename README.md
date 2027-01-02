# Pose-Guided Shuttlecock Trajectory Recovery & Multi-Modal Badminton Stroke Recognition

**Course:** ERA 222 — Deep Learning (Final Project)  
**Institution:** Xiamen University Malaysia  
**Lecturer:** Toa Chean Khim  
**Track:** Skeleton / Pose-Landmark & Multi-Modal Sports Analytics  

---

## 1. Project Overview & Selected Final Model

This repository extends the coursework **`Badminton1DCNN`** skeleton-only baseline into a unified, leak-free **two-stage CPU-deployable deep learning pipeline**:

1. **Stage A — `PoseGuidedShuttleInpainter` (Bidirectional Multi-Scale Dilated Residual TCN, `592,450` params):**  
   A full 32,203-clip audit of `ShuttleSet` (`dataset_npy`) revealed that **38.93%–44.61% of real broadcast clips contain ≥1 missing `(0, 0)` shuttlecock frame** (`38.72%–44.43%` partial dropout plus `56` all-zero clips, with 90th-percentile contiguous blackout bursts of **13–16 frames**), and ~60% of training clips are captured at lower PAL frame rates (24–25 FPS). Classical linear/spline interpolators fail at sharp racket-impact bends when the shuttle disappears under bad lighting, motion blur, or slow FPS. Conditioning trajectory recovery on **both players' 2D skeletons + velocities (`joints`) and court positions (`pos`)** reconstructs physically consistent 30-FPS arcs even across 12–16 frame blackouts and 3× slow-FPS subsampling.

2. **Stage B — Selected Final Model `E4: MultiModalBadmintonNet` (Multi-Scale SE-ResTCN + Gated Cross-Modal Fusion + Temporal Attention, `938,532` params):**  
   Selected strictly via **highest validation Macro-F1 (`82.17%`) and validation Accuracy (`83.47%`)** on the 5-match validation split without peeking at the locked test holdout. Fuses **pose kinematics (`joints + Δjoints`)**, **global court context (`pos + Δpos + inter-player vector`)**, and **Stage A recovered shuttlecock kinematics (position, velocity, speed, acceleration, flight heading, shuttle-to-player vectors, net proximity, visibility mask)** with learned per-frame modality gates, temporal self-attention pooling, exact raw-space **Court-Mirror Horizontal Flip Augmentation**, and **Class-Balanced Focal Loss with Label Smoothing**.

3. **Comparative Architectural & Generalization Studies (`E5`–`E8`):**  
   - **E5:** End-to-end degradation stress test across severe bad-lighting blackouts (`30% / 50% / 70%`), `10 FPS` slow video, and detector jitter.
   - **E6 (`DebiasedMultiModalNet`):** Viewpoint-invariant biomechanical/physics features + synthetic camera-elevation augmentation + validation-only logit debiasing for zero-shot cross-camera generalization (`real_match.mp4`).
   - **E7 (`MultiModalBiLSTM`):** Recurrent paradigm comparison achieving lowest test cross-entropy (`0.4447`) and **2.24× faster classifier CPU latency**.
   - **E8 (`CrossModalBiLSTMTransformer`):** Hybrid cross-modal attention + BiLSTM + 2-layer Transformer Encoder providing global `30×30` frame-to-frame self-attention explainability.

---

## 2. Verified Experimental Results (Locked 5-Match Holdout, `n = 3,337`)

All experiments share the exact group-agreed **match-disjoint split** (`30` train matches = `24,866` clips, `5` val matches = `4,000` clips, `5` unseen test matches `[39, 40, 42, 43, 44]` = `3,337` clips; **0 shared matches**, train-only normalization, validation-only model selection).

### 2.1 Stage A — Shuttlecock Trajectory Recovery Stress Benchmark (`n = 2,038` Clean Unseen Test Clips)

Mean Masked Euclidean Error in **720p pixels** (lower is better; full MAE/RMSE/Impact-Window metrics in [`results/stage_a_trajectory_metrics.json`](results/stage_a_trajectory_metrics.json)):

| Degradation Regime | Nearest | Linear | Cubic Spline | ShuttleOnly TCN (Ablation) | **PoseGuided TCN (Proposed)** | Gain vs. Linear |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mild Blackout (4–8 frames)** | 52.45 px | 46.19 px | 71.90 px | 36.48 px | **35.99 px** | **-22.1%** |
| **Severe Bad Lighting (12–16 frames)** | 76.71 px | 73.17 px | 97.10 px | 48.07 px | **44.93 px** | **-38.6%** |
| **Slow FPS (30 → 10 FPS, 3× SR)** | 33.06 px | 29.46 px | 32.73 px | 26.43 px | **25.80 px** | **-12.4%** |
| **Bad Lighting + Jitter & 5% Spikes** | 87.24 px | 77.56 px | 182.23 px | 58.05 px | **51.36 px** | **-33.8%** |

### 2.2 Stage B — Ablation Ladder & Controlled Single-Session CPU Benchmark (`n = 3,337`)

All latency and checkpoint sizes below are measured under **one strictly controlled single-session CPU protocol** (`batch_size=1`, `20` warmup runs, `100` timed runs, `AMD Ryzen 5 7520U`, `8` logical cores, `15.28 GB RAM`; full median/P95/memory data in [`results/unified_efficiency_benchmark.json`](results/unified_efficiency_benchmark.json)):

| Exp | Model & Modalities | Test Acc | Macro-F1 | Weighted-F1 | Test CE | Params | Checkpoint | Classifier CPU (ms) | End-to-End CPU (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0** | `Badminton1DCNN` (Coursework Baseline, Joints 68ch) | 77.70% | 75.54% | 77.32% | 0.6420 | 374,156 | 1.44 MB | 2.36 ms | 2.36 ms |
| **E1** | `SkeletonUpgradedNet` (SE-ResTCN + Attn + MirrorAug + Focal) | 80.19% | 78.40% | 79.96% | 0.5398 | 739,341 | 2.85 MB | 7.36 ms | 7.36 ms |
| **E2** | `MultiModalBadmintonNet` (Joints + Pos + Raw Noisy Shuttle) | 82.98% | 81.66% | 82.52% | 0.4773 | 938,532 | 3.66 MB | 13.56 ms | 13.56 ms |
| **E3** | `MultiModalBadmintonNet` (Joints + Pos + Linear-Interp Shuttle) | 82.83% | 81.57% | 82.47% | 0.4670 | 938,532 | 3.66 MB | 14.70 ms | 14.70 ms |
| **E4** | **`MultiModalBadmintonNet` (Selected Final Model, Stage A + B)** | **84.03%** | **83.09%** | **83.77%** | **0.4585** | 938,532 | 3.66 MB (+2.30 MB Stage A) | 14.56 ms | **21.22 ms** (47.1 clips/s) |
| **E6** | `DebiasedMultiModalNet` (Bio + Physics + CamElevAug + Val-Debias) | 82.32% | 81.22% | 81.96% | 0.4982 | 815,048 | 3.18 MB | 14.60 ms | 21.26 ms (47.0 clips/s) |
| **E7** | **`MultiModalBiLSTM` (2-Layer BiLSTM + Gated Fusion)** | 83.04% | 81.65% | 82.60% | **0.4447** | 781,200 | 3.00 MB | **6.49 ms** | **13.15 ms** (76.0 clips/s) |
| **E8** | **`CrossModalBiLSTMTransformer` (Cross-Attn + BiLSTM + 2L TF)** | 82.80% | 81.51% | 82.51% | 0.4809 | 1,071,024 | 4.12 MB | **7.98 ms** | **14.64 ms** (68.3 clips/s) |

> **4-Paradigm WP2 Engineering Trade-Off Summary (`1D-CNN` vs. `SE-ResTCN` vs. `BiLSTM` vs. `Hybrid Transformer`):**
> - **E4 (`SE-ResTCN`, Selected Final Model):** Peak clean broadcast accuracy (**84.03% Acc / 83.09% Macro-F1**) thanks to local multi-scale convolutional inductive bias on 30-frame clips.
> - **E7 (`MultiModalBiLSTM`):** Best probability calibration (**lowest Test CE = `0.4447`**), **2.24× faster classifier CPU latency (`6.49 ms`, `13.15 ms` end-to-end)**, fewer parameters (`781K`), and **edges out E4 under harsh 50% blackout (`82.29%`) and 10-FPS slow video (`82.89%`)**.
> - **E8 (`CrossModalBiLSTMTransformer`):** Fast (`7.98 ms` classifier) with **global `30×30` multi-head self-attention & cross-modal attention explainability**, demonstrating the classic capacity-vs-dataset-size trade-off on 30 training matches (`1.07M` params).
> - **E6 (`DebiasedMultiModalNet`):** Eliminates `Net Kill` over-prediction bias (`R - P: +19.3% → +1.6%` on ShuttleSet; `63.2% → 10.5%` across `19` active rally events and `8` diverse stroke classes zero-shot on chest-height amateur gym video `real_match.mp4`).

**Major Per-Class F1 Breakthroughs (E0 Baseline → E4 Selected):**
- **Net Kill:** `64.65%` → **`81.08%`** (`+16.43%`)
- **Cross-Court Net:** `54.64%` → **`69.04%`** (`+14.40%`)
- **Push:** `54.74%` → **`68.73%`** (`+13.99%`; `Push → Lob/Lift` confusion dropped from `42.1%` to `32.9%`)
- **Drive:** `54.76%` → **`66.67%`** (`+11.91%`)
- **Lob / Lift:** `73.80%` → **`81.93%`** (`+8.13%`)
- **Clear:** `88.52%` → **`93.92%`** (`+5.40%`)
- **Smash:** `83.04%` → **`87.47%`** (`+4.43%`; `Smash → Drop` errors cut nearly in half from `9.7%` to `5.5%`)

### 2.3 E5 End-to-End Robustness Under Simulated Bad Lighting & Slow FPS (`n = 3,337`)

When shuttle detections fail severely, naive multi-modal models (**E2 Raw**, **E3 Linear**) collapse *below* the skeleton-only baseline (`77.70%`), whereas our **Stage A Recovery + Stage B Gated Fusion (E4)** remains resilient above **81.8%**:

| Harsh Video Scenario | E2 Raw Shuttle | E3 Linear Interp | **E4 Selected (Stage A + B)** | Gain vs. Linear |
| :--- | :---: | :---: | :---: | :---: |
| **Natural Test Set** | 82.98% (81.66% F1) | 82.83% (81.57% F1) | **84.03% (83.09% F1)** | +1.20% Acc |
| **30% Bad-Light Blackout** | 79.77% (78.26% F1) | 80.73% (79.43% F1) | **83.37% (82.52% F1)** | +2.64% Acc |
| **50% Bad-Light Blackout** | 76.45% (75.34% F1) | 77.23% (76.06% F1) | **82.20% (80.80% F1)** | **+4.97% Acc** |
| **70% Bad-Light Blackout** | 70.57% (69.25% F1) | 70.54% (68.89% F1) | **81.81% (80.92% F1)** | **+11.27% Acc (+12.03% F1)** |
| **Slow Video (10 FPS)** | 69.79% (66.51% F1) | 74.65% (72.72% F1) | **82.68% (81.50% F1)** | **+8.03% Acc (+8.78% F1)** |
| **50% Blackout + Jitter** | 72.70% (70.85% F1) | 74.80% (73.24% F1) | **82.41% (81.26% F1)** | **+7.61% Acc (+8.02% F1)** |

---

## 3. Repository Structure

```text
ERA222_Final_Project_Badminton/
├── .streamlit/
│   └── config.toml               # Broadcast dark sports-analytics theme for Hawk-Eye Studio
├── src/
│   ├── data_pipeline.py          # Leak-free 3-modality loader, match-disjoint asserts, mask-aware resampling
│   ├── baseline_model.py         # Exact coursework Badminton1DCNN baseline (374,156 params)
│   ├── shuttle_inpainter.py      # Stage A PoseGuidedShuttleInpainter + degradation simulator + classical baselines
│   ├── multimodal_model.py       # Stage B MultiModalBadmintonNet (E4), SkeletonUpgradedNet (E1), DebiasedMultiModalNet (E6)
│   ├── sequence_models.py        # MultiModalBiLSTM (E7) & CrossModalBiLSTMTransformer (E8)
│   ├── hawkeye_canvas.py         # 60-FPS BWF 3D-perspective broadcast court component (Streamlit CCv2)
│   └── pipeline_story.py         # Scrollable 7-stage visual animated Pipeline Story walkthrough (CCv2)
├── checkpoints/                  # Saved PyTorch checkpoints & train-only norm_stats.npz (all <= 4.2 MB)
│   ├── baseline_1dcnn.pt         # E0 baseline
│   ├── shuttle_inpainter_only.pt # Stage A ablation
│   ├── shuttle_inpainter.pt      # Stage A proposed PoseGuidedShuttleInpainter
│   ├── best_E1_skeleton.pt       # E1 upgraded skeleton-only
│   ├── best_E2_raw_shuttle.pt    # E2 raw noisy shuttle ablation
│   ├── best_E3_linear_shuttle.pt # E3 linear interpolation ablation
│   ├── best_multimodal.pt        # E4 Selected Final Model (MultiModalBadmintonNet)
│   ├── best_E6_debiased.pt       # E6 DebiasedMultiModalNet + e6_debias_params.npz
│   ├── best_E7_bilstm.pt         # E7 MultiModalBiLSTM
│   ├── best_E8_transformer.pt    # E8 CrossModalBiLSTMTransformer
│   └── norm_stats.npz            # Train-only Z-score normalization stats
├── dataset_npy/                  # Complete ShuttleSet preprocessed 3-modality dataset (train/val/test, 100,443 .npy files)
├── sample_inputs/                # 10 curated unseen holdout clips (.npz + manifest.json) for instant CPU demos
├── results/
│   ├── dataset_audit.json                 # Full 32,203-clip 3-modality audit
│   ├── environment_info.json              # Captured CPU/RAM/OS/Python/PyTorch hardware snapshot
│   ├── unified_efficiency_benchmark.json  # Controlled single-session CPU latency & memory benchmark (all models)
│   ├── error_analysis_summary.json        # Per-class gains, top confusion pairs & real-video domain-shift summary
│   ├── experiment_log.csv / .json         # Systematic validation experiment log (E0–E8)
│   ├── stage_a_trajectory_metrics.json    # Stage A 4-regime stress benchmark
│   ├── final_holdout_metrics.json         # Locked 5-match holdout evaluation (E0–E4 + E5 stress test)
│   ├── e6_holdout_comparison.json         # E6 holdout & debiasing comparison
│   ├── sequence_models_holdout.json       # E7 BiLSTM & E8 BiLSTM-Transformer holdout + stress results
│   ├── birdeye_bwf_annotated.mp4          # TrackNetV3 + Stage A 2-min BWF broadcast output video (Git LFS)
│   ├── birdeye_bwf_report.json / _diagnostic_sheet.png # TrackNetV3 + Stage A BWF report (102 events, 81.08%→86.23%)
│   ├── wtf2026_farhan_antonsen_annotated.mp4 # TrackNetV3 + Stage A BWF WTF 2026 output video (Git LFS)
│   ├── wtf2026_farhan_antonsen_report.json / _diagnostic_sheet.png # BWF WTF 2026 report (91 events, 79.37%→84.99%)
│   ├── real_match_v6_all_paradigms_*.json/.png # Zero-shot v6 OOD amateur gym evaluation & sheet
│   ├── real_match_v7_* & real_match_filtered_* # TrackNetV3 OOD amateur gym comparison reports & sheets
│   ├── history_E*.json                    # Per-epoch training & validation histories (E0–E8)
│   └── figures/                           # 10 publication-grade diagnostic, learning-curve & comparison plots
├── app.py                        # Primary Live Demo: Broadcast Badminton Hawk-Eye Studio (Streamlit 1.67+)
├── infer.py                      # Zero-retraining CPU inference CLI (supports E0/E4/E6/E7/E8 & --all-models)
├── demo_app.py                   # Lightweight offline desktop fallback GUI (Tkinter + Matplotlib)
├── benchmark_and_audit.py        # Reproducible unified CPU benchmark, learning curves & error analysis script
├── train_baseline.py             # Reproduces E0 baseline
├── train_inpainter.py            # Trains Stage A & runs 4-regime stress benchmark
├── train_classifier.py           # Runs Stage B ablations (E1–E4)
├── train_debiased_e6.py          # Trains & evaluates E6 DebiasedMultiModalNet
├── train_sequence_models.py      # Trains & evaluates E7 BiLSTM & E8 BiLSTM-Transformer
├── evaluate_final.py             # Locked 5-match holdout evaluation, E5 stress test & figures
├── annotate_bwf_video.py         # 2-min in-domain BWF World Tour broadcast annotator (birdeye_landscape.mp4)
├── test_real_video.py            # Zero-shot OOD amateur gym video pipeline (real_match.mp4)
├── requirements.txt
└── README.md
```

---

## 4. Environment & Hardware Setup

Verified on **Windows 11 (`AMD64`)**, **AMD Ryzen 5 7520U (8 logical cores)**, **15.28 GB RAM**, **CPU-only (no GPU required)**, **Python 3.13.9**, **PyTorch 2.15.0+cpu**, and **Streamlit 1.67.0** (full snapshot in [`results/environment_info.json`](results/environment_info.json)):

```bash
pip install -r requirements.txt
```

*(On Windows with the Python Launcher, replace `python` with `py` in the commands below.)*

---

## 5. Quickstart: Zero-Retraining CPU Inference & Live Demonstration

No dataset download or retraining is required — all trained checkpoints (`checkpoints/`) and 10 curated unseen holdout clips (`sample_inputs/`) are included in this repository.

### Option A — Flagship Live Demo: Broadcast Badminton Hawk-Eye Studio (`app.py`)
```bash
python -m streamlit run app.py
```
- **Pipeline Story Tab:** 7 spacious, scrollable visual stages with looping HTML5 Canvas animations walking through raw video/YOLO11n-Pose, v6 4-state tracking, leak-free splits, E0 baseline, Stage A recovery, Stage B gated fusion, and CPU deployment.
- **Live CPU Hawk-Eye Tab:** Prominent Bundled vs. **Upload Custom `.npz` Clip** bar (with one-click sample `.npz` download), one-click presentation presets, live Bad-Light Blackout / Capture FPS / Noise sliders, **60-FPS BWF Broadcast 3D-Perspective Court** (exact 3×3 projective homography + 3D rising net mesh + Raw Tensor toggle), All-5 Paradigm Live CPU Arena (`E0/E4/E6/E7/E8`), interactive ECharts explainability, and one-click backup PNG/GIF export.
- **Real-Match Showcase Tab:** Interactive v6 physics-guarded (and v5 legacy comparison) 19-event zero-shot rally browser on `real_match.mp4` demonstrating optical de-glaring, explicit `OUT_OF_VIEW` ceiling guards, racket-blur rejection, and E6 Net Kill debiasing (`63.2% → 10.5%`).
- **Benchmarks & Q&A Tab:** Interactive Ablation Ladder, WP2 Pareto chart, E5 Stress Curves, Confusion Matrix toggle, and hardware/efficiency specs.

### Option B — One-Command CPU Inference CLI (`infer.py`)
```bash
# Default selected model (E4) on Push clip under simulated 12-frame blackout + 15 FPS:
python infer.py

# Run All-5 Paradigm Live CPU Arena (E0 vs E4/E6/E7/E8) on one command:
python infer.py --all-models --sample sample_inputs/01_push_baseline_fail_ours_pass.npz --blackout-frames 12 --slow-fps 15

# Test E6 Debiased TCN on Cross-Court Net under 14-frame blackout:
python infer.py --model E6 --sample sample_inputs/02_crosscourt_baseline_fail_ours_pass.npz --blackout-frames 14 --slow-fps 15
```

### Option C — Lightweight Offline Desktop GUI Fallback (`demo_app.py`)
```bash
python demo_app.py
```

### Re-run Unified CPU Efficiency Benchmark & Learning Curves (Zero Retraining)
```bash
python benchmark_and_audit.py
```

---

## 6. Dataset Acquisition, Licensing & Full Training Reproduction

### Dataset Provenance, License & Usage Conditions (Task 1.ii)
- **Dataset:** `ShuttleSet_data_merged (25 classes)` → `(seq_len=30) dataset_npy` (32,203 labeled clips across 40 professional singles matches after dropping 1,278 `未知球種` unknown clips).
- **Authorized Source URLs:**
  - Preprocessed pose + court + shuttle `.npy` release: [BST-Badminton-Stroke-type-Transformer](https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer)
  - Upstream benchmark dataset: [ShuttleSet / CoachAI-Projects (KDD '23)](https://github.com/wywyWang/CoachAI-Projects) by Wang et al. (2023).
- **Download Date:** November 2026 (`dataset_npy` local snapshot timestamp `2026-11-28`).
- **License & Usage Conditions:** Provided for **academic and non-commercial research/educational use** under the upstream ShuttleSet / CoachAI academic terms. Per course assessment requirements, the preprocessed `dataset_npy/` files are included directly in this individual submission repository strictly for non-commercial grading and full training reproducibility alongside 10 small unseen holdout `.npz` test samples (`sample_inputs/`, ~11 KB each) and the two TrackNetV3 + Stage A annotated broadcast output videos (`results/birdeye_bwf_annotated.mp4` and `results/wtf2026_farhan_antonsen_annotated.mp4`, stored via **Git LFS** — run `git lfs pull` if cloning without automatic LFS download).

### Reproducing Training & Evaluation From Scratch
1. Ensure `dataset_npy/{train,val,test}/` is present (already bundled in this repository; also downloadable from the authorized upstream sources above).
2. Run the complete pipeline sequentially:

```bash
# 1. Verify zero match overlap & build leak-free 3-modality cache:
python src/data_pipeline.py

# 2. Reproduce coursework baseline (E0):
python train_baseline.py

# 3. Train Stage A inpainters, run 4-regime stress benchmark & recover missing shuttles:
python train_inpainter.py

# 4. Train Stage B ablations (E1–E4) using validation-only model selection:
python train_classifier.py --exp all --epochs 20

# 5. Run locked one-shot evaluation on the 5 unseen holdout matches, E5 stress test & generate figures:
python evaluate_final.py

# 6. (Optional) Train comparative generalization & sequence paradigm studies (E6, E7, E8):
python train_debiased_e6.py --epochs 20
python train_sequence_models.py --epochs-lstm 20 --epochs-tf 22

# 7. Run unified single-session CPU latency/memory benchmark & complete train/val curves:
python benchmark_and_audit.py
```

---

## 7. Anti-Leakage & Reproducibility Checklist
- **Match-Disjoint Splits:** Programmatic `assert` checks verify `0` shared match IDs across `train` (30 matches), `val` (5 matches), and `test` (5 matches).
- **Zero Label-Side Peeking:** Both players' skeletons and positions are always retained; `Top_`/`Bottom_` folder prefixes are stripped at load time and never passed to any model.
- **Mask-Aware Resampling:** Observed non-zero shuttle and player position frames are resampled strictly across valid observations so `(0, 0)` dropouts never contaminate neighboring timestamps.
- **Train-Only Scaling & Augmentation:** Z-score statistics (`checkpoints/norm_stats.npz`) and class weights are fitted strictly on `train`; court-mirror and camera-elevation augmentations operate strictly on training mini-batches.
- **Strict Holdout Isolation:** Every checkpoint and E6 logit-debias offset is fitted strictly on `val`. `E4` is the primary validation-selected final model (`val_macro_f1 = 82.17%`); `E6`–`E8` are documented comparative studies evaluated on the same locked 5-match holdout for fair WP2 architectural comparison.
