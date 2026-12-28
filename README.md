# Pose-Guided Shuttlecock Trajectory Recovery & Multi-Modal Badminton Stroke Recognition

**Course:** ERA 222 — Deep Learning (Final Project)  
**Institution:** Xiamen University Malaysia  
**Lecturer:** Toa Chean Khim  
**Track:** Skeleton / Pose-Landmark & Multi-Modal Sports Analytics  

---

## 1. Project Overview

This repository extends the coursework **`Badminton1DCNN`** skeleton-only baseline into a unified, leak-free **two-stage CPU-deployable deep learning pipeline**:

1. **Stage A — `PoseGuidedShuttleInpainter` (Bidirectional Multi-Scale Dilated Residual TCN, `592,450` params):**  
   A full 32,203-clip audit of `ShuttleSet` (`dataset_npy`) revealed that **38.7%–44.4% of real broadcast clips contain missing `(0, 0)` shuttlecock detections** (with 90th-percentile contiguous blackout bursts of **13–16 frames**), and ~60% of training clips are captured at lower PAL frame rates (24–25 FPS). Classical linear/spline interpolators fail at sharp racket-impact bends when the shuttle disappears under bad lighting, motion blur, or slow FPS. Conditioning trajectory recovery on **both players' 2D skeletons + velocities (`joints`) and court positions (`pos`)** reconstructs physically consistent 30-FPS arcs even across 12–16 frame blackouts and 3× slow-FPS subsampling.

2. **Stage B — `MultiModalBadmintonNet` (Multi-Scale SE-ResTCN + Gated Cross-Modal Fusion + Temporal Attention, `938,532` params):**  
   Fuses **pose kinematics (`joints + Δjoints`)**, **global court context (`pos + Δpos + inter-player vector`)**, and **Stage A recovered shuttlecock kinematics (position, velocity, speed, acceleration, flight heading, shuttle-to-player vectors, net proximity, visibility mask)** with learned per-frame modality gates, temporal self-attention pooling, exact raw-space **Court-Mirror Horizontal Flip Augmentation**, and **Class-Balanced Focal Loss with Label Smoothing**.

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

### 2.2 Stage B — Ablation Ladder & Final Holdout Comparison (`n = 3,337`)

| Exp | Model & Modalities | Test Acc | Macro-F1 | Weighted-F1 | Test CE | Params | Checkpoint | CPU Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0** | `Badminton1DCNN` (Coursework Baseline, Joints 68ch) | 77.70% | 75.54% | 77.32% | 0.6420 | 374,156 | 1.44 MB | 2.42 ms |
| **E1** | `SkeletonUpgradedNet` (SE-ResTCN + Attn + MirrorAug + Focal, Joints only) | 80.19% | 78.40% | 79.96% | 0.5398 | 739,341 | 2.85 MB | 6.44 ms |
| **E2** | `MultiModalBadmintonNet` (Joints + Pos + Raw Noisy Shuttle) | 82.98% | 81.66% | 82.52% | 0.4773 | 938,532 | 3.66 MB | 13.28 ms |
| **E3** | `MultiModalBadmintonNet` (Joints + Pos + Linear-Interp Shuttle) | 82.83% | 81.57% | 82.47% | 0.4670 | 938,532 | 3.66 MB | 13.28 ms |
| **E4** | **`MultiModalBadmintonNet` (Stage A Pose-Guided Recovered Shuttle)** | **84.03%** | **83.09%** | **83.77%** | **0.4585** | 938,532 | 3.66 MB (+2.30 MB Stage A) | **19.44 ms** (End-to-End) |
| **E6** | **`DebiasedMultiModalNet` (Bio + Physics + CamElevAug + Val-Debias)** | 82.32% | 81.22% | 82.22% | 0.5123 | 815,048 | 3.19 MB | 14.81 ms |

> **WP2 Trade-Off Note (`E4` vs. `E6`):** `E4` achieves peak in-domain broadcast accuracy (**84.03% Acc / 83.09% Macro-F1**), while `E6` eliminates `Net Kill` over-prediction bias (`Recall - Precision`: `+19.3% → +1.6%`, `Mean |R - P|`: `7.35% → 6.90%`) and dramatically improves zero-shot generalization to chest-height amateur gym video (`real_match.mp4`, expanding predictions from 2 biased classes to 8 realistic stroke classes).

**Major Per-Class F1 Breakthroughs (E0 Baseline → E4 Proposed):**
- **Net Kill:** `64.65%` → **`81.08%`** (`+16.43%`)
- **Cross-Court Net:** `54.64%` → **`69.04%`** (`+14.40%`)
- **Push:** `54.74%` → **`68.73%`** (`+13.99%`; `Push → Lob/Lift` confusion dropped from `42.1%` to `32.9%`)
- **Drive:** `54.76%` → **`66.67%`** (`+11.91%`)
- **Lob / Lift:** `73.80%` → **`81.93%`** (`+8.13%`)
- **Clear:** `88.52%` → **`93.92%`** (`+5.40%`)
- **Smash:** `83.04%` → **`87.47%`** (`+4.43%`; `Smash → Drop` errors cut nearly in half from `9.7%` to `5.5%`)

### 2.3 E5 End-to-End Robustness Under Simulated Bad Lighting & Slow FPS (`n = 3,337`)

When shuttle detections fail severely, naive multi-modal models (**E2 Raw**, **E3 Linear**) collapse *below* the skeleton-only baseline (`77.70%`), whereas our **Stage A Recovery + Stage B Gated Fusion (E4)** remains resilient above **81.8%**:

| Harsh Video Scenario | E2 Raw Shuttle | E3 Linear Interp | **E4 Proposed (Stage A + B)** | Gain vs. Linear |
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
├── src/
│   ├── data_pipeline.py          # Leak-free 3-modality loader, match-disjoint asserts, mask-aware resampling
│   ├── baseline_model.py         # Exact coursework Badminton1DCNN baseline (374,156 params)
│   ├── shuttle_inpainter.py      # Stage A PoseGuidedShuttleInpainter + degradation simulator + classical baselines
│   └── multimodal_model.py       # Stage B MultiModalBadmintonNet + SkeletonUpgradedNet + MirrorAug + FocalLoss
├── checkpoints/                  # Saved PyTorch checkpoints & train-only norm_stats.npz (all < 4 MB)
│   ├── baseline_1dcnn.pt
│   ├── shuttle_inpainter_only.pt
│   ├── shuttle_inpainter.pt
│   ├── best_E1_skeleton.pt
│   ├── best_E2_raw_shuttle.pt
│   ├── best_E3_linear_shuttle.pt
│   ├── best_multimodal.pt
│   └── norm_stats.npz
├── sample_inputs/                # 10 curated unseen test clips (.npz + manifest.json) for instant CPU demos
├── results/
│   ├── dataset_audit.json        # Full 32,203-clip 3-modality audit
│   ├── experiment_log.csv        # Systematic validation experiment log (E0–E4)
│   ├── experiment_log.json
│   ├── stage_a_trajectory_metrics.json
│   ├── final_holdout_metrics.json
│   └── figures/                  # 7 publication-grade diagnostic & comparison plots
├── train_baseline.py             # Reproduces E0 baseline
├── train_inpainter.py            # Trains Stage A & runs 4-regime stress benchmark
├── train_classifier.py           # Runs Stage B ablations (E1–E4)
├── evaluate_final.py             # Locked 5-match holdout evaluation, E5 stress test & figures
├── infer.py                      # Zero-retraining CPU inference CLI
├── demo_app.py                   # Interactive Hawk-Eye CPU Live Demo GUI (Tkinter + Matplotlib)
├── requirements.txt
└── README.md
```

---

## 4. Environment Setup

Tested on **Python 3.13.9** with **PyTorch 2.15.0+cpu** on an 8-logical-core AMD CPU (no GPU required):

```bash
pip install -r requirements.txt
```

---

## 5. Quickstart: Zero-Retraining CPU Inference & Live Demo

No dataset download or retraining is required — all trained checkpoints (`checkpoints/`) and 10 curated unseen holdout clips (`sample_inputs/`) are included in this repository.

### Option A — One-Command CPU Inference CLI (`infer.py`)
```bash
# Default Push clip under simulated 12-frame blackout + 15 FPS:
python infer.py

# Harsh bad-lighting + slow 10-FPS test (only 6/30 shuttle frames remaining):
python infer.py --sample sample_inputs/01_push_baseline_fail_ours_pass.npz --blackout-frames 12 --slow-fps 10

# Cross-Court Net breakthrough under 14-frame blackout:
python infer.py --sample sample_inputs/02_crosscourt_baseline_fail_ours_pass.npz --blackout-frames 14 --slow-fps 15
```

### Option B — Interactive Hawk-Eye CPU Demo GUI (`demo_app.py`)
```bash
python demo_app.py
```
- Pick any unseen test clip from `sample_inputs/`.
- Drag the **Bad-Light Blackout**, **Capture FPS (30/15/10)**, and **Detector Noise** sliders live on CPU.
- Watch the 2D court skeletons + broken shuttle dots vs. glowing Pose-Guided Recovered trajectory arc, side-by-side **E0 Baseline vs. E4 Proposed** probability bars, temporal attention curve, modality gates, and live CPU latency.
- Click **Export GIF** to save a backup presentation animation to `results/`.

---

## 6. Full Training & Evaluation Reproduction (From Scratch)

### Dataset Acquisition & Licensing
To respect dataset licensing and GitHub file limits, the raw `dataset_npy/` folder (96,609 `.npy` files) is excluded via `.gitignore`. To reproduce training from scratch:

1. Download **`ShuttleSet_data_merged (25 classes)` → `(seq_len=30) dataset_npy`** from the official [BST-Badminton-Stroke-type-Transformer](https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer) release (derived from [ShuttleSet, KDD '23](https://github.com/wywyWang/CoachAI-Projects) by Wang et al., 2023).
2. Extract `dataset_npy/` into the repository root so `dataset_npy/{train,val,test}/` exists.
3. Run the complete pipeline sequentially:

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
```

---

## 7. Anti-Leakage & Reproducibility Checklist
- **Match-Disjoint Splits:** Programmatic `assert` checks verify `0` shared match IDs across `train` (30 matches), `val` (5 matches), and `test` (5 matches).
- **Zero Label-Side Peeking:** Both players' skeletons and positions are always retained; `Top_`/`Bottom_` folder prefixes are stripped at load time and never passed to any model.
- **Mask-Aware Resampling:** Observed non-zero shuttle and player position frames are resampled strictly across valid observations so `(0, 0)` dropouts never contaminate neighboring timestamps.
- **Train-Only Scaling & Augmentation:** Z-score statistics (`checkpoints/norm_stats.npz`) and class weights are fitted strictly on `train`; court-mirror flips operate in raw coordinate space on training mini-batches only.
- **Strict Holdout Isolation:** Every checkpoint is selected strictly on `val`; `evaluate_final.py` runs once on the locked 5-match holdout.
