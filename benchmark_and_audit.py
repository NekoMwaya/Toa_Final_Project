"""
ERA 222 Deep Learning Final Project — Unified CPU Efficiency Benchmark, Learning Curves & Audit

Produces all reproducibility and evaluation artifacts required for Tasks 2.iv, 3.iv, and 3.v
under ONE strictly controlled single-session CPU measurement protocol (no retraining):
  1. `results/environment_info.json`            — Exact OS, CPU model, cores, RAM, Python & library versions.
  2. `results/unified_efficiency_benchmark.json`— Controlled CPU latency (mean/median/p95 ms, batch=1),
                                                  parameter count, checkpoint size (MB), and peak
                                                  Python/tracemalloc inference memory across ALL models
                                                  (E0, E1, E2, E3, E4, E6, E7, E8, Stage A, End-to-End).
  3. `results/figures/loss_and_f1_curves.png`   — Updated E0 vs E4 Training & Validation loss + Macro-F1 curves.
  4. `results/figures/all_models_learning_curves.png` — Complete Train vs Val loss & Val Macro-F1 across
                                                  E0, E4, E6, E7, and E8 with best-val epoch markers.
  5. `results/error_analysis_summary.json`      — Structured E0 -> E4 per-class F1 deltas, top remaining
                                                  confusion pairs, real-match zero-shot domain shift, and
                                                  sample_inputs error/breakthrough catalog.

Usage:
    py benchmark_and_audit.py
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baseline_model import Badminton1DCNN, count_parameters as count_params_base
from src.data_pipeline import STROKE_CLASSES, TARGET_LEN
from src.multimodal_model import (
    DebiasedMultiModalNet,
    MultiModalBadmintonNet,
    SkeletonUpgradedNet,
    count_parameters,
)
from src.sequence_models import CrossModalBiLSTMTransformer, MultiModalBiLSTM
from src.shuttle_inpainter import PoseGuidedShuttleInpainter, ShuttleOnlyInpainter


ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
SAMPLE_DIR = ROOT / "sample_inputs"


def _get_windows_ram_gb() -> float | None:
    if platform.system() != "Windows":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        return None
    return None


def _get_cpu_brand() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def collect_environment_info() -> Dict[str, Any]:
    pkgs = [
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "opencv-python",
        "pillow",
        "onnxruntime",
        "streamlit",
        "pandas",
    ]
    versions: Dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"

    info = {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _get_cpu_brand(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _get_windows_ram_gb(),
        "gpu_cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU-only)",
        "torch_num_threads": int(torch.get_num_threads()),
        "python_version": platform.python_version(),
        "packages": versions,
    }
    out_path = RES_DIR / "environment_info.json"
    out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _bench_callable(fn: Callable[[], Any], n_warmup: int = 20, n_runs: int = 100) -> Dict[str, float]:
    times_ms: List[float] = []
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        tracemalloc.start()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(float(arr.std()), 3),
        "peak_py_mem_kb": round(float(peak_bytes) / 1024.0, 2),
    }


def _file_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 3) if path.exists() else 0.0


def run_unified_cpu_benchmark() -> Dict[str, Any]:
    torch.manual_seed(42)
    n_cls = len(STROKE_CLASSES)

    # Fixed batch=1 synthetic inputs on CPU for strictly comparable latency & memory
    x_j68 = torch.randn(1, 68, TARGET_LEN)
    x_p136 = torch.randn(1, 136, TARGET_LEN)
    x_p148 = torch.randn(1, 148, TARGET_LEN)
    x_c12 = torch.randn(1, 12, TARGET_LEN)
    x_s16 = torch.randn(1, 16, TARGET_LEN)
    x_s22 = torch.randn(1, 22, TARGET_LEN)
    x_sf = torch.randn(1, 8, TARGET_LEN)
    x_pf = torch.randn(1, TARGET_LEN, 2)
    x_pctx = torch.randn(1, 142, TARGET_LEN)

    models_spec = []

    m_e0 = Badminton1DCNN(in_channels=68, num_classes=n_cls, dropout=0.3)
    m_e0.load_state_dict(torch.load(CKPT_DIR / "baseline_1dcnn.pt", map_location="cpu", weights_only=True))
    m_e0.eval()
    models_spec.append(("E0_Baseline_1DCNN", "E0", m_e0, CKPT_DIR / "baseline_1dcnn.pt", lambda: m_e0(x_j68)))

    m_sa_only = ShuttleOnlyInpainter()
    if (CKPT_DIR / "shuttle_inpainter_only.pt").exists():
        m_sa_only.load_state_dict(torch.load(CKPT_DIR / "shuttle_inpainter_only.pt", map_location="cpu", weights_only=True))
        m_sa_only.eval()
        models_spec.append((
            "StageA_ShuttleOnly_TCN",
            "StageA-Ablation",
            m_sa_only,
            CKPT_DIR / "shuttle_inpainter_only.pt",
            lambda: m_sa_only(x_sf, x_pf),
        ))

    m_sa = PoseGuidedShuttleInpainter()
    m_sa.load_state_dict(torch.load(CKPT_DIR / "shuttle_inpainter.pt", map_location="cpu", weights_only=True))
    m_sa.eval()
    models_spec.append((
        "StageA_PoseGuided_TCN",
        "StageA",
        m_sa,
        CKPT_DIR / "shuttle_inpainter.pt",
        lambda: m_sa(x_sf, x_pf, x_pctx),
    ))

    m_e1 = SkeletonUpgradedNet(num_classes=n_cls)
    m_e1.load_state_dict(torch.load(CKPT_DIR / "best_E1_skeleton.pt", map_location="cpu", weights_only=True))
    m_e1.eval()
    models_spec.append(("E1_SkeletonUpgradedNet", "E1", m_e1, CKPT_DIR / "best_E1_skeleton.pt", lambda: m_e1(x_p136)))

    for exp_id, ckpt_name, label in [
        ("E2", "best_E2_raw_shuttle.pt", "E2_MultiModal_Raw"),
        ("E3", "best_E3_linear_shuttle.pt", "E3_MultiModal_Linear"),
        ("E4", "best_multimodal.pt", "E4_MultiModal_SE_ResTCN"),
    ]:
        m_mm = MultiModalBadmintonNet(num_classes=n_cls)
        m_mm.load_state_dict(torch.load(CKPT_DIR / ckpt_name, map_location="cpu", weights_only=True))
        m_mm.eval()
        models_spec.append((label, exp_id, m_mm, CKPT_DIR / ckpt_name, (lambda mm=m_mm: mm(x_p136, x_c12, x_s16))))

    m_e6 = DebiasedMultiModalNet(num_classes=n_cls)
    m_e6.load_state_dict(torch.load(CKPT_DIR / "best_E6_debiased.pt", map_location="cpu", weights_only=True))
    m_e6.eval()
    models_spec.append(("E6_DebiasedMultiModalNet", "E6", m_e6, CKPT_DIR / "best_E6_debiased.pt", lambda: m_e6(x_p148, x_c12, x_s22)))

    m_e7 = MultiModalBiLSTM(num_classes=n_cls)
    m_e7.load_state_dict(torch.load(CKPT_DIR / "best_E7_bilstm.pt", map_location="cpu", weights_only=True))
    m_e7.eval()
    models_spec.append(("E7_MultiModalBiLSTM", "E7", m_e7, CKPT_DIR / "best_E7_bilstm.pt", lambda: m_e7(x_p148, x_c12, x_s22)))

    m_e8 = CrossModalBiLSTMTransformer(num_classes=n_cls)
    m_e8.load_state_dict(torch.load(CKPT_DIR / "best_E8_transformer.pt", map_location="cpu", weights_only=True))
    m_e8.eval()
    models_spec.append(("E8_CrossModalBiLSTMTransformer", "E8", m_e8, CKPT_DIR / "best_E8_transformer.pt", lambda: m_e8(x_p148, x_c12, x_s22)))

    results: Dict[str, Any] = {
        "protocol": {
            "device": "CPU",
            "batch_size": 1,
            "seq_len": TARGET_LEN,
            "warmup_runs": 20,
            "timed_runs": 100,
            "torch_num_threads": int(torch.get_num_threads()),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
        "end_to_end_pipelines": {},
    }

    sa_stats = None
    sa_params = count_parameters(m_sa)
    sa_mb = _file_mb(CKPT_DIR / "shuttle_inpainter.pt")

    for name, exp_id, model, ckpt_path, fn in models_spec:
        params = count_params_base(model) if exp_id == "E0" else count_parameters(model)
        bench = _bench_callable(fn, n_warmup=20, n_runs=100)
        entry = {
            "exp_id": exp_id,
            "params": int(params),
            "checkpoint_mb": _file_mb(ckpt_path),
            **bench,
        }
        results["models"][name] = entry
        if exp_id == "StageA":
            sa_stats = entry

    # End-to-end Stage A + Stage B combined totals
    e2e_pairs = [
        ("EndToEnd_StageA_plus_E4", "E4_MultiModal_SE_ResTCN"),
        ("EndToEnd_StageA_plus_E6", "E6_DebiasedMultiModalNet"),
        ("EndToEnd_StageA_plus_E7", "E7_MultiModalBiLSTM"),
        ("EndToEnd_StageA_plus_E8", "E8_CrossModalBiLSTMTransformer"),
    ]
    assert sa_stats is not None
    for e2e_name, stage_b_name in e2e_pairs:
        sb = results["models"][stage_b_name]
        results["end_to_end_pipelines"][e2e_name] = {
            "total_params": int(sa_params + sb["params"]),
            "total_checkpoint_mb": round(sa_mb + sb["checkpoint_mb"], 3),
            "mean_ms": round(sa_stats["mean_ms"] + sb["mean_ms"], 3),
            "median_ms": round(sa_stats["median_ms"] + sb["median_ms"], 3),
            "p95_ms": round(sa_stats["p95_ms"] + sb["p95_ms"], 3),
            "throughput_clips_per_sec": round(1000.0 / max(sa_stats["mean_ms"] + sb["mean_ms"], 1e-6), 1),
        }

    out_path = RES_DIR / "unified_efficiency_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def regenerate_learning_curves() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    h0 = json.loads((RES_DIR / "history_E0_baseline.json").read_text(encoding="utf-8"))
    h4 = json.loads((RES_DIR / "history_E4.json").read_text(encoding="utf-8"))
    h6 = json.loads((RES_DIR / "history_E6.json").read_text(encoding="utf-8"))
    h7 = json.loads((RES_DIR / "history_E7.json").read_text(encoding="utf-8"))
    h8 = json.loads((RES_DIR / "history_E8.json").read_text(encoding="utf-8"))

    # --- Updated Figure: E0 vs E4 Training & Validation Loss + Macro-F1 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)

    ax1.plot(h0["epoch"], h0["train_loss"], "--", color="#64748b", lw=1.7, label="E0 Train CE")
    ax1.plot(h0["epoch"], h0["val_loss"], "-", color="#334155", lw=2.2, label="E0 Val CE (Best Ep 12)")
    ax1.plot(h4["epoch"], h4["train_loss"], "--", color="#38bdf8", lw=1.8, label="E4 Train Focal Loss")
    ax1.plot(h4["epoch"], h4["val_loss"], "-", color="#0284c7", lw=2.5, label="E4 Val CE (Best Ep 17)")
    e0_best = int(np.argmin(h0["val_loss"]))
    e4_best = int(np.argmax(h4["val_macro_f1"]))
    ax1.scatter([h0["epoch"][e0_best]], [h0["val_loss"][e0_best]], color="#334155", s=48, zorder=6)
    ax1.scatter([h4["epoch"][e4_best]], [h4["val_loss"][e4_best]], color="#0284c7", s=55, zorder=6)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (CE on Val; CE / Focal on Train)")
    ax1.set_title("Training & Validation Loss Curves (E0 Baseline vs. E4 Selected)")
    ax1.legend(fontsize=8.5, loc="upper right")

    ax2.plot(h0["epoch"], [v * 100 for v in h0["train_acc"]], ":", color="#94a3b8", lw=1.5, label="E0 Train Acc")
    ax2.plot(h0["epoch"], [v * 100 for v in h0["val_macro_f1"]], "--", color="#334155", lw=2.0, label="E0 Val Macro-F1")
    ax2.plot(h4["epoch"], [v * 100 for v in h4["train_acc"]], ":", color="#38bdf8", lw=1.6, label="E4 Train Acc")
    ax2.plot(h4["epoch"], [v * 100 for v in h4["val_macro_f1"]], "-", color="#0284c7", lw=2.5, label="E4 Val Macro-F1")
    ax2.plot(h4["epoch"], [v * 100 for v in h4["val_acc"]], "-", color="#16a34a", lw=2.0, label="E4 Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Learning Progression & Generalization Gap (E0 vs. E4)")
    ax2.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "loss_and_f1_curves.png")
    plt.close(fig)

    # --- New Comprehensive Figure: All 5 Paradigms Train vs Val Loss & Macro-F1 ---
    models = [
        ("E0 1D-CNN (Baseline)", h0, "#475569"),
        ("E4 SE-ResTCN (Selected)", h4, "#0284c7"),
        ("E6 Debiased TCN", h6, "#d97706"),
        ("E7 BiLSTM", h7, "#16a34a"),
        ("E8 BiLSTM-Transformer", h8, "#7c3aed"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)
    for label, h, col in models:
        axes[0].plot(h["epoch"], h["train_loss"], "-", color=col, lw=1.9, label=label)
        axes[1].plot(h["epoch"], h["val_loss"], "-", color=col, lw=2.1, label=label)
        axes[2].plot(h["epoch"], [v * 100 for v in h["val_macro_f1"]], "-", color=col, lw=2.1, label=label)
        best_i = int(np.argmin(h["val_loss"])) if "E0" in label else int(np.argmax(h["val_macro_f1"]))
        axes[1].scatter([h["epoch"][best_i]], [h["val_loss"][best_i]], color=col, s=36, zorder=5)
        axes[2].scatter([h["epoch"][best_i]], [h["val_macro_f1"][best_i] * 100], color=col, s=36, zorder=5)

    axes[0].set_title("Training Loss (Objective Convergence)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss (CE for E0; Focal for E4–E8)")
    axes[1].set_title("Validation Cross-Entropy Loss (Overfitting Check)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation CE Loss")
    axes[2].set_title("Validation Macro-F1 (Model Selection Metric)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Validation Macro-F1 (%)")
    axes[2].legend(fontsize=8, loc="lower right")
    fig.suptitle("Training & Validation Learning Curves Across All 5 Architectural Paradigms (Dots = Selected Checkpoint)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "all_models_learning_curves.png")
    plt.close(fig)


def export_error_analysis_summary() -> Dict[str, Any]:
    holdout = json.loads((RES_DIR / "final_holdout_metrics.json").read_text(encoding="utf-8"))
    e6_json = json.loads((RES_DIR / "e6_holdout_comparison.json").read_text(encoding="utf-8"))
    seq_json = json.loads((RES_DIR / "sequence_models_holdout.json").read_text(encoding="utf-8"))
    real_v6 = json.loads((RES_DIR / "real_match_v6_all_paradigms_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((SAMPLE_DIR / "manifest.json").read_text(encoding="utf-8"))

    e0_pc = {r["class_name"]: r for r in holdout["experiments"]["E0"]["per_class"]}
    e4_pc = {r["class_name"]: r for r in holdout["experiments"]["E4"]["per_class"]}

    per_class_deltas = []
    for cname in STROKE_CLASSES:
        r0 = e0_pc[cname]
        r4 = e4_pc[cname]
        per_class_deltas.append({
            "class_name": cname,
            "support": r4["support"],
            "e0_f1": r0["f1"],
            "e4_f1": r4["f1"],
            "delta_f1_pct": round((r4["f1"] - r0["f1"]) * 100.0, 2),
            "e4_precision": r4["precision"],
            "e4_recall": r4["recall"],
            "e4_r_minus_p": round(r4["recall"] - r4["precision"], 4),
        })
    per_class_deltas_sorted = sorted(per_class_deltas, key=lambda d: d["delta_f1_pct"], reverse=True)

    summary = {
        "selected_final_model": "E4 (MultiModalBadmintonNet + Stage A PoseGuidedShuttleInpainter)",
        "selection_criterion": "Highest validation Macro-F1 (82.17%) and validation Accuracy (83.47%) on 5-match val split; zero test-set peeking.",
        "headline_holdout_comparison": {
            "E0_baseline": {
                "acc": holdout["experiments"]["E0"]["test_accuracy"],
                "macro_f1": holdout["experiments"]["E0"]["test_macro_f1"],
                "ce": holdout["experiments"]["E0"]["test_loss"],
            },
            "E4_selected": {
                "acc": holdout["experiments"]["E4"]["test_accuracy"],
                "macro_f1": holdout["experiments"]["E4"]["test_macro_f1"],
                "ce": holdout["experiments"]["E4"]["test_loss"],
            },
            "E6_debiased": {
                "acc": e6_json["E6_debiased"]["test_accuracy"],
                "macro_f1": e6_json["E6_debiased"]["test_macro_f1"],
                "ce": e6_json["E6_debiased"]["test_loss"],
            },
            "E7_bilstm": {
                "acc": seq_json["E7_BiLSTM"]["holdout"]["test_accuracy"],
                "macro_f1": seq_json["E7_BiLSTM"]["holdout"]["test_macro_f1"],
                "ce": seq_json["E7_BiLSTM"]["holdout"]["test_loss"],
            },
            "E8_transformer": {
                "acc": seq_json["E8_BiLSTM_Transformer"]["holdout"]["test_accuracy"],
                "macro_f1": seq_json["E8_BiLSTM_Transformer"]["holdout"]["test_macro_f1"],
                "ce": seq_json["E8_BiLSTM_Transformer"]["holdout"]["test_loss"],
            },
        },
        "per_class_f1_gains_sorted": per_class_deltas_sorted,
        "e0_top_confused_pairs": holdout["experiments"]["E0"]["top_confused_pairs"][:8],
        "e4_top_confused_pairs": holdout["experiments"]["E4"]["top_confused_pairs"][:8],
        "real_video_zero_shot_domain_shift": {
            "version": real_v6["version"],
            "video": real_v6["video"],
            "active_rally_events": real_v6["prediction_summary"]["active_rally_events"],
            "stage_a_direct_coverage_pct": real_v6["shuttle_3state_stats"]["direct_coverage_pct"],
            "stage_a_bridged_coverage_pct": real_v6["shuttle_3state_stats"]["continuous_stage_a_coverage_pct"],
            "net_kill_bias_by_model_pct": {
                k: v["net_kill_pct"] for k, v in real_v6["prediction_summary"]["per_model"].items()
            },
            "unique_classes_by_model": {
                k: v["unique_classes"] for k, v in real_v6["prediction_summary"]["per_model"].items()
            },
            "key_takeaway": (
                f"Under amateur chest-height camera angle shift (vs. broadcast overhead ShuttleSet) across "
                f"{real_v6['prediction_summary']['active_rally_events']} active rally events (v6 physics-guarded tracker), "
                f"E4 over-predicts Net Kill on {real_v6['prediction_summary']['per_model']['E4']['net_kill_pct']}% of strokes; "
                f"E6 (Camera-Elevation Augmentation + Validation Prior Debiasing) cuts Net Kill predictions to "
                f"{real_v6['prediction_summary']['per_model']['E6']['net_kill_pct']}% across "
                f"{real_v6['prediction_summary']['per_model']['E6']['unique_classes']} diverse stroke classes."
            ),
        },
        "curated_case_studies": manifest,
    }
    out_path = RES_DIR / "error_analysis_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    print("1/4 Collecting hardware & environment snapshot...")
    env = collect_environment_info()
    print(f"    CPU: {env['cpu_model']} ({env['logical_cores']} logical cores) | RAM: {env['ram_gb']} GB | PyTorch: {env['packages']['torch']}")

    print("2/4 Running unified single-session CPU latency & memory benchmark (batch=1, 100 runs)...")
    bench = run_unified_cpu_benchmark()
    print(f"\n{'Model':<32} | {'Params':>9} | {'Size(MB)':>8} | {'Mean(ms)':>8} | {'Med(ms)':>8} | {'P95(ms)':>8} | {'PeakMem(KB)':>11}")
    print("-" * 100)
    for name, m in bench["models"].items():
        print(f"{name:<32} | {m['params']:>9,} | {m['checkpoint_mb']:>8.3f} | {m['mean_ms']:>8.3f} | {m['median_ms']:>8.3f} | {m['p95_ms']:>8.3f} | {m['peak_py_mem_kb']:>11.2f}")
    print("\nEnd-to-End Pipelines (Stage A + Stage B):")
    for name, m in bench["end_to_end_pipelines"].items():
        print(f"  {name:<28} | {m['total_params']:>9,} params | {m['total_checkpoint_mb']:>6.3f} MB | {m['mean_ms']:>6.2f} ms ({m['throughput_clips_per_sec']} clips/s)")

    print("\n3/4 Regenerating complete Train vs. Validation learning curve figures...")
    regenerate_learning_curves()
    print("    Saved results/figures/loss_and_f1_curves.png & results/figures/all_models_learning_curves.png")

    print("4/4 Exporting structured error analysis summary...")
    export_error_analysis_summary()
    print("    Saved results/error_analysis_summary.json")
    print("\nAll audit & benchmark artifacts completed successfully.")


if __name__ == "__main__":
    main()
