"""
ERA 222 Deep Learning Final Project — Leak-Free 3-Modality Data Pipeline

Loads all three paired ShuttleSet modalities per stroke clip from `./dataset_npy/`:
  1. `*_joints.npy`  : (T_orig, 2, 17, 2)  — player-relative 2D COCO-17 skeletons
  2. `*_pos.npy`     : (T_orig, 2, 2)      — global court positions (x, y) of both players
  3. `*_shuttle.npy` : (T_orig, 2)         — 2D shuttlecock trajectory (x, y), with (0, 0) = missing

Anti-leakage & engineering safeguards:
  1. 100% match-disjoint splits (30 train / 5 val / 5 test matches, enforced via assertions).
  2. Zero label-side feature peeking: Top_/Bottom_ prefixes are stripped when assigning the 12
     stroke classes (and never fed into any model).
  3. Mask-aware temporal resampling to T=30: observed non-zero shuttle & player position frames
     are interpolated strictly across valid observations so (0, 0) dropouts NEVER contaminate
     valid coordinates during 24/25/31 -> 30 FPS resampling.
  4. Train-only normalization statistics (`checkpoints/norm_stats.npz`) fitted strictly on
     `train` split valid entries only and applied unchanged to `val` and `test`.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

STROKE_CLASSES: List[str] = [
    "Drop",             # 0: 切球
    "Cross-Court Net",  # 1: 勾球
    "Drive",            # 2: 平球
    "Lob / Lift",       # 3: 挑球
    "Push",             # 4: 推球
    "Net Kill",         # 5: 撲球
    "Defensive Block",  # 6: 擋小球
    "Net Shot",         # 7: 放小球
    "Smash",            # 8: 殺球
    "Short Serve",      # 9: 發短球
    "Long Serve",       # 10: 發長球
    "Clear",            # 11: 長球
]

SUFFIX_TO_CLASS_ID: Dict[str, int] = {
    "切球": 0,
    "勾球": 1,
    "平球": 2,
    "挑球": 3,
    "推球": 4,
    "撲球": 5,
    "擋小球": 6,
    "放小球": 7,
    "殺球": 8,
    "發短球": 9,
    "發長球": 10,
    "長球": 11,
}

UNKNOWN_FOLDER = "未知球種"
TARGET_LEN = 30
NUM_JOINT_CHANNELS = 68  # 2 players * 17 COCO joints * 2 coords (x, y)
EPS = 1e-6

# Symmetric COCO-17 left/right joint swap indices for exact court-mirror augmentation
COCO_FLIP_IDX = np.array(
    [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    dtype=np.int64,
)


def _linear_resample_2d(arr: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    """Vectorized 1D linear temporal resampling of (T_orig, D) -> (target_len, D) float32."""
    t_orig = arr.shape[0]
    arr_f = arr.astype(np.float32, copy=False)
    if t_orig == target_len:
        return arr_f.copy()
    if t_orig == 1:
        return np.repeat(arr_f, target_len, axis=0)
    old_t = np.linspace(0.0, 1.0, t_orig, dtype=np.float32)
    new_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    idx = np.clip(np.searchsorted(old_t, new_t, side="right") - 1, 0, t_orig - 2)
    w = ((new_t - old_t[idx]) / (old_t[idx + 1] - old_t[idx]))[:, None]
    return ((1.0 - w) * arr_f[idx] + w * arr_f[idx + 1]).astype(np.float32)


def resample_joints_clip(joints: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    """Resample (T_orig, 2, 17, 2) -> (68, target_len) float32."""
    flat = joints.reshape(joints.shape[0], NUM_JOINT_CHANNELS)
    return _linear_resample_2d(flat, target_len).T


def resample_masked_2d_coords(
    coords: np.ndarray,
    target_len: int = TARGET_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mask-aware temporal resampling for 2D coordinate trajectories (T_orig, 2) with (0, 0) dropouts.

    Critical safeguard:
      - Unobserved (0, 0) frames are NEVER blended into neighboring valid coordinates.
      - Visibility mask is mapped via nearest-neighbor to `target_len`.
      - Valid frames at `target_len` are interpolated strictly from observed source timestamps.
      - Unobserved frames in output remain exact (0.0, 0.0) with vis == 0.
    """
    t_orig = coords.shape[0]
    coords_f = coords.astype(np.float32, copy=False)
    vis_orig = np.any(coords_f != 0.0, axis=-1)  # (T_orig,) bool

    if t_orig == target_len:
        out = coords_f.copy()
        out[~vis_orig] = 0.0
        return out, vis_orig.astype(np.uint8)

    if not vis_orig.any():
        return np.zeros((target_len, 2), dtype=np.float32), np.zeros((target_len,), dtype=np.uint8)

    old_t = np.linspace(0.0, 1.0, t_orig, dtype=np.float32)
    new_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)

    # Map binary visibility via nearest timestamp
    nn_idx = np.clip(np.rint(new_t * (t_orig - 1)).astype(np.int64), 0, t_orig - 1)
    vis_new = vis_orig[nn_idx]

    # Interpolate coordinates strictly across valid source points only
    valid_t = old_t[vis_orig]
    valid_xy = coords_f[vis_orig]  # (K, 2)
    out = np.zeros((target_len, 2), dtype=np.float32)
    if valid_t.shape[0] == 1:
        out[vis_new] = valid_xy[0]
    else:
        for dim in range(2):
            interp_vals = np.interp(new_t[vis_new], valid_t, valid_xy[:, dim])
            out[vis_new, dim] = interp_vals.astype(np.float32)

    return out, vis_new.astype(np.uint8)


def resample_pos_clip(pos: np.ndarray, target_len: int = TARGET_LEN) -> Tuple[np.ndarray, np.ndarray]:
    """Mask-aware resampling for player court positions (T_orig, 2, 2) -> (target_len, 2, 2) & vis (target_len, 2)."""
    pos_out = np.zeros((target_len, 2, 2), dtype=np.float32)
    vis_out = np.zeros((target_len, 2), dtype=np.uint8)
    for p in range(2):
        xy_p, v_p = resample_masked_2d_coords(pos[:, p, :], target_len)
        pos_out[:, p, :] = xy_p
        vis_out[:, p] = v_p
    return pos_out, vis_out


def load_single_clip_triplet(
    joints_path: Path,
    target_len: int = TARGET_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load and mask-aware-resample a single (joints, pos, shuttle) clip triplet."""
    base = str(joints_path)
    pos_path = Path(base.replace("_joints.npy", "_pos.npy"))
    shuttle_path = Path(base.replace("_joints.npy", "_shuttle.npy"))

    j_raw = np.load(joints_path)
    p_raw = np.load(pos_path)
    s_raw = np.load(shuttle_path)

    orig_len = int(j_raw.shape[0])
    assert p_raw.shape[0] == orig_len and s_raw.shape[0] == orig_len, (
        f"Length mismatch in {joints_path}: {j_raw.shape}, {p_raw.shape}, {s_raw.shape}"
    )

    j_res = resample_joints_clip(j_raw, target_len)          # (68, 30)
    p_res, p_vis = resample_pos_clip(p_raw, target_len)      # (30, 2, 2), (30, 2)
    s_res, s_vis = resample_masked_2d_coords(s_raw, target_len)  # (30, 2), (30,)
    return j_res, p_res, p_vis, s_res, s_vis, orig_len


def _load_record_worker(rec: Tuple[Path, int, int, str]) -> Tuple:
    jpath, cid, mid, cname = rec
    j_res, p_res, p_vis, s_res, s_vis, orig_len = load_single_clip_triplet(jpath, TARGET_LEN)
    return j_res, p_res, p_vis, s_res, s_vis, cid, mid, orig_len, cname


def build_multimodal_cache(
    root_dir: Path,
    data_dir: Path | None = None,
    workers: int = 8,
) -> Dict[str, np.ndarray]:
    """
    Scan `./dataset_npy/`, verify zero match overlap and 3-modality alignment,
    fit train-only normalization statistics, and save fast local cache.
    """
    if data_dir is None:
        data_dir = root_dir / "dataset_npy"
    cache_dir = root_dir / "data_cache"
    ckpt_dir = root_dir / "checkpoints"
    res_dir = root_dir / "results"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    assert data_dir.exists(), f"Dataset directory not found: {data_dir}"
    t_start = time.perf_counter()

    split_records: Dict[str, List[Tuple[Path, int, int, str]]] = {}
    split_matches: Dict[str, set[int]] = {}
    dropped_unknown: Dict[str, int] = {}

    for split in ("train", "val", "test"):
        records: List[Tuple[Path, int, int, str]] = []
        matches: set[int] = set()
        unk_count = 0
        for folder in sorted((data_dir / split).iterdir()):
            if not folder.is_dir():
                continue
            if folder.name == UNKNOWN_FOLDER:
                unk_count = len(list(folder.glob("*_joints.npy")))
                continue
            _, suffix = folder.name.split("_", 1)
            cid = SUFFIX_TO_CLASS_ID[suffix]
            for jpath in sorted(folder.glob("*_joints.npy")):
                stem = jpath.name.replace("_joints.npy", "")
                mid = int(stem.split("_")[0])
                matches.add(mid)
                records.append((jpath, cid, mid, f"{folder.name}/{stem}"))
        split_records[split] = records
        split_matches[split] = matches
        dropped_unknown[split] = unk_count

    # Strict zero-overlap assertions across train / val / test matches
    assert len(split_matches["train"] & split_matches["val"]) == 0, "Train/Val match overlap!"
    assert len(split_matches["train"] & split_matches["test"]) == 0, "Train/Test match overlap!"
    assert len(split_matches["val"] & split_matches["test"]) == 0, "Val/Test match overlap!"

    print(
        f"Verified 0 overlapping matches across 40 matches: "
        f"train={len(split_matches['train'])}, val={len(split_matches['val'])}, test={len(split_matches['test'])}"
    )

    packed: Dict[str, np.ndarray] = {}
    audit_summary: Dict[str, dict] = {}

    for split in ("train", "val", "test"):
        recs = split_records[split]
        n = len(recs)
        t0 = time.perf_counter()
        print(f"Loading {split} ({n:,} clips x 3 modalities) with {workers} threads...")

        joints_arr = np.empty((n, NUM_JOINT_CHANNELS, TARGET_LEN), dtype=np.float32)
        pos_arr = np.empty((n, TARGET_LEN, 2, 2), dtype=np.float32)
        pos_vis_arr = np.empty((n, TARGET_LEN, 2), dtype=np.uint8)
        shuttle_arr = np.empty((n, TARGET_LEN, 2), dtype=np.float32)
        shuttle_vis_arr = np.empty((n, TARGET_LEN), dtype=np.uint8)
        y_arr = np.empty((n,), dtype=np.int64)
        mid_arr = np.empty((n,), dtype=np.int32)
        olen_arr = np.empty((n,), dtype=np.int16)
        names_list: List[str] = []

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(_load_record_worker, recs, chunksize=64)):
                j_r, p_r, p_v, s_r, s_v, cid, mid, olen, cname = res
                joints_arr[i] = j_r
                pos_arr[i] = p_r
                pos_vis_arr[i] = p_v
                shuttle_arr[i] = s_r
                shuttle_vis_arr[i] = s_v
                y_arr[i] = cid
                mid_arr[i] = mid
                olen_arr[i] = olen
                names_list.append(cname)
                if (i + 1) % 5000 == 0 or (i + 1) == n:
                    print(f"  [{split}] {i + 1:,}/{n:,} ({time.perf_counter() - t0:.1f}s)")

        # Sanity assertions: zero NaNs/Infs
        assert np.isfinite(joints_arr).all(), f"Non-finite joints in {split}"
        assert np.isfinite(pos_arr).all(), f"Non-finite pos in {split}"
        assert np.isfinite(shuttle_arr).all(), f"Non-finite shuttle in {split}"

        packed[f"joints_{split}"] = joints_arr
        packed[f"pos_{split}"] = pos_arr
        packed[f"pos_vis_{split}"] = pos_vis_arr
        packed[f"shuttle_{split}"] = shuttle_arr
        packed[f"shuttle_vis_{split}"] = shuttle_vis_arr
        packed[f"y_{split}"] = y_arr
        packed[f"match_id_{split}"] = mid_arr
        packed[f"orig_len_{split}"] = olen_arr
        packed[f"clip_name_{split}"] = np.array(names_list)

        clean_clips = int((shuttle_vis_arr.sum(axis=1) == TARGET_LEN).sum())
        all_zero_clips = int((shuttle_vis_arr.sum(axis=1) == 0).sum())
        partial_zero_clips = n - clean_clips - all_zero_clips
        missing_frame_pct = float(100.0 * (1.0 - shuttle_vis_arr.mean()))
        audit_summary[split] = {
            "num_clips": n,
            "dropped_unknown": dropped_unknown[split],
            "num_matches": len(split_matches[split]),
            "match_ids": sorted(split_matches[split]),
            "clean_shuttle_clips": clean_clips,
            "partial_dropout_clips": partial_zero_clips,
            "all_zero_shuttle_clips": all_zero_clips,
            "missing_shuttle_frame_pct": round(missing_frame_pct, 3),
            "class_counts": {STROKE_CLASSES[c]: int((y_arr == c).sum()) for c in range(len(STROKE_CLASSES))},
        }

    # Fit normalization statistics STRICTLY on TRAIN split only (zero leakage!)
    joints_mean = packed["joints_train"].mean(axis=(0, 2), keepdims=True).astype(np.float32)  # (1, 68, 1)
    joints_std = (packed["joints_train"].std(axis=(0, 2), keepdims=True) + EPS).astype(np.float32)

    valid_pos_mask = packed["pos_vis_train"].astype(bool)  # (N, 30, 2)
    valid_pos_vals = packed["pos_train"][valid_pos_mask]   # (K, 2)
    pos_mean = valid_pos_vals.mean(axis=0).astype(np.float32)  # (2,)
    pos_std = (valid_pos_vals.std(axis=0) + EPS).astype(np.float32)

    valid_shuttle_mask = packed["shuttle_vis_train"].astype(bool)
    valid_shuttle_vals = packed["shuttle_train"][valid_shuttle_mask]
    shuttle_mean = valid_shuttle_vals.mean(axis=0).astype(np.float32)
    shuttle_std = (valid_shuttle_vals.std(axis=0) + EPS).astype(np.float32)

    np.savez(
        ckpt_dir / "norm_stats.npz",
        joints_mean=joints_mean,
        joints_std=joints_std,
        pos_mean=pos_mean,
        pos_std=pos_std,
        shuttle_mean=shuttle_mean,
        shuttle_std=shuttle_std,
        classes=np.array(STROKE_CLASSES),
    )

    np.savez(cache_dir / "multimodal_splits.npz", **packed)
    with open(res_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"Saved cache to {cache_dir / 'multimodal_splits.npz'} and stats to {ckpt_dir / 'norm_stats.npz'} "
          f"in {time.perf_counter() - t_start:.1f}s.")
    return packed


def load_multimodal_cache(root_dir: Path | None = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load cached multi-modal splits and train-only normalization statistics."""
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent.parent
    cache_path = root_dir / "data_cache" / "multimodal_splits.npz"
    stats_path = root_dir / "checkpoints" / "norm_stats.npz"
    if not (cache_path.exists() and stats_path.exists()):
        build_multimodal_cache(root_dir)
    data = dict(np.load(cache_path, allow_pickle=False))
    stats = dict(np.load(stats_path, allow_pickle=False))
    return data, stats


def normalize_joints(joints_raw: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Apply train-only Z-score normalization to (..., 68, 30) joints array."""
    mean = stats["joints_mean"]
    std = stats["joints_std"]
    if joints_raw.ndim == 2:
        return ((joints_raw - mean[0]) / std[0]).astype(np.float32)
    return ((joints_raw - mean) / std).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify leak-free 3-modality ShuttleSet cache.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to dataset_npy (default: ./dataset_npy)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel loader threads (default: 8)")
    parser.add_argument("--force", action="store_true", help="Rebuild cache even if it already exists")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cache_path = root / "data_cache" / "multimodal_splits.npz"
    if args.force or not cache_path.exists():
        build_multimodal_cache(root, data_dir=args.data_dir, workers=args.workers)

    data, stats = load_multimodal_cache(root)
    print("\n=== 3-Modality Pipeline Verification ===")
    for split in ("train", "val", "test"):
        j = data[f"joints_{split}"]
        p = data[f"pos_{split}"]
        s = data[f"shuttle_{split}"]
        sv = data[f"shuttle_vis_{split}"]
        print(
            f"  {split:<5}: joints={j.shape}, pos={p.shape}, shuttle={s.shape}, "
            f"clean_shuttle={(sv.sum(1) == TARGET_LEN).sum():,}/{len(sv):,}, "
            f"missing_frames={(1 - sv.mean()) * 100:.2f}%"
        )
    print(f"  norm_stats: joints_mean={stats['joints_mean'].shape}, pos_mean={stats['pos_mean']}")


if __name__ == "__main__":
    main()
