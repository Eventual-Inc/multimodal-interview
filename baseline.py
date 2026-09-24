#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "h5py", "scikit-learn"]
# ///
"""Telemetry-only random-forest baseline for high-level action segmentation.

Trains a frame-level RandomForestClassifier on robot_state streams, decodes
contiguous labels into segments, and writes JSON that scoring.py can score.

Example:
  uv run baseline.py --data data --gt spans_data.json --out predictions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from scoring import load_gt, print_summary, score_all, verb_from_text

HERE = Path(__file__).resolve().parent

HZ = 10.0
DT = 1.0 / HZ
SMOOTH_WINDOW_S = 0.5
DELTA_LAGS_S = (0.5, 2.0)

# (robot_state key, expected last-dim width). Missing streams become zeros.
STREAMS: list[tuple[str, int]] = [
    ("pose", 7),
    ("velocity", 6),
    ("gripper_positions", 2),
    ("gripper_velocities", 2),
    ("joint_positions", 7),
    ("joint_velocities", 7),
    ("joint_efforts", 7),
    ("measured_force", 3),
    ("measured_torque", 3),
    ("compensated_base_force", 3),
    ("compensated_base_torque", 3),
]

# Prefer compensated_base_* ; fall back to misspelled keys in some files.
STREAM_ALIASES: dict[str, tuple[str, ...]] = {
    "compensated_base_force": ("compensated_base_force", "compenseted_base_force"),
    "compensated_base_torque": ("compensated_base_torque", "compenseted_base_torque"),
}


def find_h5(ep_dir: Path, stem: str) -> Path | None:
    for name in (f"{stem}.h5", f"{stem}_synced.h5"):
        p = ep_dir / name
        if p.is_file():
            return p
    h5s = sorted(ep_dir.glob("*.h5"))
    return h5s[0] if h5s else None


def resolve_episode_dir(data_dir: Path, split: str, eid: str) -> Path | None:
    candidates = [
        data_dir / split / eid,
        data_dir / eid,
    ]
    for d in candidates:
        if d.is_dir():
            return d
    return None


def load_stream(f: h5py.File, key: str, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (timestamps, values) with values shaped (N, width), or None if missing."""
    aliases = STREAM_ALIASES.get(key, (key,))
    rs = f["robot_state"] if "robot_state" in f else None
    ts = f["timestamps"] if "timestamps" in f else None
    if rs is None or ts is None:
        return None
    found = None
    for alias in aliases:
        if alias in rs and alias in ts:
            found = alias
            break
    if found is None:
        return None
    t = np.asarray(ts[found][:], dtype=float).ravel()
    y = np.asarray(rs[found][:], dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] != t.shape[0]:
        n = min(y.shape[0], t.shape[0])
        t, y = t[:n], y[:n]
    if y.shape[1] < width:
        pad = np.zeros((y.shape[0], width - y.shape[1]), dtype=float)
        y = np.concatenate([y, pad], axis=1)
    elif y.shape[1] > width:
        y = y[:, :width]
    order = np.argsort(t)
    return t[order], y[order]


def resample_stream(
    t: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate each channel onto grid; clamp outside [t0, t1]."""
    out = np.zeros((len(grid), y.shape[1]), dtype=float)
    if len(t) == 0:
        return out
    t0, t1 = float(t[0]), float(t[-1])
    for c in range(y.shape[1]):
        out[:, c] = np.interp(grid, t, y[:, c], left=y[0, c], right=y[-1, c])
    # Outside observed range leave as edge values (np.interp already does this).
    _ = (t0, t1)
    return out


def episode_duration(span: dict[str, Any], h5_path: Path | None) -> float:
    dur = float(span.get("duration") or span.get("end") or 0.0)
    if h5_path is None or not h5_path.is_file():
        return max(dur, DT)
    with h5py.File(h5_path, "r") as f:
        if "timestamps" not in f:
            return max(dur, DT)
        ts = f["timestamps"]
        for key in ("pose", "joint_positions", "measured_force", "gripper_positions"):
            if key in ts and len(ts[key]):
                return max(dur, float(np.asarray(ts[key][-1])))
    return max(dur, DT)


def build_features(h5_path: Path, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, feature_matrix) at HZ."""
    n = max(1, int(np.floor(duration * HZ)) + 1)
    grid = np.arange(n, dtype=float) * DT
    # Clip last sample to duration so we don't go past the clip end by much.
    if grid[-1] > duration:
        grid[-1] = duration

    blocks: list[np.ndarray] = []
    pose_xyz = None
    grip = None
    force = None

    with h5py.File(h5_path, "r") as f:
        for key, width in STREAMS:
            loaded = load_stream(f, key, width)
            if loaded is None:
                block = np.zeros((len(grid), width), dtype=float)
            else:
                t, y = loaded
                block = resample_stream(t, y, grid)
            blocks.append(block)
            if key == "pose":
                pose_xyz = block[:, :3]
            elif key == "gripper_positions":
                grip = block
            elif key == "measured_force":
                force = block

    base = np.concatenate(blocks, axis=1)

    if force is None:
        force = np.zeros((len(grid), 3), dtype=float)
    if grip is None:
        grip = np.zeros((len(grid), 2), dtype=float)
    if pose_xyz is None:
        pose_xyz = np.zeros((len(grid), 3), dtype=float)

    force_mag = np.linalg.norm(force, axis=1, keepdims=True)
    # measured_torque is 3-wide in STREAMS; magnitude from that block.
    torque_idx = None
    offset = 0
    for key, width in STREAMS:
        if key == "measured_torque":
            torque_idx = (offset, offset + width)
            break
        offset += width
    assert torque_idx is not None
    torque = base[:, torque_idx[0] : torque_idx[1]]
    torque_mag = np.linalg.norm(torque, axis=1, keepdims=True)
    aperture = (grip[:, 0:1] + grip[:, 1:2]) * 0.5

    extras = [force_mag, torque_mag, aperture]

    for lag_s in DELTA_LAGS_S:
        lag = max(1, int(round(lag_s * HZ)))
        for series in (pose_xyz, aperture, force_mag):
            delta = np.zeros_like(series)
            delta[lag:] = series[lag:] - series[:-lag]
            extras.append(delta)

    feats = np.concatenate([base] + extras, axis=1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return grid, feats


def frame_labels(span: dict[str, Any], times: np.ndarray) -> np.ndarray:
    """Assign each frame a '{verb}|{0|1}' label from high-level segments."""
    segments = list(span.get("segments") or [])
    labels = np.empty(len(times), dtype=object)
    labels[:] = ""
    prev_label = ""
    for i, t in enumerate(times):
        assigned = ""
        for seg in segments:
            if float(seg["start"]) <= t < float(seg["end"]) or (
                i == len(times) - 1 and abs(t - float(seg["end"])) < 1e-6
            ):
                verb = verb_from_text(str(seg.get("text", "")))
                success = bool(seg.get("success", True))
                assigned = f"{verb}|{int(success)}"
                break
        if not assigned:
            # Gaps (~17 ms): inherit previous segment label.
            assigned = prev_label
        if not assigned and segments:
            # Before first segment: use first.
            verb = verb_from_text(str(segments[0].get("text", "")))
            success = bool(segments[0].get("success", True))
            assigned = f"{verb}|{int(success)}"
        labels[i] = assigned
        if assigned:
            prev_label = assigned
    return labels


def majority_smooth(labels: np.ndarray, window_s: float = SMOOTH_WINDOW_S) -> np.ndarray:
    half = max(0, int(round(window_s * HZ / 2.0)))
    if half == 0 or len(labels) == 0:
        return labels.copy()
    out = labels.copy()
    for i in range(len(labels)):
        lo = max(0, i - half)
        hi = min(len(labels), i + half + 1)
        window = labels[lo:hi]
        # Mode; ties broken by first occurrence order of unique values.
        vals, counts = np.unique(window, return_counts=True)
        out[i] = vals[int(np.argmax(counts))]
    return out


def labels_to_segments(times: np.ndarray, labels: np.ndarray) -> list[dict[str, Any]]:
    """Collapse consecutive equal labels into abutting segments."""
    if len(times) == 0:
        return []

    def cut_before(i: int) -> float:
        if i <= 0:
            return float(times[0])
        if i >= len(times):
            return float(times[-1])
        return float(0.5 * (times[i - 1] + times[i]))

    segments: list[dict[str, Any]] = []
    start_i = 0
    for i in range(1, len(labels) + 1):
        if i < len(labels) and labels[i] == labels[start_i]:
            continue
        lab = str(labels[start_i])
        if "|" in lab:
            verb, succ_s = lab.split("|", 1)
            success = succ_s == "1"
        else:
            verb, success = lab, True
        segments.append(
            {
                "start": cut_before(start_i),
                "end": cut_before(i) if i < len(labels) else float(times[-1]),
                "label": verb,
                "success": success,
            }
        )
        start_i = i
    for a, b in zip(segments, segments[1:]):
        a["end"] = b["start"]
    return segments


def collect_local_clips(
    data_dir: Path,
    gt_by_id: dict[str, dict],
    split: str,
) -> list[tuple[str, Path, dict]]:
    """Return [(episode_id, h5_path, span), ...] for clips with local HDF5."""
    out: list[tuple[str, Path, dict]] = []
    if split == "test":
        test_dir = data_dir / split
        if not test_dir.is_dir():
            return out
        for ep_dir in test_dir.iterdir():
            if ep_dir.is_dir():
                h5 = find_h5(ep_dir, ep_dir.name)
                if h5 is not None:
                    out.append((ep_dir.name, h5, {}))
        return sorted(out, key=lambda x: x[0])

    for eid, span in gt_by_id.items():
        if span.get("split") != split:
            continue
        ep_dir = resolve_episode_dir(data_dir, split, eid)
        if ep_dir is None:
            continue
        h5 = find_h5(ep_dir, eid)
        if h5 is None:
            continue
        out.append((eid, h5, span))
    out.sort(key=lambda x: x[0])
    return out


def build_dataset(
    clips: list[tuple[str, Path, dict]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Stack frame features/labels; also return per-clip metadata for prediction."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for eid, h5_path, span in clips:
        duration = episode_duration(span, h5_path)
        times, feats = build_features(h5_path, duration)
        labs = frame_labels(span, times)
        # Drop empty labels if any remain.
        mask = np.array([bool(l) for l in labs], dtype=bool)
        if not mask.any():
            print(f"warning: no labels for {eid}, skipping", file=sys.stderr)
            continue
        xs.append(feats[mask])
        ys.append(labs[mask])
        meta.append(
            {
                "episode": eid,
                "h5": h5_path,
                "span": span,
                "times": times,
                "feats": feats,
            }
        )
    if not xs:
        return (
            np.zeros((0, 1), dtype=float),
            np.array([], dtype=object),
            meta,
        )
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), meta


def train_forest(X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=0,
    )
    clf.fit(X, y)
    return clf


def predict_clip(
    clf: RandomForestClassifier,
    times: np.ndarray,
    feats: np.ndarray,
) -> list[dict[str, Any]]:
    pred = clf.predict(feats)
    pred = majority_smooth(np.asarray(pred, dtype=object))
    return labels_to_segments(times, pred)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Telemetry-only random-forest baseline for action segmentation"
    )
    p.add_argument(
        "--data",
        type=Path,
        default=HERE / "data",
        help="Dataset root (default: ./data)",
    )
    p.add_argument(
        "--gt",
        type=Path,
        default=HERE / "spans_data.json",
        help="Ground-truth spans JSON",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=HERE / "predictions.json",
        help="Write predictions JSON here",
    )
    p.add_argument(
        "--eval-split",
        type=str,
        default="validation",
        choices=("train", "validation", "test"),
        help="Split to predict and score (default: validation)",
    )
    p.add_argument(
        "--train-split",
        type=str,
        default="train",
        choices=("train", "validation"),
        help="Split used for fitting (default: train)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gt_by_id = load_gt(args.gt)

    train_clips = collect_local_clips(args.data, gt_by_id, args.train_split)
    if not train_clips:
        print(
            f"No local HDF5 clips found for train split under {args.data}",
            file=sys.stderr,
        )
        return 1

    print(f"Building train features from {len(train_clips)} clips…")
    X, y, _train_meta = build_dataset(train_clips)
    print(f"Train frames: {X.shape[0]}  features: {X.shape[1]}  classes: {len(set(y))}")
    print("Fitting RandomForest…")
    clf = train_forest(X, y)

    eval_split = args.eval_split
    eval_clips = collect_local_clips(args.data, gt_by_id, eval_split)
    scored_as_train_fit = False
    if not eval_clips and eval_split != args.train_split:
        print(
            f"No local HDF5 clips for eval split '{eval_split}'. "
            f"Falling back to '{args.train_split}' for a train-set fit sanity check."
        )
        eval_split = args.train_split
        eval_clips = train_clips
        scored_as_train_fit = True
    elif not eval_clips:
        print(f"No local HDF5 clips for eval split '{eval_split}'.", file=sys.stderr)
        return 1

    print(f"Predicting {len(eval_clips)} clips on split '{eval_split}'…")
    predictions: list[dict[str, Any]] = []
    # Rebuild features for eval (reuse train_meta only if same clip list identity).
    for eid, h5_path, span in eval_clips:
        duration = episode_duration(span, h5_path)
        times, feats = build_features(h5_path, duration)
        segs = predict_clip(clf, times, feats)
        # Pad last end to clip duration for cleaner cuts.
        if segs:
            segs[-1]["end"] = max(float(segs[-1]["end"]), float(duration))
            segs[0]["start"] = 0.0
        predictions.append({"episode": eid, "segments": segs})

    args.out.write_text(json.dumps(predictions, indent=2) + "\n")
    print(f"wrote {args.out}")

    # Score only against gt episodes we predicted (and that have labels).
    # For test, gt has no labels — scoring will report missing_gt.
    gt_eval = {
        eid: gt_by_id[eid]
        for eid, _, _ in eval_clips
        if eid in gt_by_id and gt_by_id[eid].get("segments")
    }
    if not gt_eval:
        print("No ground-truth segments available for eval clips; skipped scoring.")
        return 0

    report = score_all(predictions, gt_eval, tol=1.0)
    if scored_as_train_fit:
        print("(train-set fit — optimistic; download validation for held-out score)")
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
