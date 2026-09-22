"""Cache per-clip features on a 2 Hz grid: DINOv2 CLS (4 cams) + telemetry bin stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

CAMS = ["hand", "hama1", "hama2", "capture_node-camera-image"]
TELEM = [
    "measured_force",
    "measured_torque",
    "compensated_base_force",
    "compensated_base_torque",
    "gripper_positions",
    "gripper_efforts",
    "gripper_velocities",
    "joint_positions",
    "joint_efforts",
    "joint_velocities",
    "pose",
    "velocity",
]
VERBS = ["Pick", "Insert", "Remove", "Place"]
BG = len(VERBS) * 2  # background class id
HZ = 2.0


def grid_times(duration: float) -> np.ndarray:
    n = max(int(round(duration * HZ)), 1)
    return (np.arange(n) + 0.5) / HZ


def cam_features(path: Path, t: np.ndarray) -> np.ndarray:
    out = []
    with h5py.File(path) as f:
        for cam in CAMS:
            if cam not in f:
                out.append(np.zeros((len(t), 768), np.float32))
                continue
            ts = f[cam]["timestamp"][:]
            feats = f[cam]["features"][:].astype(np.float32)
            idx = np.clip(np.searchsorted(ts, t), 0, len(ts) - 1)
            left = np.clip(idx - 1, 0, len(ts) - 1)
            take = np.where(np.abs(ts[left] - t) < np.abs(ts[idx] - t), left, idx)
            out.append(feats[take])
    return np.concatenate(out, axis=1)


def telemetry_features(path: Path, t: np.ndarray) -> np.ndarray:
    edges = np.concatenate([t - 0.5 / HZ, t[-1:] + 0.5 / HZ])
    out = []
    with h5py.File(path) as f:
        for name in TELEM:
            key = f"robot_state/{name}"
            if key not in f:
                continue
            ts = f[f"timestamps/{name}"][:]
            val = f[key][:].astype(np.float32)
            lo = np.searchsorted(ts, edges[:-1])
            hi = np.searchsorted(ts, edges[1:])
            mean = np.zeros((len(t), val.shape[1]), np.float32)
            std = np.zeros_like(mean)
            for i, (a, b) in enumerate(zip(lo, hi)):
                if b > a:
                    chunk = val[a:b]
                    mean[i] = chunk.mean(0)
                    std[i] = chunk.std(0)
                elif i:
                    mean[i] = mean[i - 1]
            out += [mean, std]
    return np.concatenate(out, axis=1)


def frame_labels(segments: list[dict], t: np.ndarray) -> np.ndarray:
    y = np.full(len(t), BG, np.int64)
    for seg in segments:
        verb = str(seg.get("text", "")).split(None, 1)[0]
        if verb not in VERBS:
            continue
        cls = VERBS.index(verb) * 2 + int(bool(seg.get("success", True)))
        y[(t >= seg["start"]) & (t < seg["end"])] = cls
    return y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--spans", type=Path, default=Path("spans_data.json"))
    ap.add_argument("--out", type=Path, default=Path("features"))
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args()

    spans = {s["id"]: s for s in json.loads(args.spans.read_text())["spans"]}

    for split in args.splits:
        src = args.data / split
        dst = args.out / split
        dst.mkdir(parents=True, exist_ok=True)
        clips = sorted(p for p in src.iterdir() if p.is_dir())
        for i, clip in enumerate(clips):
            cid = clip.name
            out_path = dst / f"{cid}.npz"
            if out_path.exists():
                continue
            telem_path = clip / f"{cid}.h5"
            with h5py.File(telem_path) as f:
                duration = float(f["timestamps/pose"][-1])
            span = spans.get(cid)
            if span is not None:
                duration = float(span["duration"])
            t = grid_times(duration)
            x = np.concatenate(
                [cam_features(clip / f"{cid}_dinov2.h5", t), telemetry_features(telem_path, t)],
                axis=1,
            ).astype(np.float16)
            y = frame_labels(span["segments"], t) if span else np.zeros(0, np.int64)
            np.savez(out_path, x=x, y=y, t=t.astype(np.float32), duration=duration)
            if i % 50 == 0:
                print(f"{split} {i}/{len(clips)} {cid} x={x.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
