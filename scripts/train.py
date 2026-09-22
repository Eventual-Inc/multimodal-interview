"""Frame-wise (verb, success) classifier over cached 2 Hz features, decoded into segments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scoring

VERBS = ["Pick", "Insert", "Remove", "Place"]
BG = len(VERBS) * 2
NCLS = BG + 1
HZ = 2.0


def load_split(root: Path, split: str) -> list[dict]:
    clips = []
    for p in sorted((root / split).glob("*.npz")):
        d = np.load(p)
        clips.append(
            {
                "id": p.stem,
                "split": split,
                "x": d["x"].astype(np.float32),
                "y": d["y"].astype(np.int64),
                "duration": float(d["duration"]),
            }
        )
    return clips


class TCN(nn.Module):
    def __init__(self, dim_in: int, dim: int = 256, layers: int = 8, drop: float = 0.3, input_drop: float = 0.2):
        super().__init__()
        self.input_drop = nn.Dropout1d(input_drop)  # drops whole feature channels
        self.inp = nn.Conv1d(dim_in, dim, 1)
        self.blocks = nn.ModuleList()
        for i in range(layers):
            d = 2 ** (i % 5)
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(dim, dim, 3, padding=d, dilation=d),
                    nn.GroupNorm(8, dim),
                    nn.GELU(),
                    nn.Dropout(drop),
                    nn.Conv1d(dim, dim, 1),
                )
            )
        self.head = nn.Conv1d(dim, NCLS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, D, T)
        h = self.inp(self.input_drop(x))
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def batches(clips: list[dict], size: int, device: str, shuffle: bool):
    order = np.random.permutation(len(clips)) if shuffle else np.arange(len(clips))
    for i in range(0, len(order), size):
        group = [clips[j] for j in order[i : i + size]]
        tmax = max(len(c["x"]) for c in group)
        x = torch.zeros(len(group), group[0]["x"].shape[1], tmax)
        y = torch.full((len(group), tmax), -100, dtype=torch.long)
        for k, c in enumerate(group):
            n = len(c["x"])
            x[k, :, :n] = torch.from_numpy(c["x"].T)
            if len(c["y"]):
                y[k, :n] = torch.from_numpy(c["y"])
        yield x.to(device), y.to(device), group


def smoothing_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, 1)
    diff = (logp[:, :, 1:] - logp[:, :, :-1]).pow(2).clamp(max=16.0)
    mask = ((y[:, 1:] >= 0) & (y[:, :-1] >= 0)).unsqueeze(1)
    return (diff * mask).sum() / mask.sum().clamp(min=1) / NCLS


def median_filter(pred: np.ndarray, k: int) -> np.ndarray:
    if k < 3 or len(pred) < k:
        return pred
    pad = k // 2
    padded = np.pad(pred, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.array([np.bincount(w).argmax() for w in windows])


def decode(pred: np.ndarray, duration: float, min_frames: int, smooth: int) -> list[dict]:
    pred = median_filter(pred, smooth)
    runs: list[list] = []
    for i, c in enumerate(pred):
        if runs and runs[-1][0] == c:
            runs[-1][2] = i + 1
        else:
            runs.append([int(c), i, i + 1])
    # drop background and too-short runs, merging into the longer neighbour
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, (c, a, b) in enumerate(runs):
            if c != BG and b - a >= min_frames:
                continue
            left = runs[i - 1] if i else None
            right = runs[i + 1] if i + 1 < len(runs) else None
            keep = left if right is None or (left and left[2] - left[1] >= right[2] - right[1]) else right
            keep[1], keep[2] = min(keep[1], a), max(keep[2], b)
            runs.pop(i)
            changed = True
            break
    runs = [r for r in runs if r[0] != BG] or [[0, 0, len(pred)]]
    # merge identical adjacent classes after collapsing
    merged = [runs[0]]
    for r in runs[1:]:
        if r[0] == merged[-1][0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    segs = []
    for i, (c, a, b) in enumerate(merged):
        start = 0.0 if i == 0 else float(a) / HZ
        end = duration if i == len(merged) - 1 else float(b) / HZ
        segs.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "success": bool(c % 2),
                "label": VERBS[c // 2],
            }
        )
    return segs


def evaluate(model, clips, device, args, gt_by_id) -> tuple[float, float, list[dict]]:
    model.eval()
    preds = []
    with torch.no_grad():
        for x, y, group in batches(clips, args.batch, device, shuffle=False):
            logits = model(x)
            for k, c in enumerate(group):
                n = len(c["x"])
                p = logits[k, :, :n].argmax(0).cpu().numpy()
                preds.append(
                    {
                        "episode": f"{c['split']}/{c['id']}",
                        "segments": decode(p, c["duration"], args.min_frames, args.smooth),
                    }
                )
    if gt_by_id is None:
        return 0.0, 0.0, preds
    report = scoring.score_all(preds, {p["episode"].split("/")[1]: gt_by_id[p["episode"].split("/")[1]] for p in preds}, 1.0)
    return report["sequence_exact"], report["boundary_mae_s"] or 0.0, preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("features"))
    ap.add_argument("--spans", type=Path, default=Path("spans_data.json"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--input-drop", type=float, default=0.2)
    ap.add_argument("--smooth-weight", type=float, default=0.15)
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("runs/tcn"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    train = load_split(args.features, "train")
    val = load_split(args.features, "validation")
    test = load_split(args.features, "test")
    gt = {s["id"]: s for s in json.loads(args.spans.read_text())["spans"]}

    mu = np.concatenate([c["x"] for c in train]).mean(0)
    sd = np.concatenate([c["x"] for c in train]).std(0) + 1e-5
    for clips in (train, val, test):
        for c in clips:
            c["x"] = (c["x"] - mu) / sd

    model = TCN(train[0]["x"].shape[1], args.dim, args.layers, args.drop, args.input_drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * max(1, len(train) // args.batch + 1)
    )

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y, _ in batches(train, args.batch, device, shuffle=True):
            logits = model(x)
            loss = F.cross_entropy(logits, y, ignore_index=-100)
            loss = loss + args.smooth_weight * smoothing_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss)
        seq, mae, _ = evaluate(model, val, device, args, gt)
        print(f"epoch {epoch:3d} loss {total:.3f} val_seq_exact {seq:.4f} mae {mae:.3f}", flush=True)
        if seq > best:
            best = seq
            torch.save({"model": model.state_dict(), "mu": mu, "sd": sd, "args": vars(args)}, args.out / "best.pt")
            _, _, vp = evaluate(model, val, device, args, gt)
            (args.out / "val_predictions.json").write_text(json.dumps(vp, indent=1))
            _, _, tp = evaluate(model, test, device, args, None)
            (args.out / "test_predictions.json").write_text(json.dumps(tp, indent=1))
    print(f"best val sequence_exact {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
