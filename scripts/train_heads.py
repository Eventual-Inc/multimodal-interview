"""Three-head segmentation: per-frame boundary and verb, per-span success.

Fixes the single-head decoder, which merged equal neighbouring runs and so could
never emit a retry (Insert-fail, Insert-fail, ...).
"""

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
from train import TCN, load_split

VERBS = ["Pick", "Insert", "Remove", "Place"]
NVERB = len(VERBS) + 1  # + background
BGV = len(VERBS)
HZ = 2.0


def targets(span: dict, n: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Per-frame verb ids, per-frame boundary flags (-1 = ignore), and GT spans."""
    t = (np.arange(n) + 0.5) / HZ
    verb = np.full(n, BGV, np.int64)
    bnd = np.zeros(n, np.float32)
    segs = []
    for i, seg in enumerate(span["segments"]):
        name = str(seg.get("text", "")).split(None, 1)[0]
        if name not in VERBS:
            continue
        v = VERBS.index(name)
        mask = (t >= seg["start"]) & (t < seg["end"])
        verb[mask] = v
        a = int(np.clip(round(seg["start"] * HZ), 0, n - 1))
        b = int(np.clip(round(seg["end"] * HZ), a + 1, n))
        if i:
            bnd[a] = 1.0
        segs.append((a, b, v, int(bool(seg.get("success", True)))))
    # do not punish a peak one frame off a true cut
    near = np.convolve(bnd, [1, 1, 1], mode="same") > 0
    bnd = np.where(near & (bnd == 0), -1.0, bnd)
    return verb, bnd, segs


class MultiHead(nn.Module):
    def __init__(self, dim_in: int, dim: int, layers: int, drop: float, input_drop: float):
        super().__init__()
        self.trunk = TCN(dim_in, dim, layers, drop, input_drop)
        self.trunk.head = nn.Identity()
        self.verb = nn.Conv1d(dim, NVERB, 1)
        self.bnd = nn.Conv1d(dim, 1, 1)
        self.succ = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)  # (B, dim, T)
        return h, self.verb(h), self.bnd(h).squeeze(1)

    def success(self, h: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
        pooled = [torch.cat([h[:, a:b].mean(1), h[:, a:b].amax(1)]) for a, b in spans]
        return self.succ(torch.stack(pooled)).squeeze(1)


CAM, NCAM = 768, 4  # DINOv2 CLS per camera, then telemetry


def augment(c: dict, span: dict, rng: np.random.Generator, aug: list[str]) -> dict:
    """Random time crop, speed change and camera dropout, with the targets rebuilt."""
    x, n = c["x"], len(c["x"])
    a, b = 0, n
    if "crop" in aug:
        w = int(round(n * rng.uniform(0.7, 1.0)))
        a = int(rng.integers(0, n - w + 1))
        b = a + w
        x = x[a:b]
    r = 1.0
    if "speed" in aug:
        m = max(int(round(len(x) * rng.uniform(0.8, 1.25))), 4)
        r = m / len(x)
        x = F.interpolate(torch.from_numpy(x.T).unsqueeze(0), size=m, mode="linear", align_corners=False)
        x = x[0].numpy().T
    if "cam" in aug and rng.random() < 0.5:
        k = int(rng.integers(0, NCAM))
        x = x.copy()
        x[:, k * CAM : (k + 1) * CAM] = 0.0  # features are standardised, so zero is the mean view

    lo, hi = a / HZ, b / HZ
    segs = []
    for g in span["segments"]:
        if min(g["end"], hi) - max(g["start"], lo) <= 0.5 * (g["end"] - g["start"]):
            continue  # a segment mostly outside the window leaves the label sequence
        segs.append({**g, "start": (max(g["start"], lo) - lo) * r, "end": (min(g["end"], hi) - lo) * r})
    if not segs:
        return c
    out = dict(c, x=np.ascontiguousarray(x))
    out["verb"], out["bnd"], out["segs"] = targets({"segments": segs}, len(x))
    return out


def batch_clips(clips: list[dict], size: int, device: str, shuffle: bool, aug=None):
    order = np.random.permutation(len(clips)) if shuffle else np.arange(len(clips))
    for i in range(0, len(order), size):
        group = [clips[j] for j in order[i : i + size]]
        if aug is not None:
            group = [aug(c) for c in group]
        tmax = max(len(c["x"]) for c in group)
        x = torch.zeros(len(group), group[0]["x"].shape[1], tmax)
        for k, c in enumerate(group):
            x[k, :, : len(c["x"])] = torch.from_numpy(c["x"].T)
        yield x.to(device), group


def peaks(prob: np.ndarray, thr: float, min_gap: int) -> list[int]:
    cand = [i for i in range(1, len(prob)) if prob[i] >= thr]
    cand.sort(key=lambda i: -prob[i])
    chosen: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_gap for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def decode(
    model: MultiHead,
    h: torch.Tensor,
    verb_logits: torch.Tensor,
    bnd_prob: np.ndarray,
    duration: float,
    thr: float,
    min_gap: int,
) -> list[dict]:
    n = len(bnd_prob)
    cuts = [0] + peaks(bnd_prob, thr, min_gap) + [n]
    spans = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
    with torch.no_grad():
        succ = torch.sigmoid(model.success(h, spans)).cpu().numpy()
    out = []
    for i, (a, b) in enumerate(spans):
        scores = verb_logits[:, a:b].mean(1)
        v = int(scores[:BGV].argmax())
        out.append(
            {
                "start": 0.0 if i == 0 else round(a / HZ, 3),
                "end": duration if i == len(spans) - 1 else round(b / HZ, 3),
                "success": bool(succ[i] >= 0.5),
                "label": VERBS[v],
            }
        )
    return out


def predict(model, clips, device, thr, min_gap, batch) -> list[dict]:
    model.eval()
    preds = []
    with torch.no_grad():
        for x, group in batch_clips(clips, batch, device, False):
            h, vl, bl = model(x)
            bp = torch.sigmoid(bl).cpu().numpy()
            for k, c in enumerate(group):
                n = len(c["x"])
                preds.append(
                    {
                        "episode": f"{c['split']}/{c['id']}",
                        "segments": decode(model, h[k, :, :n], vl[k, :, :n], bp[k, :n], c["duration"], thr, min_gap),
                    }
                )
    return preds


def score(preds: list[dict], gt: dict) -> dict:
    ids = [p["episode"].split("/")[-1] for p in preds]
    return scoring.score_all(preds, {i: gt[i] for i in ids}, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("features"))
    ap.add_argument("--spans", type=Path, default=Path("spans_data.json"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--input-drop", type=float, default=0.4)
    ap.add_argument("--bnd-weight", type=float, default=1.0)
    ap.add_argument("--succ-weight", type=float, default=1.0)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--fold", type=int, default=0, help="held-out fold index over pooled episodes")
    ap.add_argument("--nfolds", type=int, default=5)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of the fit episodes to keep")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", nargs="*", default=[], choices=["crop", "speed", "cam"])
    ap.add_argument("--out", type=Path, default=Path("runs/heads"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    gt = {s["id"]: s for s in json.loads(args.spans.read_text())["spans"]}
    pool = load_split(args.features, "train") + load_split(args.features, "validation")

    # The fold partition is fixed, so --seed varies the fit alone and the
    # spread over seeds is the noise floor of one protocol.
    ep = lambda c: gt[c["id"]]["original_episode"]
    groups = sorted({ep(c) for c in pool})
    np.random.default_rng(0).shuffle(groups)
    held = set(groups[args.fold :: args.nfolds])
    rest = [g for g in groups if g not in held]
    sel_g = set(rest[::8])  # one episode in eight selects the checkpoint and the threshold
    rng = np.random.default_rng(args.seed)
    fit_g = rng.permutation([g for g in rest if g not in sel_g])
    fit_g = set(fit_g[: max(1, round(len(fit_g) * args.frac))])

    train = [c for c in pool if ep(c) in fit_g]
    sel = [c for c in pool if ep(c) in sel_g]
    heldout = [c for c in pool if ep(c) in held]
    rng.shuffle(train)
    print(f"fit {len(train)} clips / {len(fit_g)} episodes, select on {len(sel)}, "
          f"hold out {len(heldout)} clips / {len(held)} episodes", flush=True)

    mu = np.concatenate([c["x"] for c in train]).mean(0)
    sd = np.concatenate([c["x"] for c in train]).std(0) + 1e-5
    for clips in (train, sel, heldout):
        for c in clips:
            c["x"] = (c["x"] - mu) / sd
            c["verb"], c["bnd"], c["segs"] = targets(gt[c["id"]], len(c["x"]))
    (args.out / "heldout_ids.json").write_text(json.dumps([c["id"] for c in heldout]))

    n_pos = sum(s[3] for c in train for s in c["segs"])
    n_neg = sum(1 - s[3] for c in train for s in c["segs"])
    n_bnd = sum(float((c["bnd"] == 1).sum()) for c in train)
    n_frame = sum(len(c["x"]) for c in train)
    succ_pw = torch.tensor(n_neg / max(n_pos, 1), device=device)
    bnd_pw = torch.tensor((n_frame - n_bnd) / max(n_bnd, 1), device=device)
    print(f"success pos_weight {float(succ_pw):.2f}  boundary pos_weight {float(bnd_pw):.2f}", flush=True)

    model = MultiHead(train[0]["x"].shape[1], args.dim, args.layers, args.drop, args.input_drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * (len(train) // args.batch + 1)
    )

    aug = (lambda c: augment(c, gt[c["id"]], rng, args.aug)) if args.aug else None
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, group in batch_clips(train, args.batch, device, True, aug):
            h, vl, bl = model(x)
            v_loss = b_loss = s_loss = torch.zeros((), device=device)
            succ_logits, succ_y = [], []
            for k, c in enumerate(group):
                n = len(c["x"])
                v_loss = v_loss + F.cross_entropy(
                    vl[k, :, :n].unsqueeze(0), torch.from_numpy(c["verb"]).to(device).unsqueeze(0)
                )
                tb = torch.from_numpy(c["bnd"]).to(device)
                m = tb >= 0
                b_loss = b_loss + F.binary_cross_entropy_with_logits(
                    bl[k, :n][m], tb[m], pos_weight=bnd_pw
                )
                succ_logits.append(model.success(h[k, :, :n], [(a, b) for a, b, _, _ in c["segs"]]))
                succ_y += [float(s) for *_, s in c["segs"]]
            s_loss = F.binary_cross_entropy_with_logits(
                torch.cat(succ_logits), torch.tensor(succ_y, device=device), pos_weight=succ_pw
            )
            loss = v_loss / len(group) + args.bnd_weight * b_loss / len(group) + args.succ_weight * s_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())

        best_thr, best_seq, best_rep = 0.5, -1.0, None
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
            rep = score(predict(model, sel, device, thr, args.min_gap, args.batch), gt)
            if rep["sequence_exact"] > best_seq:
                best_thr, best_seq, best_rep = thr, rep["sequence_exact"], rep
        mae = best_rep["boundary_mae_s"] or 0.0
        print(f"epoch {epoch:3d} loss {total:.2f} sel_seq_exact {best_seq:.4f} mae {mae:.3f} thr {best_thr}", flush=True)
        if best_seq > best:
            best = best_seq
            torch.save({"model": model.state_dict(), "mu": mu, "sd": sd, "args": vars(args), "thr": best_thr}, args.out / "best.pt")
    print(f"best selection sequence_exact {best:.4f}")

    ck = torch.load(args.out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"])
    rep = score(predict(model, heldout, device, ck["thr"], args.min_gap, args.batch), gt)
    fit = score(predict(model, train, device, ck["thr"], args.min_gap, args.batch), gt)
    print(
        f"HELDOUT n_fit={len(train)} seq_exact={rep['sequence_exact']:.4f} "
        f"fit_seq_exact={fit['sequence_exact']:.4f} "
        f"mae={rep['boundary_mae_s'] or 0:.4f} within1s={rep['boundary_within_tol'] or 0:.4f} thr={ck['thr']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
