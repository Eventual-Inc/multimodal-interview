"""Beam decoder with a grammar and duration prior over (verb, success) tokens.

score = w_bnd*boundary + w_verb*verb + w_succ*success + w_gram*grammar + w_dur*duration

Boundary peaks give candidate cuts; the beam picks the cut set and the token per
segment together, so the grammar can reject sequences the per-frame heads like.

    uv run scripts/decode.py --runs runs/cv0 ... runs/cv4 --split test --out predictions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import scoring
from train import load_split
from train_heads import HZ, MultiHead, VERBS, peaks

TOKENS = [f"{v}{s}" for v in VERBS for s in "+-"]
TID = {t: i for i, t in enumerate(TOKENS)}
END = BOS = len(TOKENS)  # index 8 doubles as <s> for context and </s> for output


def seq_of(span: dict) -> list[str]:
    return [f"{g['text'].split(None, 1)[0]}{'+' if g['success'] else '-'}" for g in span["segments"]]


class Grammar:
    """Interpolated trigram: P = l3*tri + l2*bi + l1*uni, fitted on train."""

    def __init__(self, spans: list[dict], l3=0.6, l2=0.3, l1=0.1, alpha=0.5):
        n = len(TOKENS) + 1
        uni = np.zeros(n)
        bi = np.zeros((n, n))
        tri = np.zeros((n, n, n))
        for s in spans:
            seq = [BOS, BOS] + [TID[t] for t in seq_of(s)] + [END]
            for a, b, c in zip(seq, seq[1:], seq[2:]):
                uni[c] += 1
                bi[b, c] += 1
                tri[a, b, c] += 1
        uni = (uni + alpha) / (uni + alpha).sum()
        bi = (bi + alpha) / (bi + alpha).sum(1, keepdims=True)
        tri = (tri + alpha) / (tri + alpha).sum(2, keepdims=True)
        self.log = np.log(l3 * tri + l2 * bi[None, :, :] + l1 * uni[None, None, :])

    def __call__(self, a: int, b: int, c: int) -> float:
        return float(self.log[a, b, c])


class Duration:
    """Log-normal duration model per token, fitted on train."""

    def __init__(self, spans: list[dict]):
        d = [[] for _ in TOKENS]
        for s in spans:
            for g, name in zip(s["segments"], seq_of(s)):
                d[TID[name]].append(np.log(max(g["end"] - g["start"], 0.25)))
        self.mu = np.array([np.mean(x) if x else 2.0 for x in d])
        self.sd = np.array([np.std(x) + 1e-2 if len(x) > 1 else 0.6 for x in d])

    def __call__(self, tid: int, secs: float) -> float:
        z = (np.log(max(secs, 0.25)) - self.mu[tid]) / self.sd[tid]
        return float(-0.5 * z * z - np.log(self.sd[tid]))


def clip_tables(models, c, device, thr_lo, min_gap):
    """Per-clip log-probability tables: boundary, verb, candidate cuts, span success."""
    x = torch.from_numpy(c["x"].T).unsqueeze(0).to(device)
    hs, vps, bps = [], [], []
    with torch.no_grad():
        for m in models:
            h, vl, bl = m(x)
            hs.append(h[0])
            vps.append(torch.softmax(vl[0], 0))
            bps.append(torch.sigmoid(bl[0]))
    bp = torch.stack(bps).mean(0).cpu().numpy()
    vlog = torch.log(torch.stack(vps).mean(0).clamp(min=1e-8)).cpu().numpy()
    cuts = [0] + peaks(bp, thr_lo, min_gap) + [len(bp)]
    spans = [(cuts[i], cuts[j]) for i in range(len(cuts)) for j in range(i + 1, len(cuts))]
    with torch.no_grad():
        p = torch.stack([torch.sigmoid(m.success(h, spans)) for m, h in zip(models, hs)]).mean(0)
    p = p.clamp(1e-6, 1 - 1e-6).cpu().numpy()
    slog = {s: (float(np.log(1 - p[i])), float(np.log(p[i]))) for i, s in enumerate(spans)}
    return bp, vlog, cuts, slog


def decode(tab, gram: Grammar, dur: Duration, w: dict, beam: int = 64):
    """Best (score, tokens, cut frames) under the weighted sum of head and grammar terms."""
    bp, vlog, cuts, slog = tab
    n = len(bp)
    lb = np.log(np.clip(bp, 1e-6, 1 - 1e-6))
    lnb = np.log(np.clip(1 - bp, 1e-6, 1 - 1e-6))
    base = float(lnb[1:n].sum())  # every frame a non-boundary; each cut swaps one term

    # state: (cut index, token two back, previous token, score, tokens, cut path)
    live = [(0, BOS, BOS, w["bnd"] * base, [], [0])]
    done = []
    for _ in range(len(cuts)):
        nxt = []
        for ci, p2, p1, sc, toks, path in live:
            a = cuts[ci]
            for cj in range(ci + 1, len(cuts)):
                b = cuts[cj]
                last = cj == len(cuts) - 1
                swap = 0.0 if last else float(lb[b] - lnb[b])
                for tid in range(len(TOKENS)):
                    v, ok = tid // 2, 1 - tid % 2
                    s2 = (sc + w["bnd"] * swap + w["verb"] * vlog[v, a:b].sum()
                          + w["succ"] * slog[(a, b)][ok] + w["gram"] * gram(p2, p1, tid)
                          + w["dur"] * dur(tid, (b - a) / HZ))
                    if last:
                        done.append((s2 + w["gram"] * gram(p1, tid, END), toks + [tid], path + [b]))
                    else:
                        nxt.append((cj, p1, tid, s2, toks + [tid], path + [b]))
        if not nxt:
            break
        nxt.sort(key=lambda z: -z[3])
        live = nxt[:beam]
    done.sort(key=lambda z: -z[0])
    return done[0]


def to_segments(toks, path, duration):
    return [{"start": 0.0 if i == 0 else round(path[i] / HZ, 3),
             "end": duration if i == len(toks) - 1 else round(path[i + 1] / HZ, 3),
             "success": t % 2 == 0, "label": VERBS[t // 2]} for i, t in enumerate(toks)]


def load_models(runs, device):
    models, mus, sds = [], [], []
    for r in runs:
        ck = torch.load(Path(r) / "best.pt", weights_only=False, map_location=device)
        a = ck["args"]
        m = MultiHead(3176, a["dim"], a["layers"], a["drop"], a["input_drop"]).to(device)
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m)
        mus.append(ck["mu"])
        sds.append(ck["sd"])
    return models, np.mean(mus, 0), np.mean(sds, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[f"runs/cv{k}" for k in range(5)])
    ap.add_argument("--features", type=Path, default=Path("features"))
    ap.add_argument("--split", nargs="+", default=["test"])
    ap.add_argument("--ids", type=Path, default=None, help="JSON list of clip ids to keep")
    ap.add_argument("--spans", type=Path, default=Path("spans_data.json"))
    ap.add_argument("--fit-splits", nargs="+", default=["train"], help="splits the priors are fitted on")
    ap.add_argument("--gt", type=Path, default=None, help="ground truth for scoring (default: --spans)")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--thr-lo", type=float, default=0.05)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--w", type=float, nargs=5, default=[1.0, 1.0, 1.0, 0.5, 0.5],
                    help="bnd verb succ gram dur")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gt = {s["id"]: s for s in json.loads((args.gt or args.spans).read_text())["spans"]}

    models, mu, sd = load_models(args.runs, device)
    clips = [c for sp in args.split for c in load_split(args.features, sp)]
    if args.ids:
        keep = set(json.loads(args.ids.read_text()))
        clips = [c for c in clips if c["id"] in keep]

    # the priors never see the clips under decode
    decoded = {c["id"] for c in clips}
    fit = [s for s in json.loads(args.spans.read_text())["spans"]
           if s["split"] in args.fit_splits and s["id"] not in decoded]
    gram = Grammar(fit)
    dur = Duration(fit)
    w = dict(zip(["bnd", "verb", "succ", "gram", "dur"], args.w))

    preds = []
    for c in clips:
        c["x"] = (c["x"] - mu) / sd
        tab = clip_tables(models, c, device, args.thr_lo, args.min_gap)
        _, toks, path = decode(tab, gram, dur, w, args.beam)
        preds.append({"episode": f"{c['split']}/{c['id']}", "segments": to_segments(toks, path, c["duration"])})

    ids = [p["episode"].split("/")[-1] for p in preds]
    rep = scoring.score_all(preds, {i: gt[i] for i in ids if i in gt}, 1.0)
    print(f"{'+'.join(args.split)}: seq_exact={rep['sequence_exact']:.4f} mae={rep['boundary_mae_s'] or 0:.4f} "
          f"within1s={rep['boundary_within_tol'] or 0:.4f} n={rep['n_episodes_scored']}")
    if args.out:
        args.out.write_text(json.dumps(preds, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
