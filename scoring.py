"""
Script that computes a score for your resulting segments and labels for each episode.

Assumed input JSON to score:

[
  {
    "episode": "train/0006_round_peg_4_445.1_467.2",
    "segments": [
      {
        "start": 0.0,
        "end": 10.4,
        "success": true,
        "label": "Pick",
      },
      {
        "start": 10.4,
        "end": 22.1,
        "success": true,
        "label": "Insert",
      },
    ]
  },
  ...
]

Two independent scores:
  1. sequence_exact — mean fraction of episodes whose ordered (label, success)
     tokens match ground truth exactly (timestamps ignored).
  2. boundary_mae_s / boundary_within_tol — absolute error on unique partition
     cut times (n+1 cuts for n abutting segments), only on episodes with an
     exact sequence match. Shared start/end of adjacent segments are counted
     once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SPLIT_PREFIXES = ("train/", "validation/", "test/")


def episode_id(raw: str) -> str:
    """Strip optional split prefix; return the span / folder id."""
    s = raw.strip().rstrip("/")
    for prefix in SPLIT_PREFIXES:
        if s.startswith(prefix):
            return s[len(prefix) :]
    # Also accept "data/<id>/" style paths
    if s.startswith("data/"):
        return s[len("data/") :]
    return s


def verb_from_text(text: str) -> str:
    """First word of high-level text, e.g. 'Pick Ethernet.' -> 'Pick'."""
    return text.strip().split(None, 1)[0] if text.strip() else ""


def pred_tokens(segments: list[dict]) -> list[tuple[str, bool]]:
    return [(str(s["label"]), bool(s["success"])) for s in segments]


def gt_tokens(segments: list[dict]) -> list[tuple[str, bool]]:
    return [(verb_from_text(str(s.get("text", ""))), bool(s.get("success", True))) for s in segments]


def levenshtein(a: list[Any], b: list[Any]) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (0 if x == y else 1)
            curr.append(min(ins, delete, sub))
        prev = curr
    return prev[-1]


def sequence_similarity(a: list[Any], b: list[Any]) -> float:
    """Normalized Levenshtein similarity in [0, 1]; diagnostic only."""
    if not a and not b:
        return 1.0
    dist = levenshtein(a, b)
    return 1.0 - dist / max(len(a), len(b))


def load_gt(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    spans = data["spans"] if isinstance(data, dict) else data
    by_id: dict[str, dict] = {}
    for span in spans:
        sid = str(span["id"])
        by_id[sid] = span
    return by_id


def load_predictions(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("predictions JSON must be a list of episode objects")
    return data


def segment_cuts(segments: list[dict]) -> list[float]:
    """Unique partition cut times for abutting segments: n starts + final end."""
    if not segments:
        return []
    return [float(s["start"]) for s in segments] + [float(segments[-1]["end"])]


def score_episode(
    pred_segs: list[dict],
    gt_segs: list[dict],
    tol: float,
) -> dict[str, Any]:
    p_tok = pred_tokens(pred_segs)
    g_tok = gt_tokens(gt_segs)
    exact = p_tok == g_tok
    result: dict[str, Any] = {
        "pred_tokens": [{"label": l, "success": s} for l, s in p_tok],
        "gt_tokens": [{"label": l, "success": s} for l, s in g_tok],
        "sequence_exact": exact,
        "sequence_similarity": sequence_similarity(p_tok, g_tok),
        "boundary": None,
    }
    if not exact:
        return result

    pred_cuts = segment_cuts(pred_segs)
    gt_cuts = segment_cuts(gt_segs)
    abs_errs: list[float] = []
    within = 0
    cuts: list[dict[str, Any]] = []
    for i, (p, g) in enumerate(zip(pred_cuts, gt_cuts)):
        err = abs(p - g)
        abs_errs.append(err)
        ok = err <= tol
        within += int(ok)
        cuts.append(
            {
                "index": i,
                "pred": p,
                "gt": g,
                "abs_err_s": err,
                "within_tol": ok,
            }
        )
    result["boundary"] = {
        "mae_s": sum(abs_errs) / len(abs_errs) if abs_errs else 0.0,
        "within_tol_frac": within / len(abs_errs) if abs_errs else 1.0,
        "n_cuts": len(abs_errs),
        "cuts": cuts,
    }
    return result


def score_all(
    predictions: list[dict],
    gt_by_id: dict[str, dict],
    tol: float,
) -> dict[str, Any]:
    pred_ids: list[str] = []
    seen: set[str] = set()
    episodes: list[dict[str, Any]] = []
    missing_gt: list[str] = []
    duplicate_pred: list[str] = []

    for item in predictions:
        eid = episode_id(str(item["episode"]))
        if eid in seen:
            duplicate_pred.append(eid)
            continue
        seen.add(eid)
        pred_ids.append(eid)
        if eid not in gt_by_id:
            missing_gt.append(eid)
            continue
        gt = gt_by_id[eid]
        ep = score_episode(list(item.get("segments") or []), list(gt.get("segments") or []), tol)
        ep["episode"] = eid
        episodes.append(ep)

    missing_pred = sorted(set(gt_by_id) - seen)

    n = len(episodes)
    sequence_exact = (
        sum(1 for e in episodes if e["sequence_exact"]) / n if n else 0.0
    )
    sequence_similarity = (
        sum(e["sequence_similarity"] for e in episodes) / n if n else 0.0
    )

    boundary_maes: list[float] = []
    boundary_within: list[float] = []
    n_boundary_unscored = 0
    for e in episodes:
        if e["boundary"] is None:
            n_boundary_unscored += 1
        else:
            boundary_maes.append(e["boundary"]["mae_s"])
            boundary_within.append(e["boundary"]["within_tol_frac"])

    return {
        "tol_s": tol,
        "n_episodes_scored": n,
        "n_pred": len(pred_ids),
        "n_gt": len(gt_by_id),
        "sequence_exact": sequence_exact,
        "sequence_similarity": sequence_similarity,
        "boundary_mae_s": (
            sum(boundary_maes) / len(boundary_maes) if boundary_maes else None
        ),
        "boundary_within_tol": (
            sum(boundary_within) / len(boundary_within) if boundary_within else None
        ),
        "n_boundary_scored": len(boundary_maes),
        "n_boundary_unscored": n_boundary_unscored,
        "missing_gt": missing_gt,
        "missing_pred": missing_pred,
        "duplicate_pred": duplicate_pred,
        "episodes": episodes,
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"Episodes Scored:                              {report['n_episodes_scored']}")
    print(f"% of Episodes with Exact Sequence Match:      {report['sequence_exact'] * 100.0:.2f}%")
    print(f"Average Sequence Similarity (diagnostic):    {report['sequence_similarity'] * 100.0:.2f}%")
    mae = report["boundary_mae_s"]
    within = report["boundary_within_tol"]
    if mae is None:
        print("boundary_mae_s:      n/a (no sequence matches)")
        print("boundary_within_tol: n/a")
    else:
        print(f"Average Distance between Predicted and Ground Truth Boundary Cuts:      {mae:.4f} s")
        print(f"% of Boundary Cuts within Tolerance:                                    {within * 100.0:.2f}%  (tol={report['tol_s']}s)")
    print(
        f"Boundary Cuts Scored:     {report['n_boundary_scored']}  "
        f"Boundary Cuts Unscored:   {report['n_boundary_unscored']}"
    )
    print("Boundary cuts are unscored if the episode does not have an exact sequence match.")
    
    if report["missing_gt"]:
        print(f"pred missing gt:     {len(report['missing_gt'])}")
    if report["missing_pred"]:
        print(f"gt missing pred:     {len(report['missing_pred'])}")
    if report["duplicate_pred"]:
        print(f"duplicate pred ids:  {len(report['duplicate_pred'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score predicted high-level segments against spans_data.json"
    )
    parser.add_argument("--pred", type=Path, required=True, help="Predictions JSON")
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        help="Only score ground-truth episodes from this split",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=Path(__file__).resolve().parent / "spans_data.json",
        help="Ground-truth spans JSON (default: spans_data.json next to this script)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1.0,
        help="Boundary tolerance in seconds for boundary_within_tol (default: 1.0)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write full JSON report")
    args = parser.parse_args(argv)

    gt_by_id = load_gt(args.gt)
    if args.split:
        gt_by_id = {
            eid: span for eid, span in gt_by_id.items() if span.get("split") == args.split
        }
    predictions = load_predictions(args.pred)
    report = score_all(predictions, gt_by_id, args.tol)
    print_summary(report)

    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
