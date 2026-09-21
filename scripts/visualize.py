#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["fastapi", "uvicorn", "h5py", "numpy"]
# ///
"""Local web viewer for episode / span folders under ./data/.

Shows multi-camera video, telemetry plots, and a high/low-level action
timeline on a shared playhead.

Example:
  uv run scripts/visualize.py
  uv run scripts/visualize.py --data data --spans spans_data.json --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import webbrowser
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "data"
DEFAULT_SPANS = ROOT / "spans_data.json"
DEFAULT_PORT = 8765
HTML_PATH = HERE / "visualize.html"

CAMERA_KEYS = (
    "hama1",
    "hama2",
    "hand",
    "capture_node-camera-image",
)
CAMERA_LABELS = {
    "hama1": "Hama1 (left)",
    "hama2": "Hama2 (right)",
    "hand": "Hand (wrist)",
    "capture_node-camera-image": "Event RGB",
}

# Prefer synced telemetry when present (README layout).
H5_CANDIDATES = ("_synced.h5", ".h5")
MAX_TELEMETRY_POINTS = 1000


def _scalar(x: Any) -> Any:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, np.void):
        return x.tobytes().decode("utf-8", errors="replace")
    if hasattr(x, "item"):
        try:
            x = x.item()
        except Exception:
            pass
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return x


def _read_leaf(group: h5py.Group) -> dict:
    text = _scalar(group["text"][()])
    return {
        "start": float(group["start"][()]),
        "end": float(group["end"][()]),
        "success": bool(group["success"][()]),
        "text": str(text),
    }


def load_segments_from_h5(path: Path) -> list[dict]:
    """Load hierarchical segments_info from an HDF5 file (clip- or episode-relative)."""
    with h5py.File(path, "r") as f:
        if "segments_info" not in f:
            return []
        segs_group = f["segments_info"]
        segments: list[dict] = []
        for i in range(len(segs_group)):
            g = segs_group[str(i)]
            seg = _read_leaf(g)
            ll_key = "low_level" if "low_level" in g else ("Low_level" if "Low_level" in g else None)
            if ll_key:
                ll = g[ll_key]
                seg["children"] = [_read_leaf(ll[str(j)]) for j in range(len(ll))]
            segments.append(seg)
        return segments


def _normalize_segment(seg: dict) -> dict:
    out = {
        "start": float(seg["start"]),
        "end": float(seg["end"]),
        "success": bool(seg.get("success", True)),
        "text": str(seg.get("text", "")),
    }
    children = seg.get("children") or seg.get("low_level") or []
    if isinstance(children, dict):
        # Ordered by numeric key if present
        keys = sorted(children.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
        children = [children[k] for k in keys]
    if children:
        out["children"] = [_normalize_segment(c) for c in children]
    return out


def load_segments_from_json_obj(obj: Any) -> list[dict] | None:
    """Extract a segment list from a JSON object, or None if not found."""
    if not isinstance(obj, dict):
        return None
    for key in ("segments", "segments_info"):
        if key not in obj:
            continue
        raw = obj[key]
        if isinstance(raw, list) and raw:
            return [_normalize_segment(s) for s in raw]
        if isinstance(raw, dict) and raw:
            keys = sorted(raw.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
            return [_normalize_segment(raw[k]) for k in keys]
    # Nested under a span wrapper
    if "spans" in obj and isinstance(obj["spans"], list) and len(obj["spans"]) == 1:
        return load_segments_from_json_obj(obj["spans"][0])
    return None


def load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def shift_segments(segments: list[dict], offset: float) -> list[dict]:
    """Subtract offset from all start/end times (episode → clip relative)."""
    out: list[dict] = []
    for seg in segments:
        s = {
            "start": float(seg["start"]) - offset,
            "end": float(seg["end"]) - offset,
            "success": bool(seg.get("success", True)),
            "text": str(seg.get("text", "")),
        }
        if "children" in seg:
            s["children"] = shift_segments(seg["children"], offset)
        out.append(s)
    return out


def segments_need_shift(segments: list[dict], start_s: float | None) -> bool:
    """True if segment times look episode-relative vs clip-relative videos."""
    if not segments or start_s is None or start_s < 1.0:
        return False
    min_start = min(float(s["start"]) for s in segments)
    # Within ~0.5s of the span window start → treat as episode-relative.
    return abs(min_start - start_s) < 0.5 or min_start >= start_s - 0.05


def find_h5(ep_dir: Path, stem: str) -> Path | None:
    for suffix in H5_CANDIDATES:
        # Prefer <stem>_synced.h5 then <stem>.h5
        if suffix == "_synced.h5":
            p = ep_dir / f"{stem}_synced.h5"
        else:
            p = ep_dir / f"{stem}.h5"
        if p.is_file():
            return p
    # Any h5 in the folder
    h5s = sorted(ep_dir.glob("*.h5"))
    # Prefer synced
    for p in h5s:
        if p.name.endswith("_synced.h5"):
            return p
    return h5s[0] if h5s else None


def find_videos(ep_dir: Path, stem: str, meta: dict | None) -> list[dict]:
    cameras: list[dict] = []
    meta_cams = (meta or {}).get("cameras") or {}
    for key in CAMERA_KEYS:
        path: Path | None = None
        fps = None
        if key in meta_cams and meta_cams[key].get("path"):
            candidate = ep_dir / meta_cams[key]["path"]
            if candidate.is_file():
                path = candidate
                fps = meta_cams[key].get("fps")
        if path is None:
            for pattern in (
                f"{stem}_{key}.mp4",
                f"{key}.mp4",
                f"*_{key}.mp4",
            ):
                matches = list(ep_dir.glob(pattern)) if "*" in pattern else [ep_dir / pattern]
                for m in matches:
                    if m.is_file():
                        path = m
                        break
                if path:
                    break
        if path is None:
            continue
        cameras.append(
            {
                "key": key,
                "label": CAMERA_LABELS.get(key, key),
                "filename": path.name,
                "url": f"/media/{ep_dir.name}/{path.name}",
                "fps": float(fps) if fps else None,
            }
        )
    return cameras


def downsample_series(
    t: np.ndarray, y: np.ndarray, max_points: int = MAX_TELEMETRY_POINTS
) -> tuple[list[float], list[float] | list[list[float]]]:
    n = len(t)
    if n == 0:
        return [], []
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.linspace(0, n - 1, max_points).astype(int)
    t_out = t[idx].astype(float).tolist()
    y_sel = y[idx]
    if y_sel.ndim == 1:
        return t_out, y_sel.astype(float).tolist()
    return t_out, y_sel.astype(float).tolist()


def load_telemetry(h5_path: Path) -> list[dict]:
    """Return a small set of downsampled telemetry series for plotting."""
    series: list[dict] = []
    with h5py.File(h5_path, "r") as f:
        if "robot_state" not in f or "timestamps" not in f:
            return series
        rs = f["robot_state"]
        ts = f["timestamps"]

        def add(name: str, key: str, transform=None, channels: list[str] | None = None):
            if key not in rs or key not in ts:
                return
            t = np.asarray(ts[key][:], dtype=float)
            y = np.asarray(rs[key][:], dtype=float)
            if transform is not None:
                y = transform(y)
            t_out, y_out = downsample_series(t, y)
            entry: dict[str, Any] = {"name": name, "key": key, "t": t_out, "y": y_out}
            if channels:
                entry["channels"] = channels
            series.append(entry)

        add(
            "Force magnitude",
            "measured_force",
            transform=lambda y: np.linalg.norm(y, axis=-1) if y.ndim > 1 else y,
        )
        add(
            "Gripper positions",
            "gripper_positions",
            channels=["finger1", "finger2"],
        )
        add(
            "Pose (xyz)",
            "pose",
            transform=lambda y: y[:, :3] if y.ndim > 1 and y.shape[-1] >= 3 else y,
            channels=["x", "y", "z"],
        )
    return series


def infer_duration(
    cameras: list[dict],
    meta: dict | None,
    segments: list[dict],
    telemetry: list[dict],
    h5_path: Path | None,
) -> float:
    candidates: list[float] = []
    if meta:
        for cam in (meta.get("cameras") or {}).values():
            if cam.get("duration_s"):
                candidates.append(float(cam["duration_s"]))
        if meta.get("end_s") is not None and meta.get("start_s") is not None:
            candidates.append(float(meta["end_s"]) - float(meta["start_s"]))
    for seg in segments:
        candidates.append(float(seg["end"]))
        for c in seg.get("children") or []:
            candidates.append(float(c["end"]))
    for s in telemetry:
        if s["t"]:
            candidates.append(float(s["t"][-1]))
    if h5_path and h5_path.is_file():
        try:
            with h5py.File(h5_path, "r") as f:
                if "timestamps" in f:
                    for key in ("hama1", "pose", "measured_force"):
                        if key in f["timestamps"]:
                            arr = f["timestamps"][key]
                            if len(arr):
                                candidates.append(float(arr[-1]))
                            break
        except OSError:
            pass
    return max(candidates) if candidates else 0.0


def discover_episode_dirs(data_dir: Path) -> list[Path]:
    """Find episode/span folders under data/, data/train/, data/test/."""
    if not data_dir.is_dir():
        return []

    found: list[Path] = []

    def is_episode_dir(p: Path) -> bool:
        if not p.is_dir():
            return False
        if any(p.glob("*.h5")):
            return True
        if any(p.glob("*_hama1.mp4")) or (p / "hama1.mp4").is_file():
            return True
        return False

    # Split layout
    for split in ("train", "validation", "test"):
        split_dir = data_dir / split
        if split_dir.is_dir():
            for child in sorted(split_dir.iterdir()):
                if is_episode_dir(child):
                    found.append(child)

    # Flat layout
    for child in sorted(data_dir.iterdir()):
        if child.name in ("train", "validation", "test"):
            continue
        if is_episode_dir(child):
            found.append(child)

    return found


def load_spans_index(path: Path | None) -> dict[str, dict]:
    """Index spans_data.json entries by clip id (folder name)."""
    if path is None or not path.is_file():
        return {}
    obj = load_json(path)
    if not isinstance(obj, dict):
        return {}
    spans = obj.get("spans")
    if not isinstance(spans, list):
        return {}
    index: dict[str, dict] = {}
    for span in spans:
        if not isinstance(span, dict):
            continue
        span_id = span.get("id")
        if isinstance(span_id, str) and span_id:
            index[span_id] = span
    return index


def load_segments_for_episode(
    ep_dir: Path,
    stem: str,
    meta: dict | None,
    *,
    spans_by_id: dict[str, dict] | None = None,
    spans_path: Path | None = None,
) -> tuple[list[dict], str | None]:
    """Return (segments in clip seconds, source description)."""
    start_s = float(meta["start_s"]) if meta and meta.get("start_s") is not None else None

    # 1) Catalog keyed by data/ folder id (spans_data.json)
    if spans_by_id and stem in spans_by_id:
        catalog = spans_by_id[stem]
        segs = load_segments_from_json_obj(catalog)
        if segs:
            # spans_data.json is already clip-relative; only shift if needed.
            if segments_need_shift(segs, start_s):
                segs = shift_segments(segs, float(start_s))
                label = spans_path.name if spans_path else "spans_data.json"
                return segs, f"{label} (shifted by start_s)"
            label = spans_path.name if spans_path else "spans_data.json"
            return segs, label

    # 2) Per-episode JSON in the folder
    json_candidates: list[Path] = []
    preferred = ep_dir / f"{stem}.json"
    if preferred.is_file() and preferred.name != f"{stem}.videos.json":
        json_candidates.append(preferred)
    for p in sorted(ep_dir.glob("*.json")):
        if p not in json_candidates:
            json_candidates.append(p)

    for path in json_candidates:
        obj = load_json(path)
        segs = load_segments_from_json_obj(obj)
        if segs:
            if segments_need_shift(segs, start_s):
                segs = shift_segments(segs, float(start_s))
                return segs, f"{path.name} (shifted by start_s)"
            return segs, path.name

    # 3) H5 segments_info
    h5 = find_h5(ep_dir, stem)
    if h5:
        segs = load_segments_from_h5(h5)
        if segs:
            if segments_need_shift(segs, start_s):
                segs = shift_segments(segs, float(start_s))
                return segs, f"{h5.name} segments_info (shifted)"
            return segs, f"{h5.name} segments_info"

    return [], None


def build_episode_payload(
    ep_dir: Path,
    data_dir: Path,
    *,
    spans_by_id: dict[str, dict] | None = None,
    spans_path: Path | None = None,
) -> dict:
    stem = ep_dir.name
    meta_path = ep_dir / f"{stem}.videos.json"
    meta = load_json(meta_path) if meta_path.is_file() else None
    if meta is None:
        # Also accept <stem>.json as video meta if it has cameras
        alt = load_json(ep_dir / f"{stem}.json")
        if isinstance(alt, dict) and "cameras" in alt:
            meta = alt

    catalog = (spans_by_id or {}).get(stem)

    h5_path = find_h5(ep_dir, stem)
    cameras = find_videos(ep_dir, stem, meta if isinstance(meta, dict) else None)
    segments, seg_source = load_segments_for_episode(
        ep_dir,
        stem,
        meta if isinstance(meta, dict) else None,
        spans_by_id=spans_by_id,
        spans_path=spans_path,
    )
    telemetry = load_telemetry(h5_path) if h5_path else []
    duration = infer_duration(
        cameras,
        meta if isinstance(meta, dict) else None,
        segments,
        telemetry,
        h5_path,
    )
    if catalog and catalog.get("duration"):
        duration = max(duration, float(catalog["duration"]))

    rel = ep_dir.relative_to(data_dir).as_posix()
    obj = None
    original_episode = None
    if isinstance(meta, dict):
        obj = meta.get("object")
        original_episode = meta.get("original_episode")
    if catalog:
        obj = obj or catalog.get("object")
        original_episode = original_episode or catalog.get("original_episode")

    return {
        "id": stem,
        "path": rel,
        "object": obj,
        "original_episode": original_episode,
        "duration": duration,
        "cameras": cameras,
        "segments": segments,
        "segments_source": seg_source,
        "telemetry": telemetry,
        "has_h5": h5_path is not None,
        "h5": h5_path.name if h5_path else None,
    }


def episode_summary(
    ep_dir: Path,
    data_dir: Path,
    *,
    spans_by_id: dict[str, dict] | None = None,
) -> dict:
    stem = ep_dir.name
    meta = load_json(ep_dir / f"{stem}.videos.json")
    obj = meta.get("object") if isinstance(meta, dict) else None
    catalog = (spans_by_id or {}).get(stem)
    if catalog and not obj:
        obj = catalog.get("object")
    n_mp4 = len(list(ep_dir.glob("*.mp4")))
    has_h5 = find_h5(ep_dir, stem) is not None
    return {
        "id": stem,
        "path": ep_dir.relative_to(data_dir).as_posix(),
        "object": obj,
        "n_videos": n_mp4,
        "has_h5": has_h5,
        "has_labels": bool(catalog and catalog.get("segments")),
    }


def create_app(data_dir: Path, spans_path: Path | None = None) -> FastAPI:
    data_dir = data_dir.resolve()
    spans_path = spans_path.resolve() if spans_path else None
    spans_by_id = load_spans_index(spans_path)
    app = FastAPI(title="Episode Visualizer")

    # Cache episode list lightly
    _cache: dict[str, Any] = {"episodes": None, "mtime": None}

    def list_episodes() -> list[dict]:
        dirs = discover_episode_dirs(data_dir)
        # Invalidate if folder count changes
        mtime = data_dir.stat().st_mtime if data_dir.is_dir() else 0
        if _cache["episodes"] is not None and _cache["mtime"] == (mtime, len(dirs)):
            return _cache["episodes"]
        episodes = [
            episode_summary(d, data_dir, spans_by_id=spans_by_id) for d in dirs
        ]
        _cache["episodes"] = episodes
        _cache["mtime"] = (mtime, len(dirs))
        return episodes

    def resolve_episode_dir(episode_id: str) -> Path:
        # Prevent path traversal
        if "/" in episode_id or "\\" in episode_id or ".." in episode_id:
            raise HTTPException(400, "Invalid episode id")
        for d in discover_episode_dirs(data_dir):
            if d.name == episode_id:
                return d
        raise HTTPException(404, f"Episode not found: {episode_id}")

    @app.get("/")
    def index() -> HTMLResponse:
        if not HTML_PATH.is_file():
            raise HTTPException(500, f"Missing UI file: {HTML_PATH}")
        return HTMLResponse(HTML_PATH.read_text())

    @app.get("/api/episodes")
    def api_episodes() -> JSONResponse:
        return JSONResponse(
            {
                "data_dir": str(data_dir),
                "spans_file": str(spans_path) if spans_path else None,
                "n_labeled": len(spans_by_id),
                "episodes": list_episodes(),
            }
        )

    @app.get("/api/episode/{episode_id}")
    def api_episode(episode_id: str) -> JSONResponse:
        ep_dir = resolve_episode_dir(episode_id)
        return JSONResponse(
            build_episode_payload(
                ep_dir,
                data_dir,
                spans_by_id=spans_by_id,
                spans_path=spans_path,
            )
        )

    @app.api_route("/media/{episode_id}/{filename}", methods=["GET", "HEAD"])
    async def media(episode_id: str, filename: str, request: Request) -> Response:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(400, "Invalid filename")
        ep_dir = resolve_episode_dir(episode_id)
        path = (ep_dir / filename).resolve()
        if not str(path).startswith(str(ep_dir.resolve())) or not path.is_file():
            raise HTTPException(404, "File not found")

        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        file_size = path.stat().st_size
        range_header = request.headers.get("range")
        is_head = request.method == "HEAD"

        if range_header:
            # bytes=start-end
            m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not m:
                raise HTTPException(416, "Invalid Range")
            start_s, end_s = m.group(1), m.group(2)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
            if start > end or start >= file_size:
                raise HTTPException(416, "Range Not Satisfiable")
            length = end - start + 1
            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
            }
            if is_head:
                return Response(status_code=206, media_type=media_type, headers=headers)
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(length)
            return Response(content=data, status_code=206, media_type=media_type, headers=headers)

        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        if is_head:
            return Response(status_code=200, media_type=media_type, headers=headers)
        return FileResponse(
            path,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes"},
        )

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize local episode/span data in the browser.")
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Data directory (default: {DEFAULT_DATA})",
    )
    p.add_argument(
        "--spans",
        type=Path,
        default=DEFAULT_SPANS,
        help=f"Span labels catalog (default: {DEFAULT_SPANS})",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default: {DEFAULT_PORT})")
    p.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser tab automatically",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data.expanduser().resolve()
    spans_path = args.spans.expanduser().resolve() if args.spans else None
    if not data_dir.is_dir():
        print(f"Data directory not found: {data_dir}")
        print("Download an episode first, e.g.:")
        print("  uv run scripts/download_dataset.py --episode 0000_ethernet_11.7_66.5")
        return 1

    episodes = discover_episode_dirs(data_dir)
    spans_by_id = load_spans_index(spans_path)
    print(f"Data:     {data_dir}")
    print(f"Episodes: {len(episodes)}")
    if spans_path:
        if spans_by_id:
            print(f"Labels:   {spans_path} ({len(spans_by_id)} spans)")
        else:
            print(f"Labels:   {spans_path} (missing or empty)")
    if not episodes:
        print("No episode folders found (need .h5 or *_hama1.mp4).")
    url = f"http://{args.host}:{args.port}/"
    print(f"Open:     {url}")

    app = create_app(data_dir, spans_path=spans_path if spans_by_id else None)

    if not args.no_open:
        # Open after a short delay so the server is listening
        def _open():
            webbrowser.open(url)

        import threading

        threading.Timer(0.6, _open).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
