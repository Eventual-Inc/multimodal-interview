#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["fastapi", "uvicorn", "h5py", "numpy", "av"]
# ///
"""Local web viewer for clip folders under ./data/.

Shows multi-camera video, telemetry plots, and the high-level action timeline
on a shared playhead. Everything is on the telemetry clock: video frame i of
camera c is shown at timestamps/<c>[i].

Example:
  uv run scripts/visualize.py
  uv run scripts/visualize.py --data data --spans spans_data.json --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import threading
import webbrowser
from pathlib import Path

import av
import h5py
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HTML_PATH = HERE / "visualize.html"
SPLITS = ("train", "validation", "test")
CAMERAS = {
    "hama1": "Hama1 (left)",
    "hama2": "Hama2 (right)",
    "hand": "Hand (wrist)",
    "capture_node-camera-image": "Event RGB",
}
MAX_TELEMETRY_POINTS = 1000


def discover_clips(data_dir: Path) -> dict[str, Path]:
    return {
        d.name: d
        for split in SPLITS
        if (data_dir / split).is_dir()
        for d in sorted((data_dir / split).iterdir())
        if (d / f"{d.name}.h5").is_file()
    }


def load_spans(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {s["id"]: s for s in json.loads(path.read_text())["spans"]}


def video_fps(path: Path) -> float:
    with av.open(str(path)) as c:
        return float(c.streams.video[0].average_rate)


def downsample(t: np.ndarray, y: np.ndarray) -> tuple[list, list]:
    idx = np.linspace(0, len(t) - 1, min(len(t), MAX_TELEMETRY_POINTS)).astype(int)
    return t[idx].tolist(), y[idx].tolist()


def build_payload(clip_dir: Path, span: dict | None) -> dict:
    stem = clip_dir.name
    with h5py.File(clip_dir / f"{stem}.h5", "r") as f:
        rs, ts = f["robot_state"], f["timestamps"]
        telemetry = []
        for name, key, transform, channels in (
            ("Force magnitude", "measured_force", lambda y: np.linalg.norm(y, axis=-1), None),
            ("Gripper positions", "gripper_positions", lambda y: y, ["finger1", "finger2"]),
            ("Pose (xyz)", "pose", lambda y: y[:, :3], ["x", "y", "z"]),
        ):
            t, y = downsample(ts[key][:], transform(rs[key][:]))
            telemetry.append({"name": name, "t": t, "y": y, "channels": channels})

        cameras = []
        for key, label in CAMERAS.items():
            mp4 = clip_dir / f"{stem}_{key}.mp4"
            if mp4.is_file() and key in ts:
                cameras.append({
                    "key": key,
                    "label": label,
                    "url": f"/media/{stem}/{mp4.name}",
                    "fps": video_fps(mp4),
                    "ts": ts[key][:].tolist(),
                })
        duration = float(ts["pose"][-1])

    segments = [
        {k: s[k] for k in ("start", "end", "success", "text")}
        for s in (span or {}).get("segments", [])
    ]
    return {
        "id": stem,
        "object": (span or {}).get("object"),
        "duration": duration,
        "cameras": cameras,
        "segments": segments,
        "telemetry": telemetry,
    }


def create_app(data_dir: Path, spans_path: Path) -> FastAPI:
    spans = load_spans(spans_path)
    app = FastAPI(title="Episode Visualizer")

    def clip_dir(clip_id: str) -> Path:
        d = discover_clips(data_dir).get(clip_id)
        if d is None:
            raise HTTPException(404, f"Clip not found: {clip_id}")
        return d

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(HTML_PATH.read_text())

    @app.get("/api/episodes")
    def api_episodes() -> JSONResponse:
        return JSONResponse({"episodes": [
            {"id": cid, "object": spans.get(cid, {}).get("object")}
            for cid in discover_clips(data_dir)
        ]})

    @app.get("/api/episode/{clip_id}")
    def api_episode(clip_id: str) -> JSONResponse:
        return JSONResponse(build_payload(clip_dir(clip_id), spans.get(clip_id)))

    @app.api_route("/media/{clip_id}/{filename}", methods=["GET", "HEAD"])
    def media(clip_id: str, filename: str, request: Request) -> Response:
        d = clip_dir(clip_id)
        path = d / filename
        if path.parent != d or not path.is_file():
            raise HTTPException(404, "File not found")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        size = path.stat().st_size
        m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
        if not m:
            return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes"})
        start = int(m.group(1) or 0)
        end = min(int(m.group(2) or size - 1), size - 1)
        if start > end:
            raise HTTPException(416, "Range Not Satisfiable")
        headers = {
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
        }
        if request.method == "HEAD":
            return Response(status_code=206, media_type=media_type, headers=headers)
        with open(path, "rb") as fh:
            fh.seek(start)
            data = fh.read(end - start + 1)
        return Response(content=data, status_code=206, media_type=media_type, headers=headers)

    return app


def main() -> int:
    p = argparse.ArgumentParser(description="Visualize local clip data in the browser.")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--spans", type=Path, default=ROOT / "spans_data.json")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="Do not open a browser tab")
    args = p.parse_args()

    data_dir = args.data.expanduser().resolve()
    n = len(discover_clips(data_dir))
    print(f"Data:  {data_dir} ({n} clips)")
    if not n:
        print("No clips found. Download some first, e.g.:")
        print("  uv run scripts/download_dataset.py --sample 5")
        return 1
    url = f"http://{args.host}:{args.port}/"
    print(f"Open:  {url}")
    if not args.no_open:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    uvicorn.run(create_app(data_dir, args.spans.expanduser().resolve()), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
