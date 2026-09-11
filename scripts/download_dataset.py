#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3"]
# ///
"""Copy the interview dataset from Cloudflare R2 (S3-compatible) to local disk.

Reads AWS credentials / endpoint from a `.env` file in the template repo root
(copy `.env.template` → `.env` and fill in your keys).

Example:
  uv run scripts/download_dataset.py
  uv run scripts/download_dataset.py --split train
  uv run scripts/download_dataset.py --split train --episode 2025-01-09-13-57-17
  uv run scripts/download_dataset.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_S3_URI = "s3://reassemble/episodes"
DEFAULT_DEST = ROOT / "data"
DEFAULT_WORKERS = 8


def load_dotenv(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE parser (no dependency on python-dotenv)."""
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            env[key] = value
    return env


def apply_dotenv(path: Path) -> None:
    """Load .env into os.environ without overwriting already-set vars."""
    for key, value in load_dotenv(path).items():
        os.environ.setdefault(key, value)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Return (bucket, prefix). Prefix has no leading slash; may be empty."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected s3://bucket[/prefix], got {uri!r}")
    prefix = parsed.path.lstrip("/")
    return parsed.netloc, prefix


def human_bytes(n: int) -> str:
    """Format byte count as a short human-readable string."""
    if n < 0:
        n = 0
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(n)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{n} B"


def make_s3_client():
    """Build a boto3 S3 client for R2 using env credentials / endpoint."""
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    region = (
        os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "wnam"
    )

    missing = [
        name
        for name, val in [
            ("AWS_ACCESS_KEY_ID", access_key),
            ("AWS_SECRET_ACCESS_KEY", secret_key),
            ("AWS_ENDPOINT_URL", endpoint),
        ]
        if not val or val.startswith("<")
    ]
    if missing:
        raise SystemExit(
            "Missing AWS credentials/endpoint. Copy `.env.template` to `.env`, "
            f"fill in keys, then retry. Missing: {', '.join(missing)}"
        )

    # Path-style addressing is required for Cloudflare R2.
    config = Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        retries={"max_attempts": 5, "mode": "standard"},
    )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        config=config,
    )


@dataclass(frozen=True)
class RemoteObject:
    key: str
    size: int
    rel_path: str  # path under dest (e.g. train/<id>/file.h5 or <id>/file.h5)

    @property
    def split(self) -> str:
        """Return train/test if present, else a bucket label for summaries."""
        first = self.rel_path.split("/", 1)[0]
        if first in ("train", "test"):
            return first
        return "episodes"


def list_objects(
    client,
    bucket: str,
    prefix: str,
    *,
    split: str | None,
    episodes: set[str] | None,
) -> list[RemoteObject]:
    """List matching objects under the dataset prefix.

    Supports either layout under the URI prefix:
      - split:   train|test/<episode_id>/...
      - flat:    <episode_id>/...
    """
    base = prefix.rstrip("/")
    list_prefix = f"{base}/" if base else ""
    if split:
        list_prefix = f"{list_prefix}{split}/"
        if episodes and len(episodes) == 1:
            list_prefix = f"{list_prefix}{next(iter(episodes))}/"
    elif episodes and len(episodes) == 1:
        list_prefix = f"{list_prefix}{next(iter(episodes))}/"

    objects: list[RemoteObject] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        for item in page.get("Contents") or []:
            key = item["Key"]
            if key.endswith("/"):
                continue
            # Strip the dataset prefix so local layout mirrors train|test/... or <id>/...
            if base and key.startswith(base + "/"):
                rel = key[len(base) + 1 :]
            elif not base:
                rel = key
            else:
                continue

            parts = rel.split("/")
            if len(parts) < 2:
                continue

            if parts[0] in ("train", "test"):
                if len(parts) < 3:
                    continue
                obj_split, episode_id = parts[0], parts[1]
                if split and obj_split != split:
                    continue
                if episodes and episode_id not in episodes:
                    continue
            else:
                # Flat layout: <episode_id>/files...
                if split:
                    # User asked for a split folder that this object is not under.
                    continue
                episode_id = parts[0]
                if episodes and episode_id not in episodes:
                    continue

            objects.append(
                RemoteObject(key=key, size=int(item["Size"]), rel_path=rel)
            )

    objects.sort(key=lambda o: o.rel_path)
    return objects


def local_status(obj: RemoteObject, dest: Path) -> str:
    """Return 'present', 'partial', or 'missing' for a local file."""
    path = dest / obj.rel_path
    if not path.is_file():
        return "missing"
    local_size = path.stat().st_size
    if local_size == obj.size:
        return "present"
    return "partial"


def print_storage_summary(objects: list[RemoteObject], dest: Path) -> None:
    """Print per-split and total storage estimate (dry-run / status)."""
    by_split: dict[str, list[RemoteObject]] = {}
    for obj in objects:
        by_split.setdefault(obj.split or "?", []).append(obj)

    total_files = 0
    total_bytes = 0
    for split_name in sorted(by_split):
        objs = by_split[split_name]
        n = len(objs)
        size = sum(o.size for o in objs)
        present = sum(
            o.size for o in objs if local_status(o, dest) == "present"
        )
        to_download = size - present
        total_files += n
        total_bytes += size
        print(
            f"{split_name}:  {n} files, {human_bytes(size)} "
            f"({human_bytes(present)} already local, "
            f"{human_bytes(to_download)} to download)"
        )

    print(f"Total:  {total_files} files, {human_bytes(total_bytes)}")


def download_one(
    client,
    bucket: str,
    obj: RemoteObject,
    dest: Path,
    *,
    overwrite: bool,
) -> str:
    """Download one object. Returns 'downloaded', 'skipped', or 'overwritten'."""
    out = dest / obj.rel_path
    status = local_status(obj, dest)
    if status == "present" and not overwrite:
        return "skipped"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    try:
        client.download_file(bucket, obj.key, str(tmp))
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return "overwritten" if status != "missing" else "downloaded"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download the interview dataset from S3/R2 to local disk."
    )
    p.add_argument(
        "--s3-uri",
        default=None,
        help=f"Source URI (default: DATASET_S3_URI or {DEFAULT_S3_URI})",
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"Local destination directory (default: {DEFAULT_DEST})",
    )
    p.add_argument(
        "--split",
        choices=("train", "test"),
        default=None,
        help="Only download this split",
    )
    p.add_argument(
        "--episode",
        action="append",
        default=[],
        metavar="ID",
        help="Only download this episode id (repeatable)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Parallel download threads (default: {DEFAULT_WORKERS})",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files that already match remote size",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching objects and estimate local storage; do not download",
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=ROOT / ".env",
        help="Path to .env with AWS credentials (default: template/.env)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_dotenv(args.env_file)

    s3_uri = (
        args.s3_uri
        or os.environ.get("DATASET_S3_URI")
        or DEFAULT_S3_URI
    ).rstrip("/")
    dest = args.dest.expanduser().resolve()
    episodes = set(args.episode) if args.episode else None

    try:
        bucket, prefix = parse_s3_uri(s3_uri)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    client = make_s3_client()

    print(f"Source: {s3_uri}/")
    print(f"Dest:   {dest}/")
    if args.split:
        print(f"Split:  {args.split}")
    if episodes:
        print(f"Episodes: {', '.join(sorted(episodes))}")

    try:
        objects = list_objects(
            client,
            bucket,
            prefix,
            split=args.split,
            episodes=episodes,
        )
    except ClientError as exc:
        raise SystemExit(f"Failed to list objects: {exc}") from exc

    if not objects:
        raise SystemExit("No matching objects found under the given filters.")

    print()
    print_storage_summary(objects, dest)

    if args.dry_run:
        print()
        print("Dry run — listing first 20 keys:")
        for obj in objects[:20]:
            print(f"  {obj.rel_path}  ({human_bytes(obj.size)})")
        if len(objects) > 20:
            print(f"  ... and {len(objects) - 20} more")
        return 0

    print()
    downloaded = skipped = overwritten = failed = 0
    workers = max(1, args.workers)

    def _task(obj: RemoteObject) -> tuple[RemoteObject, str]:
        # Each thread gets its own client to avoid shared-session races.
        thread_client = make_s3_client()
        result = download_one(
            thread_client, bucket, obj, dest, overwrite=args.overwrite
        )
        return obj, result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_task, obj): obj for obj in objects}
        for i, fut in enumerate(as_completed(futures), 1):
            obj = futures[fut]
            try:
                _, result = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[{i}/{len(objects)}] FAILED {obj.rel_path}: {exc}")
                continue
            if result == "skipped":
                skipped += 1
            elif result == "overwritten":
                overwritten += 1
                print(f"[{i}/{len(objects)}] overwrite {obj.rel_path}")
            else:
                downloaded += 1
                print(f"[{i}/{len(objects)}] download  {obj.rel_path}")

    print()
    print(
        f"Done: {downloaded} downloaded, {overwritten} overwritten, "
        f"{skipped} skipped, {failed} failed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
