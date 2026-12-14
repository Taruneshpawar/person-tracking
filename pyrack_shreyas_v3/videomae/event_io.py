"""Input/output contracts for VideoMAE event-level inference."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def event_metadata_paths(root: Path):
    return (path for path in root.rglob("*.json")
            if not path.name.endswith((".videomae.json", ".fusion.json", ".scoring.json")))


def iter_completed_events(events_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Yield valid, finalized event metadata from a recorder output directory.

    A partial clip is deliberately excluded.  A VideoMAE prediction on a clip
    missing its post-trigger context must not be used as a final decision.
    """
    root = Path(events_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Events directory does not exist: {root}")
    for metadata_path in sorted(event_metadata_paths(root)):
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid event JSON: {metadata_path}") from error
        if data.get("status") != "complete":
            continue
        video_path = Path(str(data.get("video_path", "")))
        if not video_path.is_file():
            raise FileNotFoundError(
                f"Completed event {metadata_path} has no readable video_path: {video_path}"
            )
        yield {"kind": "event", "metadata_path": metadata_path, "video_path": video_path, "data": data}


def iter_manifest(manifest_path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield labelled clips from a JSONL manifest used for demos/training."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {manifest}")
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} in {manifest}") from error
        clip_path = Path(str(row.get("clip_path", "")))
        if not clip_path.is_absolute():
            clip_path = (manifest.parent / clip_path).resolve()
        if not clip_path.is_file():
            raise FileNotFoundError(f"Missing clip on manifest line {line_number}: {clip_path}")
        yield {"kind": "manifest", "metadata_path": None, "video_path": clip_path, "data": row}


def write_result(target: str | Path, result: dict[str, Any], overwrite: bool = False) -> Path:
    """Write a linked result file without changing the original trigger JSON."""
    path = Path(target)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing VideoMAE result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp",
                            delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        # Windows readers can briefly prevent replacement of an open file.
        for attempt in range(5):
            try:
                if overwrite:
                    temp.replace(path)
                elif os.name == "nt":
                    temp.rename(path)
                else:
                    os.link(temp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    finally:
        temp.unlink(missing_ok=True)
    return path

