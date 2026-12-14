"""Timestamp-based pre/post-trigger event clip recording."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np
from videomae.event_io import utc_now, write_result


def _safe_component(value: object) -> str:
    """Return a filesystem-safe camera/person identifier without changing IDs in metadata."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "unknown"


@dataclass
class _BufferedFrame:
    timestamp: float
    frame: np.ndarray


@dataclass
class _ActiveEvent:
    event_id: str
    person_id: int
    stop_timestamp: float
    metadata_path: Path
    writer: cv2.VideoWriter
    size: tuple[int, int]
    metadata: dict
    frame_count: int = 0
    last_timestamp: float | None = None
    finished: bool = False


class EventRecorder:
    """Record one raw-video clip for each qualifying trigger edge.

    Call ``observe_frame`` once per processed frame before calling
    ``start_event`` for that frame's trigger. The current frame is then part of
    the pre-buffer and therefore appears once in the newly created event.
    """

    def __init__(self, output_dir, camera_id, fps, pre_seconds=5.0, post_seconds=5.0, on_update=None):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        if pre_seconds <= 0 or post_seconds <= 0:
            raise ValueError("pre_seconds and post_seconds must be positive")
        self.output_dir = Path(output_dir).resolve()
        self.camera_id = str(camera_id)
        self.fps = float(fps)
        self.pre_seconds = float(pre_seconds)
        self.post_seconds = float(post_seconds)
        self.history: deque[_BufferedFrame] = deque()
        self.active: dict[int, _ActiveEvent] = {}
        self.cooldown_until: dict[int, float] = {}
        self.on_update = on_update
        self._last_timestamp: float | None = None
        self.closed = False

    def observe_frame(self, frame, timestamp):
        """Add an original BGR frame to the pre-buffer and active sessions."""
        if self.closed:
            raise RuntimeError("EventRecorder is closed")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR HWC image")
        if not np.isfinite(timestamp) or (self._last_timestamp is not None and timestamp <= self._last_timestamp):
            raise ValueError("frame timestamps must be finite and strictly increasing")
        self._last_timestamp = float(timestamp)
        if self.history and frame.shape != self.history[-1].frame.shape:
            for event in list(self.active.values()):
                self._finish(event, "source_resolution_changed")
            self.history.clear()
            self.cooldown_until.clear()
        # Preserve raw frames for downstream VideoMAE and avoid later in-place drawing.
        saved = _BufferedFrame(float(timestamp), frame.copy())
        self.history.append(saved)
        self._trim_history(timestamp)
        for event in list(self.active.values()):
            self._write(event, saved)
            if timestamp + 1e-9 >= event.stop_timestamp:
                self._finish(event, "complete")

    def start_event(self, *, person_id, timestamp, trigger_score, trigger_reasons, source, extra_metadata=None):
        """Create an event from the current pre-buffer, unless it is deduplicated.

        Returns the event ID, or ``None`` if that person's event is still active
        or inside its post-event cooldown.
        """
        person_id = int(person_id)
        if self.closed:
            raise RuntimeError("EventRecorder is closed")
        if not self.history or not np.isfinite(timestamp):
            raise ValueError("observe at least one timestamped frame before starting an event")
        if abs(self.history[-1].timestamp - float(timestamp)) > 1e-6:
            raise ValueError("start_event timestamp must be the most recently observed frame")
        if person_id in self.active or timestamp < self.cooldown_until.get(person_id, float("-inf")):
            return None

        created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        camera_component = _safe_component(self.camera_id)
        person_component = _safe_component(person_id)
        event_id = f"{camera_component}_person_{person_component}_{created}_{uuid4().hex}"
        event_dir = self.output_dir / camera_component / f"person_{person_component}"
        event_dir.mkdir(parents=True, exist_ok=True)
        video_path = event_dir / f"{event_id}.mp4"
        metadata_path = event_dir / f"{event_id}.json"
        if video_path.exists() or metadata_path.exists():
            raise FileExistsError(f"Refusing to overwrite event: {event_id}")

        first = next((item for item in self.history if item.timestamp >= timestamp - self.pre_seconds), self.history[0])
        size = (first.frame.shape[1], first.frame.shape[0])
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not create event clip: {video_path}")
        metadata = {
            **(extra_metadata or {}),
            "event_id": event_id,
            "camera_id": self.camera_id,
            "person_id": person_id,
            "source": str(source),
            "created_at_utc": utc_now(),
            "trigger_timestamp_sec": float(timestamp),
            "clip_start_timestamp_sec": first.timestamp,
            "requested_clip_end_timestamp_sec": float(timestamp + self.post_seconds),
            "pre_trigger_seconds": self.pre_seconds,
            "post_trigger_seconds": self.post_seconds,
            "fps": self.fps,
            "trigger_score": float(trigger_score),
            "trigger_reasons": list(trigger_reasons),
            "video_path": str(video_path),
        }
        event = _ActiveEvent(event_id, person_id, float(timestamp + self.post_seconds),
                             metadata_path, writer, size, metadata)
        try:
            for item in self.history:
                if item.timestamp >= timestamp - self.pre_seconds:
                    self._write(event, item)
            self._metadata(event, "recording")
        except Exception:
            writer.release()
            raise
        self.active[person_id] = event
        # Avoid a duplicate event until this candidate's post-trigger window ends.
        self.cooldown_until[person_id] = event.stop_timestamp
        return event_id

    def close(self, reason="source_ended"):
        """Finalize incomplete sessions honestly if the source ends early."""
        if self.closed:
            return
        self.closed = True
        for event in list(self.active.values()):
            self._finish(event, reason)

    def _trim_history(self, timestamp):
        cutoff = timestamp - self.pre_seconds
        while len(self.history) > 1 and self.history[0].timestamp < cutoff:
            self.history.popleft()

    def _write(self, event, item):
        if event.finished:
            return
        if (item.frame.shape[1], item.frame.shape[0]) != event.size:
            raise ValueError("source resolution changed during an active event")
        event.writer.write(item.frame)
        event.frame_count += 1
        event.last_timestamp = item.timestamp

    def _metadata(self, event, status):
        data = {
            **event.metadata,
            "clip_end_timestamp_sec": event.last_timestamp,
            "frame_count": event.frame_count,
            "status": status,
        }
        write_result(event.metadata_path, data, overwrite=status != "recording")
        if self.on_update is not None:
            self.on_update(event.metadata_path, data)

    def _finish(self, event, status):
        if event.finished:
            return
        try:
            event.writer.release()
        finally:
            event.finished = True
            self.active.pop(event.person_id, None)
        self._metadata(event, status)
