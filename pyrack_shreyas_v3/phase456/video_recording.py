"""Disk-backed annotated recording, finalized at measured capture throughput."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2


@dataclass
class Segment:
    final_path: Path
    capture_path: Path
    timestamps_path: Path
    size: tuple[int, int]
    count: int = 0
    first: float | None = None
    last: float | None = None


class TimedVideoRecorder:
    def __init__(self, output_dir, session_name, fallback_fps=30.0):
        self.output_dir = Path(output_dir)
        self.session_name = session_name
        self.fallback_fps = fallback_fps
        self.segments = []
        self.paths = []
        self.writer = None
        self.timestamps = None
        self.closed = False
        self.last_timestamp = None

    def _release_capture(self):
        try:
            if self.writer is not None:
                self.writer.release()
        finally:
            self.writer = None
            if self.timestamps is not None:
                self.timestamps.close()
                self.timestamps = None

    def write(self, annotated, timestamp):
        if self.closed:
            raise RuntimeError("Recording already closed")
        if not math.isfinite(timestamp) or (self.last_timestamp is not None and timestamp <= self.last_timestamp):
            raise ValueError("Video timestamps must be finite and strictly increasing")
        size = (annotated.shape[1], annotated.shape[0])
        if self.writer is None or self.segments[-1].size != size:
            self._release_capture()
            self.output_dir.mkdir(parents=True, exist_ok=True)
            suffix = f"_part{len(self.segments) + 1:02d}" if self.segments else ""
            stem = self.session_name + suffix
            segment = Segment(self.output_dir / f"{stem}.mp4",
                              self.output_dir / f"{stem}.capture.avi",
                              self.output_dir / f"{stem}.timestamps.jsonl", size)
            if any(p.exists() for p in (segment.final_path, segment.capture_path, segment.timestamps_path)):
                raise FileExistsError(f"Refusing to overwrite recording: {stem}")
            # MJPEG is a disk spool, not the final playback timebase. No frame
            # duplication, in-memory video buffer, or artificial inference delay.
            self.writer = cv2.VideoWriter(str(segment.capture_path),
                                          cv2.VideoWriter_fourcc(*"MJPG"), self.fallback_fps, size)
            if not self.writer.isOpened():
                self._release_capture()
                raise RuntimeError(f"Could not open VideoWriter: {segment.capture_path}")
            self.segments.append(segment)
            self.timestamps = segment.timestamps_path.open("x", encoding="utf-8")
            print(f"Recording annotated video to: {segment.final_path} (finalized on exit)")
        segment = self.segments[-1]
        self.writer.write(annotated)
        self.timestamps.write(json.dumps({"frame": segment.count, "timestamp": timestamp}) + "\n")
        self.timestamps.flush()
        segment.count += 1
        if segment.first is None:
            segment.first = timestamp
        segment.last = self.last_timestamp = timestamp

    def _finalize(self, segment):
        duration = segment.last - segment.first
        # An MP4 with N frames at N/duration FPS lasts exactly duration.
        # One-frame sessions have no measured span and use the fallback only.
        fps = segment.count / duration if segment.count > 1 and duration > 0 else self.fallback_fps
        temporary = segment.final_path.with_suffix(".finalizing.mp4")
        if temporary.exists() or segment.final_path.exists():
            raise FileExistsError(f"Refusing to overwrite output: {segment.final_path}")
        reader = cv2.VideoCapture(str(segment.capture_path))
        writer = None
        encoded = 0
        try:
            if not reader.isOpened():
                raise RuntimeError(f"Cannot read spool: {segment.capture_path}")
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, segment.size)
            if not writer.isOpened():
                raise RuntimeError(f"Cannot encode output: {temporary}")
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                writer.write(frame)
                encoded += 1
            if encoded != segment.count:
                raise RuntimeError(f"Spool frame mismatch: expected {segment.count}, decoded {encoded}")
        finally:
            reader.release()
            if writer is not None:
                writer.release()
        # Verify the actual container timebase before publishing the result.
        check = cv2.VideoCapture(str(temporary))
        try:
            actual_fps = check.get(cv2.CAP_PROP_FPS)
            actual_count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
            if not check.isOpened() or not math.isfinite(actual_fps) or actual_fps <= 0 or actual_count != encoded:
                raise RuntimeError(f"Output verification failed: {temporary}")
            actual_duration = actual_count / actual_fps
            expected_duration = duration if duration > 0 else segment.count / self.fallback_fps
            if abs(actual_duration - expected_duration) > max(0.1, expected_duration * 0.02):
                raise RuntimeError(f"Output timing mismatch: {actual_duration} vs {expected_duration}")
        finally:
            check.release()
        temporary.rename(segment.final_path)
        self.paths.append(segment.final_path)
        segment.capture_path.unlink()
        print(f"Finalized {segment.final_path}: {encoded} frames, {actual_fps:.3f} FPS, {actual_duration:.2f}s")
        return {"path": str(segment.final_path), "frames": encoded,
                "first_timestamp": segment.first, "last_timestamp": segment.last,
                "measured_seconds": duration, "effective_fps": actual_fps,
                "video_seconds": actual_duration}

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._release_capture()
        reports, errors = [], []
        for segment in self.segments:
            if not segment.count:
                continue
            try:
                reports.append(self._finalize(segment))
            except Exception as exc:
                errors.append(f"{segment.final_path}: {exc}; spool retained at {segment.capture_path}")
        if self.segments:
            report_path = self.output_dir / f"{self.session_name}.video_timing.json"
            with report_path.open("x", encoding="utf-8") as handle:
                json.dump({"segments": reports, "errors": errors}, handle, indent=2)
        if errors:
            raise RuntimeError("Video finalization failed: " + "; ".join(errors))
