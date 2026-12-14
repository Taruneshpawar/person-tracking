"""Schedule shelf scans and retain the last stable zones for each source."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import cv2
import numpy as np

from .grounded_shelves import ShelfDetection, position_matches
from .shelf_zones import ShelfZone, ShelfZones
from videomae.event_io import write_result


SAMPLE_COUNT = 4
SAMPLE_INTERVAL = 1.0


def shelf_cache_path(directory, source, camera_id, detector_model, segmenter_model):
    identity = [camera_id, source, detector_model, segmenter_model]
    if isinstance(source, str) and "://" not in source:
        path = Path(source).resolve()
        stat = path.stat()
        identity[1] = [str(path), stat.st_size, stat.st_mtime_ns]
    key = sha256(json.dumps(identity).encode()).hexdigest()[:24]
    return directory / f"{key}.json"


def polygon_bounds(polygon):
    return np.concatenate((polygon.min(axis=0), polygon.max(axis=0)))


def same_outline(left, right, frame_size):
    shape = frame_size[::-1]
    a = cv2.fillPoly(np.zeros(shape, np.uint8), [left.astype(np.int32)], 1)
    b = cv2.fillPoly(np.zeros(shape, np.uint8), [right.astype(np.int32)], 1)
    return np.count_nonzero(a & b) >= 0.90 * np.count_nonzero(a | b)


class AutoShelves:
    def __init__(self, shelves, cache_path, refresh_seconds, detector_model, segmenter_model,
                 device="cpu", live=False, shelf_python=None):
        self.shelves = shelves
        self.cache_path = cache_path
        self.refresh_seconds = refresh_seconds
        self.detector_model = detector_model
        self.segmenter_model = segmenter_model
        self.device = device
        self.shelf_python = shelf_python
        self.detector = None
        self.executor = ThreadPoolExecutor(max_workers=1) if live else None
        self.stop_scans = Event()
        self.future = None
        self.frame_size = None
        self.generation = 0
        self.samples = []
        self.next_scan = 0.0
        self.next_id = 1

    def observe(self, frame, timestamp):
        """Return whether the active geometry changed on the tracking thread."""
        frame_size = (frame.shape[1], frame.shape[0])
        changed = False
        if self.frame_size != frame_size:
            if self.frame_size is None:
                self._load_cache(frame)
            else:
                changed = bool(self.shelves.zones)
                self.shelves.zones = []
            self.frame_size = self.shelves.frame_size = frame_size
            self.generation += 1
            self.samples.clear()
            self.next_scan = timestamp

        if self.future is not None:
            if not self.future.done():
                return changed
            generation, started, future = self.future_generation, self.future_started, self.future
            self.future = None
            if generation == self.generation:
                changed |= self._apply(future.result(), started)

        if not self.samples and timestamp < self.next_scan:
            return changed
        if self.samples and timestamp < self.samples[-1][0] + SAMPLE_INTERVAL - 1e-6:
            return changed
        self.samples.append((timestamp, frame.copy()))
        if len(self.samples) < SAMPLE_COUNT:
            return changed

        started = self.samples[0][0]
        frames = [image for _, image in self.samples]
        self.samples.clear()
        self.next_scan = started + self.refresh_seconds
        if self.executor is not None:
            self.future_generation, self.future_started = self.generation, started
            self.future = self.executor.submit(self._detect, frames)
            return changed
        return self._apply(self._detect(frames), started) or changed

    def close(self):
        self.stop_scans.set()
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def _detect(self, frames):
        try:
            if self.detector is None:
                self.detector = self._detect_in_worker
            return self.detector(frames), None
        except Exception as exc:
            return [], f"{type(exc).__name__}: {exc}"

    def _apply(self, result, started):
        detections, error = result
        prefix = f"auto_shelves scan_start={started:.2f}s"
        if not detections:
            status = "retaining " + ",".join(zone.shelf_id for zone in self.shelves.zones)
            if not self.shelves.zones:
                status = "Shelf detection pending"
            print(f"{prefix} {error or 'no stable shelf'}; {status}", flush=True)
            return False

        old = self.shelves.zones
        zones_found = [(item.polygon, item.confidence) if isinstance(item, ShelfDetection) else (item, None)
                       for item in detections]
        zones_found.sort(key=lambda item: tuple(polygon_bounds(item[0])[:2]))
        matching = {j: old[i] for i, j in position_matches(
            [polygon_bounds(zone.polygon) for zone in old],
            [polygon_bounds(poly) for poly, _ in zones_found], 0.50,
        )}
        zones = []
        changed = len(zones_found) != len(old)
        for index, (polygon, confidence) in enumerate(zones_found):
            previous = matching.get(index)
            if previous is None:
                zones.append(ShelfZone(f"shelf_{self.next_id}", polygon, confidence))
                self.next_id += 1
                changed = True
            elif same_outline(previous.polygon, polygon, self.frame_size):
                zones.append(ShelfZone(previous.shelf_id, previous.polygon, confidence))
            else:
                zones.append(ShelfZone(previous.shelf_id, polygon, confidence))
                changed = True

        self.shelves.zones = zones
        print(f"{prefix} shelves={','.join(zone.shelf_id for zone in zones)} geometry_changed={changed}", flush=True)
        self._save_cache()
        return changed

    def _detect_in_worker(self, frames):
        env = os.environ.copy()
        paths = bundled_shelf_paths(self.device)
        if self.shelf_python:
            env.pop("PYTHONPATH", None)
        elif paths:
            env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        env.setdefault("OMP_NUM_THREADS", "4")
        with TemporaryDirectory() as handle:
            source, result = Path(handle) / "frames.npy", Path(handle) / "shelves.json"
            np.save(source, np.stack(frames), allow_pickle=False)
            python = self.shelf_python or sys.executable
            if Path(python).is_file():
                python = str(Path(python).resolve())
            models = [str(Path(model).resolve()) if Path(model).exists() else model
                      for model in (self.detector_model, self.segmenter_model)]
            command = [python, "-m", "phase456.grounded_shelves", str(source), str(result),
                       *models, self.device]
            process = subprocess.Popen(command, env=env, cwd=Path(__file__).resolve().parents[1])
            try:
                deadline = time.monotonic() + 180
                while process.poll() is None:
                    if self.stop_scans.wait(0.2):
                        return []
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Shelf scan exceeded 180 seconds")
                if process.returncode:
                    raise RuntimeError(f"Shelf detector exited with code {process.returncode}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
            return [ShelfDetection(np.asarray(row["polygon"], np.float32), row["confidence"])
                    for row in json.loads(result.read_text(encoding="utf-8"))]

    def _load_cache(self, frame):
        try:
            cached = ShelfZones.load(self.cache_path)
            cached.validate_frame(frame)
            self.next_id = max((int(zone.shelf_id.removeprefix("shelf_")) for zone in cached.zones), default=0) + 1
        except FileNotFoundError:
            return
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"auto_shelves ignoring cache {self.cache_path}: {exc}", flush=True)
            return
        self.shelves.zones = cached.zones
        print(f"auto_shelves loaded {len(cached.zones)} cached zones from {self.cache_path}", flush=True)

    def _save_cache(self):
        data = {"cameras": {"default": {
            "frame_size": self.frame_size,
            "shelves": [{"shelf_id": zone.shelf_id, "polygon": zone.polygon.tolist(),
                         "confidence": zone.confidence}
                        for zone in self.shelves.zones],
        }}}
        try:
            write_result(self.cache_path, data, overwrite=True)
        except OSError as exc:
            print(f"auto_shelves could not save {self.cache_path}: {exc}", flush=True)


def bundled_shelf_paths(device):
    cache = Path(__file__).resolve().parents[1] / ".cache"
    paths = [cache / "shelf-runtime", cache / "shelf-torch"]
    return paths if device == "cpu" and all(path.is_dir() for path in paths) else []
