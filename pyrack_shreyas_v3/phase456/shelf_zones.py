from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass
class ShelfZone:
    shelf_id: str
    polygon: np.ndarray
    confidence: float | None = None


class ShelfZones:
    def __init__(self, zones=(), frame_size=None):
        self.zones = list(zones)
        self.frame_size = frame_size

    @classmethod
    def load(cls, path, camera="default"):
        data = json.loads(Path(path).read_text(encoding="utf-8"))["cameras"][camera]
        size = data["frame_size"]
        if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
            raise ValueError("frame_size must be positive [width, height]")
        zones, seen = [], set()
        for item in data["shelves"]:
            name = item["shelf_id"]
            poly = np.asarray(item["polygon"], dtype=np.float32)
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("Shelf IDs must be unique nonempty strings")
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
                raise ValueError("Shelf polygon requires at least 3 finite xy vertices")
            if (poly < 0).any() or (poly[:, 0] > size[0]).any() or (poly[:, 1] > size[1]).any():
                raise ValueError("Polygon lies outside configured frame_size")
            if abs(cv2.contourArea(poly)) < 1:
                raise ValueError("Shelf polygon has zero area")
            confidence = item.get("confidence")
            if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
                raise ValueError("Shelf detector confidence must be between zero and one")
            zones.append(ShelfZone(name, poly, confidence))
            seen.add(name)
        return cls(zones, tuple(size))

    def validate_frame(self, frame):
        if self.frame_size and (frame.shape[1], frame.shape[0]) != self.frame_size:
            raise ValueError(f"Shelf config requires {self.frame_size}; frame is {(frame.shape[1], frame.shape[0])}. Recalibrate polygons.")

    def containing(self, xy):
        for zone in self.zones:
            if cv2.pointPolygonTest(zone.polygon, tuple(map(float, xy)), False) >= 0:
                return zone.shelf_id
        return None

    def update(self, state, xy, timestamp, debounce):
        observed = self.containing(xy)
        events = []
        if observed != state.current:
            if observed != state.candidate:
                state.candidate, state.candidate_frames = observed, 0
            state.candidate_frames += 1
            if state.candidate_frames >= debounce:
                if state.current is not None:
                    events.append(("EXITED_SHELF", state.current))
                state.current = observed
                state.entered_at = timestamp if observed else None
                state.dwell_frames = 0
                state.last_interaction = timestamp
                if observed is not None:
                    events.append(("ENTERED_SHELF", observed))
                state.candidate_frames = 0
        else:
            state.candidate, state.candidate_frames = observed, 0
        stable = observed == state.current and state.candidate_frames == 0
        if state.current is not None and stable:
            state.dwell_frames += 1
            state.last_interaction = timestamp
        return observed, stable, events
