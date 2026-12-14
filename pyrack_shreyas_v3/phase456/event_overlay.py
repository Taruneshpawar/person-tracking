"""Show recording and scoring status independently of visible tracks."""
from collections import OrderedDict
import time

import cv2

from videomae.review import ALERT_LABEL
from videomae.worker import ATTEMPTS, read_json


class EventOverlay:
    def __init__(self):
        self.active = {}
        self.recent = OrderedDict()
        self.last_poll = 0.0

    def recorder_update(self, path, event):
        event_id = event["event_id"]
        if event["status"] in {"recording", "complete"}:
            self.active[event_id] = (path, event)
        else:
            self.active.pop(event_id, None)
            self._finish(event, "Clip incomplete")

    def _finish(self, event, label, score=None):
        self.recent[event["event_id"]] = (event, label, score)
        while len(self.recent) > 4:
            self.recent.popitem(last=False)

    def poll(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_poll < 0.2:
            return
        self.last_poll = now
        for event_id, (path, event) in list(self.active.items()):
            if event["status"] == "recording":
                continue
            try:
                state = read_json(path.with_suffix(".scoring.json"))
            except (FileNotFoundError, PermissionError):
                continue
            if state["status"] == "complete":
                label = ALERT_LABEL if state["decision"] == "human_review" else "Continue monitoring"
                self._finish(event, label, state["videomae_concealment_score"])
                del self.active[event_id]
            elif state["status"] == "failed":
                if state["attempts"] >= ATTEMPTS:
                    self._finish(event, "Scoring failed")
                    del self.active[event_id]
                else:
                    self.active[event_id] = (path, dict(event, retrying=True))

    def draw(self, frame, worker_error=None):
        rows = []
        for _, event in reversed(self.active.values()):
            if event["status"] == "recording":
                label = "Recording candidate"
            elif worker_error:
                label = "Scoring failed (saved for retry)"
            elif event.get("retrying"):
                label = "Scoring (retrying)"
            else:
                label = "Scoring"
            rows.append((event, label, None))
        rows.extend(reversed(self.recent.values()))
        colors = {ALERT_LABEL: (135, 197, 255), "Scoring failed": (96, 133, 255),
                  "Continue monitoring": (166, 229, 156)}
        scale = min(0.65, max(0.34, frame.shape[1] / 1400))
        for i, (event, label, score) in enumerate(rows[:4]):
            prefix = f"Track {event['person_id']} @ {event['trigger_timestamp_sec']:.2f}s | {label}"
            line = f"{prefix} | Pose evidence {event['trigger_score']:.2f}"
            if score is not None:
                line += f" | VideoMAE concealment {score:.3f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (width, height), baseline = cv2.getTextSize(line, font, scale, 1)
            y = frame.shape[0] - (i + 1) * (height + baseline + 12)
            cv2.rectangle(frame, (8, y - height - 6), (min(width + 23, frame.shape[1] - 1), y + baseline + 4),
                          (24, 27, 33), -1)
            cv2.putText(frame, line, (15, y), font, scale, colors.get(label, (235, 239, 246)),
                        1, cv2.LINE_AA)
