import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from phase456.event_recorder import EventRecorder


class EventRecorderTests(unittest.TestCase):
    def frame(self, value):
        return np.full((32, 48, 3), value, np.uint8)

    def test_writes_five_before_and_after_trigger_window(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            recorder = EventRecorder(temp, "camera 01", fps=10, pre_seconds=0.5, post_seconds=0.5)
            event_id = None
            for index in range(11):
                timestamp = index / 10
                recorder.observe_frame(self.frame(index), timestamp)
                if index == 5:
                    event_id = recorder.start_event(person_id=17, timestamp=timestamp,
                                                    trigger_score=1, trigger_reasons=["strict sequence"],
                                                    source="test.mp4")
            recorder.close()
            self.assertIsNotNone(event_id)
            metadata_path = next(Path(temp).rglob("*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["event_id"], event_id)
            self.assertEqual(metadata["person_id"], 17)
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["clip_start_timestamp_sec"], 0.0)
            self.assertEqual(metadata["clip_end_timestamp_sec"], 1.0)
            self.assertEqual(metadata["frame_count"], 11)
            clip = cv2.VideoCapture(str(metadata_path.with_suffix(".mp4")))
            self.assertTrue(clip.isOpened())
            self.assertEqual(int(clip.get(cv2.CAP_PROP_FRAME_COUNT)), 11)
            clip.release()

    def test_deduplicates_same_person_and_marks_truncated_clip(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            recorder = EventRecorder(temp, "camera", fps=10, pre_seconds=0.5, post_seconds=0.5)
            recorder.observe_frame(self.frame(0), 0.0)
            event_id = recorder.start_event(person_id=1, timestamp=0.0, trigger_score=1,
                                            trigger_reasons=["sequence"], source="test.mp4")
            self.assertIsNone(recorder.start_event(person_id=1, timestamp=0.0, trigger_score=1,
                                                   trigger_reasons=["duplicate"], source="test.mp4"))
            recorder.observe_frame(self.frame(1), 0.1)
            recorder.close("source_ended")
            metadata = json.loads(next(Path(temp).rglob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["event_id"], event_id)
            self.assertEqual(metadata["status"], "source_ended")
            self.assertEqual(metadata["frame_count"], 2)


if __name__ == "__main__":
    unittest.main()
