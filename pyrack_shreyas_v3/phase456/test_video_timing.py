import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from phase456.video_recording import TimedVideoRecorder


class VideoTimingTests(unittest.TestCase):
    def verify_video(self, path, expected_count, expected_duration):
        cap = cv2.VideoCapture(str(path))
        try:
            self.assertTrue(cap.isOpened())
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = 0
            while cap.read()[0]:
                count += 1
            self.assertEqual(count, expected_count)
            self.assertAlmostEqual(count / fps, expected_duration, delta=0.1)
            return fps
        finally:
            cap.release()

    def test_physical_run_duration_regression(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "physical_timing")
            for index in range(276):
                frame = np.zeros((120, 160, 3), np.uint8)
                cv2.putText(frame, str(index), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)
                recorder.write(frame, 100 + index * 52.844 / 275)
            recorder.close()
            fps = self.verify_video(recorder.paths[0], 276, 52.844)
            self.assertAlmostEqual(fps, 5.2229, delta=0.01)
            self.assertFalse(list(Path(temp).glob("*.capture.avi")))
            self.assertEqual(len(Path(temp, "physical_timing.timestamps.jsonl").read_text().splitlines()), 276)

    def test_irregular_processed_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "jitter")
            timestamps = [1, 1.1, 1.5, 1.9, 2.6, 3.1]
            for timestamp in timestamps:
                recorder.write(np.zeros((120, 160, 3), np.uint8), timestamp)
            recorder.close()
            self.verify_video(recorder.paths[0], len(timestamps), 2.1)
            report = json.loads(Path(temp, "jitter.video_timing.json").read_text())
            self.assertAlmostEqual(report["segments"][0]["measured_seconds"], 2.1)
            self.assertFalse(report["errors"])

    def test_resolution_changes_finalize_both_parts(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "resize")
            for index in range(6):
                size = (120, 160, 3) if index < 3 else (160, 240, 3)
                recorder.write(np.zeros(size, np.uint8), index * 0.2)
            recorder.close()
            self.assertEqual(len(recorder.paths), 2)
            for path in recorder.paths:
                self.verify_video(path, 3, 0.4)

    def test_empty_and_repeated_close(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "empty")
            recorder.close()
            recorder.close()
            self.assertFalse(list(Path(temp).iterdir()))

    def test_non_monotonic_rejected_without_losing_recording(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "timestamps")
            frame = np.zeros((120, 160, 3), np.uint8)
            recorder.write(frame, 1)
            with self.assertRaises(ValueError):
                recorder.write(frame, 1)
            recorder.write(frame, 2)
            recorder.close()
            self.verify_video(recorder.paths[0], 2, 1)

    def test_finalization_failure_preserves_spool(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = TimedVideoRecorder(temp, "recoverable")
            recorder.write(np.zeros((120, 160, 3), np.uint8), 1)
            with patch.object(recorder, "_finalize", side_effect=RuntimeError("codec failed")):
                with self.assertRaisesRegex(RuntimeError, "spool retained"):
                    recorder.close()
            self.assertTrue(Path(temp, "recoverable.capture.avi").exists())
            self.assertTrue(Path(temp, "recoverable.timestamps.jsonl").exists())
            self.assertFalse(recorder.paths)


if __name__ == "__main__":
    unittest.main()
