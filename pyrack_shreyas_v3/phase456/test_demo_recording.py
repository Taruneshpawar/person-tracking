import csv
import io
import os
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from demo import phase456_demo as demo


class Capture:
    def __init__(self, frames=60, failure=None, fps=25):
        self.frames, self.failure, self.fps = frames, failure, fps
        self.reads = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return self.fps

    def read(self):
        if self.reads == self.frames:
            if self.failure == "interrupt":
                raise KeyboardInterrupt
            if self.failure == "exception":
                raise RuntimeError("test source exception")
            return False, None
        self.reads += 1
        if self.failure == "signal" and self.reads == 3:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return True, np.zeros((120, 160, 3), np.uint8)

    def release(self):
        self.released = True


class RecordingTests(unittest.TestCase):
    def run_session(self, options=(), capture=None, display=False, real_writer=False, open_ok=True):
        capture = capture or Capture()
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            os.chdir(temp)
            try:
                output = io.StringIO()
                argv = ["demo", "--source", "1", "--demo-shelf-half", "left", *options]
                if not display:
                    argv.append("--no-display")
                error = None
                real_capture = cv2.VideoCapture
                real_video_writer = cv2.VideoWriter
                writer_spies = []

                def capture_factory(source):
                    return capture if source in (1, "example.mp4") else real_capture(source)

                def writer_factory(*args):
                    spy = MagicMock(wraps=real_video_writer(*args)) if open_ok else MagicMock()
                    if not open_ok:
                        spy.isOpened.return_value = False
                    writer_spies.append(spy)
                    if len(writer_spies) == 1:
                        writer.return_value = spy
                    return spy

                with ExitStack() as stack:
                    stack.enter_context(patch("sys.argv", argv))
                    stack.enter_context(redirect_stdout(output))
                    stack.enter_context(patch.object(demo.cv2, "VideoCapture", side_effect=capture_factory))
                    stack.enter_context(patch.object(demo.time, "monotonic", side_effect=lambda: capture.reads * 0.2))
                    estimator = stack.enter_context(patch.object(demo, "RTMPoseEstimator"))
                    estimator.return_value.infer.return_value = []
                    shown = stack.enter_context(patch.object(demo.cv2, "imshow"))
                    stack.enter_context(patch.object(demo.cv2, "waitKey", return_value=ord("q")))
                    stack.enter_context(patch.object(demo.cv2, "destroyAllWindows"))
                    writer = stack.enter_context(patch.object(demo.cv2, "VideoWriter", side_effect=writer_factory))
                    try:
                        demo.main()
                    except RuntimeError as exc:
                        error = str(exc)
                logs = list(Path("outputs/phase456").glob("*.csv"))
                self.assertEqual(len(logs), 1)
                with logs[0].open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                decoded = []
                if real_writer:
                    videos = list(Path("outputs/phase456").glob("*.mp4"))
                    self.assertEqual(len(videos), 1)
                    self.assertEqual(logs[0].stem, videos[0].stem)
                    reader = cv2.VideoCapture(str(videos[0]))
                    try:
                        self.assertTrue(reader.isOpened())
                        while True:
                            ok, frame = reader.read()
                            if not ok:
                                break
                            decoded.append(frame)
                    finally:
                        reader.release()
                self.assertTrue(capture.released)
                return rows, writer, shown, output.getvalue(), decoded, error
            finally:
                os.chdir(original_cwd)

    def test_unlimited_exceeds_45(self):
        rows, writer, _, output, _, error = self.run_session()
        self.assertIsNone(error)
        self.assertEqual(len(rows), 60)
        self.assertEqual(writer.return_value.write.call_count, 60)
        self.assertIn("camera read failed", output)
        writer.return_value.release.assert_called_once()

    def test_explicit_45(self):
        cap = Capture()
        rows, writer, _, output, _, _ = self.run_session(["--max-frames", "45"], cap)
        self.assertEqual(len(rows), 45)
        self.assertEqual(cap.reads, 45)
        self.assertEqual(writer.return_value.write.call_count, 45)
        writer.return_value.release.assert_called_once()
        self.assertIn("explicit --max-frames 45", output)

    def test_q_records_same_displayed_annotation(self):
        rows, writer, shown, _, _, _ = self.run_session(display=True)
        self.assertEqual(len(rows), 1)
        recorded = writer.return_value.write.call_args.args[0]
        self.assertIs(recorded, shown.call_args.args[1])
        self.assertGreater(recorded.shape[0], 120)  # Includes Phase 5/6 panel.
        self.assertTrue(np.any(recorded[:120, 80]))  # Shelf divider.
        self.assertTrue(np.any(recorded[120:]))  # Rendered diagnostic text.
        self.assertEqual(writer.call_args.args[3], (recorded.shape[1], recorded.shape[0]))
        writer.return_value.release.assert_called_once()

    def test_ctrl_c_release_and_csv(self):
        rows, writer, _, output, _, _ = self.run_session(capture=Capture(3, "interrupt"))
        self.assertEqual(len(rows), 3)
        self.assertEqual(writer.return_value.write.call_count, 3)
        self.assertTrue(all(r["left_waist_distance"] == "" for r in rows))
        writer.return_value.release.assert_called_once()
        self.assertIn("Ctrl+C", output)

    def test_signal_release(self):
        rows, writer, _, _, _, _ = self.run_session(capture=Capture(60, "signal"))
        self.assertEqual(len(rows), 3)
        writer.return_value.release.assert_called_once()

    def test_recorded_video_eof_release(self):
        rows, writer, _, output, _, _ = self.run_session(["--source", "example.mp4"], Capture(4))
        self.assertEqual(len(rows), 4)
        writer.return_value.release.assert_called_once()
        self.assertIn("video ended", output)

    def test_exception_release(self):
        rows, writer, _, _, _, error = self.run_session(capture=Capture(3, "exception"))
        self.assertEqual(error, "test source exception")
        self.assertEqual(len(rows), 3)
        writer.return_value.release.assert_called_once()

    def test_fps_fallback(self):
        for fps in (0, float("nan"), float("inf"), 1000, 0.1):
            with self.subTest(fps=fps):
                _, writer, _, _, _, _ = self.run_session(capture=Capture(1, fps=fps))
                self.assertEqual(writer.call_args.args[2], 30.0)

    def test_input_fps_preserved(self):
        _, writer, _, _, _, _ = self.run_session(capture=Capture(1, fps=29.97))
        self.assertEqual(writer.call_args.args[2], 29.97)

    def test_effective_fps_not_camera_fps(self):
        rows, writer, _, _, _, error = self.run_session(capture=Capture(60, fps=30))
        self.assertIsNone(error)
        elapsed = float(rows[-1]["timestamp"]) - float(rows[0]["timestamp"])
        self.assertAlmostEqual(writer.call_args.args[2], len(rows) / elapsed)
        self.assertLess(writer.call_args.args[2], 6)

    def test_no_save_video(self):
        rows, writer, _, _, _, _ = self.run_session(["--no-save-video"], Capture(2))
        self.assertEqual(len(rows), 2)
        writer.assert_not_called()

    def test_no_frames_no_writer(self):
        rows, writer, _, _, _, _ = self.run_session(capture=Capture(0))
        self.assertFalse(rows)
        writer.assert_not_called()

    def test_writer_open_failure_is_reported_and_cleaned_up(self):
        _, writer, _, _, _, error = self.run_session(capture=Capture(1), open_ok=False)
        self.assertIn("Could not open VideoWriter", error)
        writer.return_value.release.assert_called_once()

    def test_partial_mp4_playable_after_interrupt(self):
        rows, _, _, output, frames, error = self.run_session(capture=Capture(3, "interrupt"), real_writer=True)
        self.assertIsNone(error)
        self.assertEqual(len(frames), len(rows))
        self.assertEqual(len(frames), 3)
        self.assertGreater(frames[0].shape[0], 120)
        self.assertIn("Recording annotated video to:", output)
        self.assertIn("Annotated video saved to:", output)


if __name__ == "__main__":
    unittest.main()
