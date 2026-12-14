import csv
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from demo import phase456_demo as demo


class FakeCapture:
    def __init__(self, mode):
        self.mode = mode
        self.reads = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 25

    def read(self):
        self.reads += 1
        if self.reads == 2 and self.mode == "interrupt":
            raise KeyboardInterrupt
        if self.reads == 2 and self.mode == "signal":
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        if self.reads > 2:
            return False, None
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


class DemoTests(unittest.TestCase):
    def run_exit(self, mode, display=False):
        cap = FakeCapture(mode)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "log.csv"
            args = ["demo", "--source", "recorded.mp4", "--log-csv", str(path), "--no-save-video"]
            if mode == "max":
                args += ["--max-frames", "1"]
            if not display:
                args += ["--no-display"]
            with patch("sys.argv", args), patch.object(demo.cv2, "VideoCapture", return_value=cap), \
                 patch.object(demo, "RTMPoseEstimator") as estimator, \
                 patch.object(demo.cv2, "imshow"), patch.object(demo.cv2, "waitKey", return_value=ord("q")), \
                 patch.object(demo.cv2, "destroyAllWindows") as destroy:
                estimator.return_value.infer.return_value = []
                demo.main()
                if display:
                    destroy.assert_called_once()
            self.assertTrue(cap.released)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertGreaterEqual(len(rows), 1)
            self.assertTrue(all(row["right_waist_distance"] == "" for row in rows))
            self.assertTrue(all(row["trigger"] == "False" for row in rows))
            # Opening for append verifies the previous handle was closed.
            with path.open("a"):
                pass
            return len(rows)

    def test_max_frames(self):
        self.assertEqual(self.run_exit("max"), 1)

    def test_eof(self):
        self.assertEqual(self.run_exit("eof"), 2)

    def test_ctrl_c_exception(self):
        self.assertEqual(self.run_exit("interrupt"), 1)

    def test_ctrl_c_signal(self):
        self.assertEqual(self.run_exit("signal"), 2)

    def test_q(self):
        self.assertEqual(self.run_exit("q", True), 1)


if __name__ == "__main__":
    unittest.main()
