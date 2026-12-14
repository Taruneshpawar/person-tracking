import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from demo import phase456_demo as demo
from phase456 import Phase456Pipeline
from phase456.shelf_zones import ShelfZones
from phase456.test_demo import FakeCapture
from phase456.test_pipeline import points
from pose_anomaly_poc.rtmpose_infer import PoseDetection


class DemoShelfTests(unittest.TestCase):
    def test_polygon_coordinates_and_resolutions(self):
        for width, height in ((640, 480), (1920, 1080), (1080, 1920), (641, 479)):
            expected = {
                "left": [[0, 0], [width / 2, 0], [width / 2, height], [0, height]],
                "right": [[width / 2, 0], [width, 0], [width, height], [width / 2, height]],
                "top": [[0, 0], [width, 0], [width, height / 2], [0, height / 2]],
                "bottom": [[0, height / 2], [width, height / 2], [width, height], [0, height]],
            }
            for half, polygon in expected.items():
                with self.subTest(size=(width, height), half=half):
                    shelves = demo.make_demo_shelf(half, (height, width, 3))
                    self.assertEqual(shelves.frame_size, (width, height))
                    self.assertEqual(shelves.zones[0].shelf_id, "demo_" + half)
                    np.testing.assert_array_equal(shelves.zones[0].polygon, polygon)
                    self.assertAlmostEqual(abs(demo.cv2.contourArea(shelves.zones[0].polygon)), width * height / 2)

    def run_demo(self, options=(), capture=None, detections=None):
        cap = capture or FakeCapture("eof")
        instances = []

        def pipeline(*args, **kwargs):
            instance = Phase456Pipeline(*args, **kwargs)
            instances.append(instance)
            return instance

        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "test.csv"
            argv = ["demo", "--source", "recorded.mp4", "--no-display", "--no-save-video", "--log-csv", str(log), *options]
            output = io.StringIO()
            with patch("sys.argv", argv), patch.object(demo.cv2, "VideoCapture", return_value=cap), \
                 patch.object(demo, "RTMPoseEstimator") as estimator, \
                 patch.object(demo, "Phase456Pipeline", side_effect=pipeline), redirect_stdout(output):
                if detections is None:
                    estimator.return_value.infer.return_value = []
                else:
                    estimator.return_value.infer.side_effect = detections
                demo.main()
            with log.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertTrue(cap.released)
        return instances[0], rows, output.getvalue()

    def test_demo_overrides_shelves_without_loading_json(self):
        with patch.object(ShelfZones, "load", side_effect=AssertionError("JSON must not load")):
            pipeline, rows, output = self.run_demo(
                ["--demo-shelf-half", "left", "--shelves", "does-not-exist.json"])
        self.assertIn("Ignoring --shelves", output)
        self.assertIn("LEFT", output)
        self.assertEqual(pipeline.shelves.zones[0].shelf_id, "demo_left")
        self.assertIs(pipeline.phase5.shelves, pipeline.shelves)
        self.assertEqual(len(rows), 2)

    def test_json_behavior_unchanged(self):
        path = Path(__file__).with_name("shelves.example.json")
        expected = ShelfZones.load(path)
        pipeline, _, output = self.run_demo(["--shelves", str(path)])
        self.assertNotIn("generated demo shelf", output)
        self.assertEqual(pipeline.shelves.frame_size, expected.frame_size)
        self.assertEqual([z.shelf_id for z in pipeline.shelves.zones],
                         [z.shelf_id for z in expected.zones])
        for actual, reference in zip(pipeline.shelves.zones, expected.zones):
            np.testing.assert_array_equal(actual.polygon, reference.polygon)

    def test_default_remains_no_shelves(self):
        pipeline, _, _ = self.run_demo()
        self.assertFalse(pipeline.shelves.zones)
        self.assertIsNone(pipeline.shelves.frame_size)

    def test_existing_pipeline_reaches_phase6_trigger(self):
        positions = [(350, 260)] * 3 + [(310, 260)] * 3 + [(295, 260), (280, 265), (260, 270)] + [(220, 275)] * 7

        class SequenceCapture(FakeCapture):
            def get(self, prop):
                return 10

            def read(self):
                self.reads += 1
                return (True, np.zeros((480, 640, 3), np.uint8)) if self.reads <= len(positions) else (False, None)

        detections = [[PoseDetection(points(right=xy), np.array([100, 80, 410, 400]), 0.95)] for xy in positions]
        pipeline, rows, _ = self.run_demo(["--demo-shelf-half", "right"],
                                         SequenceCapture("eof"), detections)
        self.assertIs(pipeline.phase5.shelves, pipeline.shelves)
        self.assertTrue(any("RIGHT_WRIST_ENTERED_SHELF:demo_right" in r["events"] for r in rows))
        self.assertTrue(any("RIGHT_WRIST_EXITED_SHELF:demo_right" in r["events"] for r in rows))
        self.assertGreater(sum(r["trigger"] == "True" for r in rows), 1)
        self.assertIn("RIGHT_WRIST_NEAR_WAIST", rows[-1]["trigger_reasons"])
        self.assertIn("trajectory_reasons", rows[-1])
        self.assertIn("MOVING_TO_BODY", {r["right_movement_state"] for r in rows})
        self.assertIn("NEAR_WAIST_OR_TORSO", {r["right_movement_state"] for r in rows})

    def test_frame_resolution_change_rebuilds_shelf(self):
        class ResizingCapture(FakeCapture):
            def read(self):
                self.reads += 1
                if self.reads > 2:
                    return False, None
                size = (480, 640, 3) if self.reads == 1 else (720, 1280, 3)
                return True, np.zeros(size, np.uint8)

        pipeline, rows, _ = self.run_demo(["--demo-shelf-half", "bottom"], ResizingCapture("eof"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(pipeline.shelves.frame_size, (1280, 720))
        np.testing.assert_array_equal(pipeline.shelves.zones[0].polygon,
                                      [[0, 360], [1280, 360], [1280, 720], [0, 720]])

    def test_overlay_label_boundary_and_no_geometry_mutation(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for half in ("left", "right", "top", "bottom"):
            with self.subTest(half=half):
                shelves = demo.make_demo_shelf(half, frame.shape)
                polygon = shelves.zones[0].polygon.copy()
                pipeline = Phase456Pipeline(shelves=shelves)
                pose = pipeline.phase4.from_keypoints(None, 0, None, 0, 0.0)
                result = pipeline.process_pose(pose)
                with patch.object(demo.cv2, "putText", wraps=demo.cv2.putText) as text:
                    image = demo.draw(frame, result, shelves, "", half)
                self.assertTrue(any(call.args[1] == "DEMO SHELF: " + half.upper() for call in text.call_args_list))
                if half in ("left", "right"):
                    self.assertTrue(np.all(np.any(image[:480, 320] != 0, axis=1)))
                else:
                    self.assertTrue(np.all(np.any(image[240, :640] != 0, axis=1)))
                np.testing.assert_array_equal(shelves.zones[0].polygon, polygon)


if __name__ == "__main__":
    unittest.main()
