from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from .auto_shelves import AutoShelves
from .grounded_shelves import mask_outline, stable_boxes
from .pipeline import Phase456Pipeline
from .person_state import PersonState
from .shelf_zones import ShelfZones


class AutoShelfTests(unittest.TestCase):
    def test_agreement_requires_distinct_frames(self):
        left = np.array([5, 5, 40, 55])
        right = np.array([50, 5, 95, 60])
        tracks = stable_boxes([[left, left + 1, right], [left + 2], [left - 1, right], []])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(set(tracks[0].detections), {0, 1, 2})

    def test_tilted_outline_preserves_aisle(self):
        mask = np.zeros((100, 160), np.uint8)
        corners = np.array([[10, 10], [80, 25], [82, 55], [10, 90]], np.int32)
        cv2.fillPoly(mask, [corners], 1)
        polygon = mask_outline(mask)
        self.assertEqual(len(polygon), 4)
        self.assertEqual(cv2.pointPolygonTest(polygon, (70.0, 45.0), False), 1)
        self.assertEqual(cv2.pointPolygonTest(polygon, (70.0, 75.0), False), -1)

    def test_scan_cache_refresh_and_failed_refresh(self):
        frame = np.zeros((100, 160, 3), np.uint8)
        shelf = np.array([[5, 5], [80, 5], [80, 60], [5, 60]], np.float32)
        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "cache.json"
            zones = ShelfZones()
            auto = AutoShelves(zones, cache_path, 4, "detector", "segmenter")
            auto.detector = Mock(side_effect=[[shelf], [shelf + 8], []])
            changes = [t for t in range(12) if auto.observe(frame, t)]
            self.assertEqual(changes, [3, 7])
            self.assertEqual(auto.detector.call_count, 3)
            self.assertTrue(all(len(call.args[0]) == 4 for call in auto.detector.call_args_list))
            self.assertEqual(zones.containing((40, 40)), "shelf_1")
            np.testing.assert_array_equal(zones.zones[0].polygon, shelf + 8)
            restarted = AutoShelves(ShelfZones(), cache_path, 4, "detector", "segmenter")
            restarted.observe(frame, 0)
            self.assertEqual(restarted.shelves.containing((40, 40)), "shelf_1")

    def test_failed_first_scan_stays_pending(self):
        frame = np.zeros((100, 160, 3), np.uint8)
        with TemporaryDirectory() as directory:
            zones = ShelfZones()
            auto = AutoShelves(zones, Path(directory) / "cache.json", 4, "detector", "segmenter")
            auto.detector = Mock(side_effect=RuntimeError("model unavailable"))
            for t in range(4):
                self.assertFalse(auto.observe(frame, t))
            self.assertFalse(zones.zones)
            self.assertFalse(auto.cache_path.exists())

    def test_refresh_resets_shelf_trajectory_without_losing_person(self):
        pipeline = Phase456Pipeline()
        state = pipeline.states[1] = PersonState(30)
        state.last_timestamp = 7
        wrist = state.wrists["left"]
        wrist.shelf.current = wrist.source_shelf = "shelf_1"
        wrist.stage = "HAND_IN_SHELF"
        pipeline.reset_shelf_evidence()
        self.assertIs(pipeline.states[1], state)
        self.assertEqual(state.last_timestamp, 7)
        self.assertIsNone(wrist.shelf.current)
        self.assertIsNone(wrist.source_shelf)
        self.assertEqual(wrist.stage, "IDLE")
