"""Regression tests for the strict shelf-to-body trigger policy."""
import unittest

import numpy as np

from phase456 import Phase456Pipeline
from phase456.shelf_zones import ShelfZone, ShelfZones
from phase456.test_pipeline import points


class StrictTrajectoryTriggerTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Phase456Pipeline(shelves=ShelfZones([
            ShelfZone("A", np.array([[320, 180], [400, 180], [400, 310], [320, 310]], np.float32))]))
        self.frame = 0

    def step(self, right=(300, 300), left=(100, 300)):
        self.frame += 1
        pose = self.pipeline.phase4.from_keypoints(
            points(right, left), 0, None, self.frame, self.frame * 0.1)
        return self.pipeline.process_pose(pose)

    def exit_shelf(self):
        for _ in range(3):
            self.step((350, 260))
        for _ in range(3):
            result = self.step((310, 260))
        self.assertEqual(result.trigger.states["right"], "HAND_EXITED_SHELF")

    def test_body_proximity_without_shelf_never_triggers(self):
        for wrist in ((200, 280), (200, 200), (200, 100)):
            with self.subTest(wrist=wrist):
                self.setUp()
                for _ in range(20):
                    result = self.step(wrist)
                self.assertFalse(result.trigger.trigger)
                self.assertEqual(result.trigger.states["right"], "IDLE")

    def test_stable_hand_in_shelf_never_triggers(self):
        for _ in range(20):
            result = self.step((350, 260))
        self.assertFalse(result.trigger.trigger)
        self.assertEqual(result.trigger.states["right"], "HAND_IN_SHELF")

    def test_head_motion_cancels_an_incomplete_trajectory(self):
        self.exit_shelf()
        for _ in range(10):
            result = self.step((200, 100))
        self.assertFalse(result.trigger.trigger)
        self.assertEqual(result.trigger.states["right"], "IDLE")

    def test_shelf_exit_approach_and_sustained_waist_proximity_triggers(self):
        self.exit_shelf()
        self.step((285, 265))
        self.step((260, 270))
        results = [self.step((220, 275)) for _ in range(7)]
        triggered = [result for result in results if result.trigger.trigger]
        self.assertEqual(len(triggered), 1)
        self.assertEqual(triggered[0].trigger.wrists_triggered, ["right"])
        self.assertIn("A -> waist", triggered[0].trigger.reasons[0])


if __name__ == "__main__":
    unittest.main()
