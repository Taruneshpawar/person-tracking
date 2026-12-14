"""Deterministic rule tests use synthetic joints, not training data."""
import ast
from pathlib import Path
import sys
import unittest
import numpy as np
from . import Config, Phase456Pipeline
from .shelf_zones import ShelfZones, ShelfZone


def points(right=(300, 300), left=(100, 300)):
    p = np.tile([200, 200, 0.95], (17, 1)).astype(np.float32)
    p[:5, :2] = (200, 100)
    p[5, :2], p[6, :2] = (180, 180), (220, 180)
    p[11, :2], p[12, :2] = (180, 280), (220, 280)
    p[9, :2], p[10, :2] = left, right
    return p


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Phase456Pipeline(shelves=ShelfZones([
            ShelfZone("A", np.array([[320, 180], [400, 180], [400, 310], [320, 310]], np.float32))]))
        self.i = 0

    def step(self, right=(300, 300), left=(100, 300), person=0, invalid=False, missing=False, dt=0.1):
        self.i += 1
        timestamp = self.i * dt
        p = points(right, left)
        if invalid:
            p[:, 2] = 0
        if missing:
            p[10] = (0, 0, 0)
        pose = self.pipeline.phase4.from_keypoints(p, person, np.array([100, 80, 410, 400]), self.i, timestamp)
        return self.pipeline.process_pose(pose)

    def exit_shelf(self):
        for _ in range(3):
            r = self.step((350, 260))
        self.assertEqual(r.trigger.states["right"], "HAND_IN_SHELF")
        for _ in range(3):
            r = self.step((310, 260))
        self.assertEqual(r.trigger.states["right"], "HAND_EXITED_SHELF")
        return r

    def trigger_path(self):
        self.exit_shelf()
        self.step((285, 265))
        self.step((260, 270))
        results = [self.step((220, 275)) for _ in range(7)]
        return results

    def test_valid_pose(self):
        r = self.step()
        self.assertTrue(r.pose.pose_valid)
        self.assertEqual(r.pose.keypoints.shape, (17, 3))
        self.assertEqual(r.pose.valid_joint_count, 17)
        self.assertAlmostEqual(r.movement.body_scale, 100)
        self.assertEqual(r.movement.waist_center, (200, 280))

    def test_invalid_pose(self):
        r = self.step(invalid=True)
        self.assertFalse(r.trigger.trigger)
        self.assertFalse(r.movement.events)
        self.assertTrue(np.isnan(r.movement.wrists["right"].waist_distance))

    def test_missing_wrist(self):
        self.exit_shelf()
        r = self.step(missing=True)
        self.assertTrue(r.pose.pose_valid)
        self.assertTrue(np.isnan(r.movement.wrists["right"].waist_distance))
        self.assertEqual(r.trigger.states["right"], "IDLE")
        self.assertFalse([e for e in r.movement.events if e.wrist == "right"])

    def test_waist_without_shelf(self):
        results = [self.step((205, 280)) for _ in range(20)]
        self.assertFalse(results[0].trigger.trigger)
        self.assertFalse(results[-1].trigger.trigger)
        self.assertEqual(results[-1].trigger.states["right"], "IDLE")

    def test_head_after_shelf(self):
        self.exit_shelf()
        self.step((270, 170))
        results = [self.step((200, 100)) for _ in range(15)]
        self.assertFalse(results[-1].trigger.trigger)
        self.assertEqual(results[-1].trigger.states["right"], "IDLE")

    def test_debounce(self):
        r = self.step((350, 260))
        self.assertFalse(any(e.name.endswith("ENTERED_SHELF") for e in r.movement.events))
        self.step((300, 260))
        self.assertEqual(self.step((300, 260)).trigger.states["right"], "IDLE")
        for _ in range(3):
            r = self.step((350, 260))
        event = next(e for e in r.movement.events if e.name.endswith("ENTERED_SHELF"))
        self.assertEqual((event.person_id, event.wrist, event.shelf_id), (0, "right", "A"))
        self.step((310, 260))
        self.assertEqual(self.step((310, 260)).trigger.states["right"], "HAND_IN_SHELF")
        r = self.step((310, 260))
        self.assertTrue(any(e.name.endswith("EXITED_SHELF") for e in r.movement.events))

    def test_positive_and_cooldown(self):
        results = self.trigger_path()
        self.assertEqual(sum(r.trigger.trigger for r in results), 1)
        event = next(r.trigger for r in results if r.trigger.trigger)
        self.assertEqual(event.wrists_triggered, ["right"])
        self.assertEqual(event.evidence_score, 1.0)
        self.assertEqual(event.score_type, "rule_based")
        self.assertTrue(event.reasons)

    def test_timeout(self):
        self.exit_shelf()
        for _ in range(45):
            r = self.step((310, 260))
        self.assertEqual(r.trigger.states["right"], "IDLE")

    def test_independent_wrists(self):
        self.exit_shelf()
        for _ in range(10):
            r = self.step((310, 260), (200, 280))
        self.assertFalse(r.trigger.trigger)
        self.assertEqual(r.trigger.wrists_triggered, [])
        self.assertEqual(r.trigger.states["left"], "IDLE")

    def test_independent_people(self):
        self.exit_shelf()
        for _ in range(10):
            r = self.step((200, 280), person=99)
        self.assertFalse(r.trigger.trigger)
        self.assertFalse(self.pipeline.states[0].condition_evidence["right"])
        self.assertEqual(r.trigger.states["right"], "IDLE")
        self.assertIsNot(self.pipeline.states[0], self.pipeline.states[99])

    def test_pose_loss_resets(self):
        self.exit_shelf()
        self.step(invalid=True)
        for _ in range(4):
            self.assertFalse(self.step((200, 280)).trigger.trigger)
        self.assertFalse(self.step((200, 280)).trigger.trigger)

    def test_long_gap_resets(self):
        self.exit_shelf()
        self.i += 20
        self.assertEqual(self.step((200, 280)).trigger.states["right"], "IDLE")

    def test_shelf_return_independently_triggers(self):
        self.exit_shelf()
        self.step((285, 265))
        self.step((260, 270))
        for _ in range(10):
            r = self.step((350, 260))
        self.assertFalse(r.trigger.trigger)
        self.assertEqual(r.trigger.states["right"], "HAND_IN_SHELF")

    def test_proximity_must_persist(self):
        self.exit_shelf()
        self.step((285, 265))
        self.step((260, 270))
        self.assertFalse(self.step((220, 275)).trigger.trigger)
        self.assertFalse(self.step((310, 300)).trigger.trigger)

    def test_non_monotonic_time(self):
        self.step()
        self.i = 0
        with self.assertRaises(ValueError):
            self.step()

    def test_expire(self):
        self.step()
        self.pipeline.expire(100)
        self.assertFalse(self.pipeline.states)

    def test_missing_hips_unavailable(self):
        p = points()
        p[11:13, 2] = 0
        pose = self.pipeline.phase4.from_keypoints(p, 0, None, 1, 0.1)
        r = self.pipeline.process_pose(pose)
        self.assertTrue(np.isnan(r.movement.wrists["right"].waist_distance))
        self.assertFalse(r.trigger.trigger)

    def test_resolution_guard(self):
        shelves = ShelfZones.load(Path(__file__).with_name("shelves.example.json"))
        with self.assertRaises(ValueError):
            shelves.validate_frame(np.zeros((100, 100, 3), np.uint8))

    def test_missing_shoulders_cannot_progress(self):
        self.exit_shelf()
        p = points((220, 275))
        p[5:7, 2] = 0
        pose = self.pipeline.phase4.from_keypoints(p, 0, None, 7, 0.7)
        r = self.pipeline.process_pose(pose)
        self.assertEqual(r.trigger.states["right"], "IDLE")
        self.assertTrue(np.isnan(r.movement.wrists["right"].velocity))
        self.assertFalse(r.trigger.trigger)

    def test_left_positive(self):
        for _ in range(3):
            self.step(left=(350, 260))
        for _ in range(3):
            self.step(left=(310, 260))
        self.step(left=(285, 265))
        self.step(left=(260, 270))
        results = [self.step(left=(220, 275)) for _ in range(7)]
        hits = [r.trigger for r in results if r.trigger.trigger]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].wrists_triggered, ["left"])

    def test_config_validation(self):
        for kwargs in ({"persistence_frames": 0}, {"state_timeout": float("nan")},
                       {"min_valid_joints": 18}, {"shelf_debounce_frames": 1.2}):
            with self.assertRaises(ValueError):
                Config(**kwargs)

    def test_no_anomaly_imports(self):
        for path in list(Path(__file__).parent.glob("*.py")) + [Path("demo/phase456_demo.py")]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith("anomaly"), str(path))
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(n.name.startswith("anomaly") for n in node.names), str(path))
        self.assertNotIn("anomaly.inference", sys.modules)


if __name__ == "__main__":
    unittest.main()
