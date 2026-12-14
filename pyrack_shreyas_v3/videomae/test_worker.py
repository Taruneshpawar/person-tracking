from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock

from videomae.event_io import write_result
from videomae.review import ReviewQueue
from videomae.worker import event_loop, read_json


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.queue = ReviewQueue(self.root / "review.sqlite3")
        self.stop = Event()
        self.stop.set()

    def write_event(self, event_id, status):
        path = self.root / f"{event_id}.json"
        write_result(path, {
            "event_id": event_id, "status": status, "camera_id": "aisle", "person_id": 7,
            "created_at_utc": "2026-01-01T00:00:00+00:00", "trigger_timestamp_sec": 4.0,
            "video_path": str(path.with_suffix(".mp4")), "trigger_score": 1.0,
            "trigger_reasons": ["shelf to torso"],
        })
        return path

    def drain(self, scorer, retry_failed=False):
        event_loop(self.root, self.stop, scorer, self.queue, 0.5, 0.0,
                   retry_failed, True, lambda: None)

    def test_incomplete_and_interrupted_clips_are_never_scored(self):
        early = self.write_event("early", "source_ended")
        interrupted = self.write_event("interrupted", "recording")
        scorer = Mock()
        self.drain(scorer)
        scorer.assert_not_called()
        for path in (early, interrupted):
            self.assertEqual(read_json(path.with_suffix(".scoring.json"))["status"], "incomplete")

    def test_retry_reuses_event_id_and_replay_preserves_review_status(self):
        path = self.write_event("candidate", "complete")
        scorer = Mock(side_effect=OSError("decoder unavailable"))
        self.drain(scorer)
        self.assertEqual(scorer.call_count, 2)
        self.assertEqual(read_json(path.with_suffix(".scoring.json"))["status"], "failed")
        scorer.side_effect = None
        scorer.return_value = {"concealment_probability": 0.76}
        self.drain(scorer)
        self.assertEqual(scorer.call_count, 2)
        self.drain(scorer, retry_failed=True)
        self.assertEqual(scorer.call_count, 3)
        self.assertTrue(self.queue.update("candidate", "acknowledged"))
        path.with_suffix(".scoring.json").unlink()
        self.drain(scorer)
        self.assertEqual(scorer.call_count, 3)
        self.assertEqual(read_json(path.with_suffix(".fusion.json"))["decision"], "human_review")
        self.assertEqual([(r["event_id"], r["review_status"]) for r in self.queue.list()],
                         [("candidate", "acknowledged")])
