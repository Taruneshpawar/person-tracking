"""Tests for VideoMAE result destination routing."""
from pathlib import Path
import unittest

from videomae.inference import manifest_result_path


class ManifestResultPathTests(unittest.TestCase):
    def test_routes_concealment_prediction(self):
        path = manifest_result_path("outputs/videomae_output", "input/clip.mp4", "concealment")
        self.assertEqual(path, Path("outputs/videomae_output/concealment/clip.videomae.json"))

    def test_routes_normal_prediction(self):
        path = manifest_result_path("outputs/videomae_output", "input/clip.mp4", "normal")
        self.assertEqual(path, Path("outputs/videomae_output/non-concealment/clip.videomae.json"))

    def test_rejects_unknown_prediction(self):
        with self.assertRaisesRegex(ValueError, "Unsupported VideoMAE prediction"):
            manifest_result_path("outputs/videomae_output", "input/clip.mp4", "unknown")


if __name__ == "__main__":
    unittest.main()
