"""Phase 1 regressions for frame gaps, compatibility rows and safe output."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.inspect_raw_data import inspect, load_capture
from scripts.p1_create_raw_keypoints import extract_to_directory, timeline


class ExtractionTest(unittest.TestCase):
    def test_gap_survives_both_exports(self):
        video = Path("sample.mp4")
        frame = np.zeros((8, 10, 3), dtype=np.uint8)
        point = SimpleNamespace(x=1, y=2, z=3, visibility=0.75)
        seen = SimpleNamespace(pose_world_landmarks=SimpleNamespace(landmark=[point] * 33))
        missing = SimpleNamespace(pose_world_landmarks=None)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            output = Path(tmp) / "sample"
            with (patch("scripts.p1_create_raw_keypoints.cv2.VideoCapture") as open_video,
                  patch("scripts.p1_create_raw_keypoints.mp.solutions.pose.Pose") as pose):
                cap = open_video.return_value
                cap.read.side_effect = [(True, frame)] * 3 + [(False, None)]
                cap.get.side_effect = [25, 3, 0, 40, 70]
                pose.return_value.__enter__.return_value.process.side_effect = [seen, missing, seen]
                summary = extract_to_directory(video, output, "Jumping", "test-only")
                cap.release.assert_called_once()
            self.assertEqual(summary["frames"], 3)
            capture = load_capture(output / "extended.npz")
            np.testing.assert_allclose(capture["timestamps_s"], [0, .04, .07])
            np.testing.assert_array_equal(capture["missing_frames"], [1])
            np.testing.assert_array_equal(capture["xyz"][2, 0], [1, -2, 3])
            self.assertEqual(float(capture["visibility"][0, 0]), .75)
            self.assertEqual(int(capture["width"]), 10)
            self.assertEqual(int(capture["height"]), 8)
            with np.load(output / "teacher" / "sample.npz", allow_pickle=False) as archive:
                self.assertEqual(archive.files, ["data"])
                rows = archive["data"]
            self.assertEqual(rows.shape, (99, 6))
            np.testing.assert_array_equal(rows[:, 0], np.repeat([0, 1, 2], 33))
            np.testing.assert_array_equal(rows[:, 1], np.tile(np.arange(33), 3))
            np.testing.assert_allclose(rows[:, 2:5].reshape(3, 33, 3), capture["xyz"])
            self.assertTrue((rows[33:66, 5] == 0).all())
            report = inspect(output / "extended.npz", .5, 5)
            self.assertEqual(report["missing_frame_indices"], [1])
            self.assertAlmostEqual(report["missing_keypoint_rate"], 1/3)
            self.assertEqual(report["reliable_adjacent_joint_pairs"], 0)
            with self.assertRaises(FileExistsError):
                extract_to_directory(video, output, "Jumping", "test-only")

    def test_clock_fallback_and_invalid_metadata(self):
        timestamps, method = timeline([0, 0, 0], 25)
        np.testing.assert_allclose(timestamps, [0, .04, .08])
        self.assertEqual(method, "frame_index_over_fps")
        with self.assertRaises(ValueError):
            timeline([0, 0, 0], float("nan"))


if __name__ == "__main__":
    unittest.main()
