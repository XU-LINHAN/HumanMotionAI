"""Behavior checks for Phase 2 missingness, filtering and window selection."""

import unittest

import numpy as np

from scripts.missing_keypoint_recovery import recover_missing, select_training_sequences
from scripts.motion_filters import find_outliers, smooth_motion
from scripts.p1_2_post_processing import process
from scripts.teacher_baseline import height_adjustment


class ProcessingTest(unittest.TestCase):
    def test_height_copies_and_preserves_teacher_nan_behavior(self):
        xyz = np.zeros((2, 33, 3))
        xyz[0, [0, 31, 32], 1] = [-4, -2, -1]
        xyz[1, 31] = np.nan
        result = height_adjustment(xyz)
        np.testing.assert_array_equal(result[0, [0, 31, 32], 1], [0, 0, 1])
        self.assertTrue(np.isnan(result[1, :, 1]).all())
        self.assertEqual(xyz[0, 0, 1], -4)

    def test_timestamp_weighted_repair_skips_long_boundary_and_low_confidence(self):
        time = np.array([0, .04, .09, .13, .16, .20, .24, .28, .32, .36, .40])
        xyz = np.broadcast_to(time[:, None, None], (len(time), 3, 3)).copy()
        xyz[[0, 2, 5, 6, 7, 10], 0] = np.nan
        xyz[2, 1:] = np.nan
        xyz[3, 2] += 10
        confidence = np.ones((len(time), 3))
        confidence[3, 1] = .4
        repaired, mask = recover_missing(xyz, time, confidence, 25, .10)
        self.assertEqual(np.argwhere(mask).tolist(), [[2, 0]])
        np.testing.assert_allclose(repaired[2, 0], .09)
        self.assertTrue(np.isnan(xyz[2, 0]).all())

    def test_single_spike_is_distinguished_from_sustained_fast_motion(self):
        time = np.arange(31) / 30
        xyz = np.zeros((31, 2, 3))
        xyz[15, 0, 0] = .6
        xyz[:, 1, 0] = 4 * time
        flagged = find_outliers(xyz, time, 30)
        self.assertEqual(np.argwhere(flagged).tolist(), [[15, 0]])

    def test_smoothing_keeps_gaps_endpoints_short_segments_and_fast_motion(self):
        time = np.arange(21) / 30
        xyz = np.zeros((21, 2, 3))
        xyz[5, 0, 1] = .02
        xyz[10:18, 0] = np.nan
        xyz[:, 1, 0] = 4 * time
        for method in ("moving-average", "savgol"):
            motion, widths = smooth_motion(xyz, time, 30, method, .24)
            self.assertLess(motion[5, 0, 1], .02)
            self.assertIn(7, widths)
            np.testing.assert_array_equal(motion[10:18, 0], xyz[10:18, 0])
            np.testing.assert_array_equal(motion[18:, 0], xyz[18:, 0])
            np.testing.assert_array_equal(motion[:, 1], xyz[:, 1])

    def test_processed_metadata_and_training_exclusion(self):
        time = np.arange(16) / 30
        xyz = np.broadcast_to(time[:, None, None], (len(time), 33, 3)).copy()
        xyz[3] = np.nan
        xyz[9:14] = np.nan
        observed = np.isfinite(xyz).all(axis=2)
        capture = {
            "xyz": xyz, "visibility": np.where(observed, .9, np.nan),
            "observed_mask": observed, "timestamps_s": time, "fps": np.array(30.),
        }
        result = process(capture, recover=True, root=True, window_length=4, stride=2)
        self.assertTrue(result["repair_mask"][3].all())
        self.assertTrue(np.isnan(result["visibility"][3]).all())
        np.testing.assert_array_equal(result["input_observed_mask"], observed)
        np.testing.assert_array_equal(result["timestamps_s"], time)
        np.testing.assert_array_equal(result["frame_indices"], np.arange(len(time)))
        windows, starts = select_training_sequences(result["xyz"], 4, 2)
        np.testing.assert_array_equal(starts, [0, 2, 4])
        np.testing.assert_array_equal(starts, result["training_window_starts"][result["training_window_eligible"]])
        self.assertEqual(windows.shape, (3, 4, 99))
        self.assertTrue(np.isfinite(windows).all())
