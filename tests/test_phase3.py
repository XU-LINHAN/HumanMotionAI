"""Regressions for shot isolation, paired metrics, and synchronized playback."""

import unittest
from pathlib import Path

import numpy as np

from scripts.missing_keypoint_recovery import select_training_sequences, shot_start_mask
from scripts.p1_2_post_processing import process
from scripts.phase3_metrics import compare_groups
from scripts.view_phase3 import PlaybackClock, load_comparison, scene_at


def capture(xyz):
    observed = np.isfinite(xyz).all(axis=2)
    return {"xyz": xyz, "fps": np.array(30.), "timestamps_s": np.arange(len(xyz)) / 30,
            "visibility": np.where(observed, .9, np.nan), "observed_mask": observed}


class Phase3Test(unittest.TestCase):
    def test_cut_blocks_cross_shot_interpolation_and_window(self):
        xyz = np.zeros((20, 33, 3))
        xyz[8:10, 0] = np.nan
        cap = capture(xyz)
        with_cut = process(cap, recover=True, boundaries=[10], window_length=4, stride=1)
        no_cut = process(cap, recover=True, window_length=4, stride=1)
        self.assertTrue(no_cut["repair_mask"][8:10, 0].all())
        self.assertFalse(with_cut["repair_mask"].any())
        _, starts = select_training_sequences(
            np.zeros_like(xyz), 4, 1, boundary_mask=with_cut["shot_boundary_mask"])
        self.assertFalse(np.isin([7, 8, 9], starts).any())
        self.assertIn(10, starts)
        with self.assertRaises(ValueError):
            shot_start_mask(20, [10, 10])

    def test_filters_and_floor_match_processing_shots_in_isolation(self):
        rng = np.random.default_rng(1)
        xyz = rng.normal(0., .015, (22, 33, 3))
        xyz[11:, :, 1] += 1.
        for method in ("savgol", "moving-average"):
            options = dict(smoother=method, window_frames=5, floor=True)
            segmented = process(capture(xyz), boundaries=[11], **options)
            pieces = [process(capture(block), **options)["xyz"] for block in (xyz[:11], xyz[11:])]
            np.testing.assert_allclose(segmented["xyz"], np.concatenate(pieces), atol=1e-14)
            no_floor = process(capture(xyz), boundaries=[11], smoother=method, window_frames=5)
            for block in (slice(0, 11), slice(11, 22)):
                np.testing.assert_allclose(
                    np.diff(segmented["xyz"][block], axis=0), np.diff(no_floor["xyz"][block], axis=0),
                    atol=1e-14)

    def test_metrics_use_shared_samples_and_exclude_cut_edges(self):
        xyz = np.zeros((6, 33, 3))
        xyz[:, 0, 1] = np.arange(6) * .01
        xyz[3:, 0, 1] += 10
        first = process(capture(xyz), boundaries=[3])
        second = {**first, "xyz": first["xyz"].copy()}
        second["xyz"][1, 0] = np.nan
        measured = compare_groups(capture(xyz), {"A": first, "D": second})
        self.assertEqual(measured["A"]["common_joint_pairs"], 4 * 33 - 2)
        self.assertEqual(measured["A"]["continuity_jumps_over_5_m_s_percent"], 0)
        self.assertEqual(measured["D"]["missing_keypoints"], 1)
        self.assertEqual(measured["A"]["missing_keypoints"], 0)

    def test_playback_clock_with_irregular_timestamps(self):
        clock = PlaybackClock(np.array([0., .03, .07, .14]))
        clock.toggle(10.)
        self.assertEqual(clock.advance(10.05), 1)
        clock.speed = 2.
        self.assertEqual(clock.advance(10.065), 2)
        self.assertEqual(clock.seek(1), 1)
        self.assertEqual(clock.advance(100), 1)
        self.assertFalse(clock.playing)

    def test_real_jump_stays_aligned_and_keeps_long_gap(self):
        groups = load_comparison(Path("data/processed/phase3/Jumping/J001"))
        for name, group in groups.items():
            self.assertEqual(np.flatnonzero(group["shot_boundary_mask"]).tolist(),
                             [189, 461, 782, 1003, 1291, 1353], name)
            self.assertEqual(len(group["xyz"]), 1514)
            self.assertFalse(group["valid_mask"][461:471].any(), name)
        self.assertTrue(all(len(dots) == 0 and len(lines) == 0
                            for dots, lines in scene_at(groups, 461)))
        self.assertTrue(all(len(dots) == 33 for dots, _ in scene_at(groups, 460)))
