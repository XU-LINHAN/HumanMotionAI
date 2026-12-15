"""Synthetic integration tests. Outputs are temporary and never formal results."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .dataset import CLASSES, FIELDS, assign_splits, prepare_windows, read_register, reject_duplicates
from .train import compare, device_for


def fixture():
    rows, captures = [], {}
    rng = np.random.default_rng(42)
    base = rng.normal(0, .1, (33, 3))
    for subject in range(5):
        for index, label in enumerate(CLASSES):
            clip = f"{label[0]}{subject+1:03d}"
            rows.append(dict(video_id=clip, action=label, participant_id=f"p{subject}",
                             session_id=f"s{subject}", recording_id=clip, sha256=clip,
                             start_frame=0, end_frame_exclusive=60, cut_frames=[30]))
            time = np.arange(60)/30
            xyz = np.repeat(base[None], len(time), axis=0)
            xyz[:, 11:25, index] += np.sin(time[:, None]*5)*.12
            xyz += rng.normal(0, .001, xyz.shape)
            observed = np.ones((len(time), 33), dtype=bool)
            captures[clip] = dict(xyz=xyz, timestamps_s=time, fps=30.,
                                  visibility=observed.astype(float), observed_mask=observed)
    return rows, captures


class ClassificationTests(unittest.TestCase):
    def test_register_excludes_unreviewed_and_rejects_repeat_takes(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            folder = root / "Walking"
            folder.mkdir()
            (folder / "W001.mp4").write_bytes(b"Hash-only fixture, not video content")
            (folder / "W002.mp4").write_bytes(b"Repeated take media, not video content")
            approved = ["W001", "Walking", "P01", "S01", "take1", 0, 60, "30", "yes", ""]
            register = root / "capture_register.csv"

            def write(*rows):
                with register.open("w", encoding="utf-8-sig", newline="") as stream:
                    csv.writer(stream).writerows([FIELDS, *rows])

            write(approved, ["W003", "Walking", "", "", "", "", "", "", "no", ""])
            result = read_register(register, root)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["cut_frames"], [30])
            write(approved, ["W002", *approved[1:]])
            with self.assertRaisesRegex(ValueError, "Duplicate recording_id"):
                read_register(register, root)

    def test_split_and_duplicates(self):
        rows, _ = fixture()
        split = assign_splits(rows)
        for subject in range(5):
            self.assertEqual(len({split[row["video_id"]] for row in rows
                                  if row["participant_id"] == f"p{subject}"}), 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            reject_duplicates(rows + [rows[0]])
        for row in rows:
            row["participant_id"] = "same"
        with self.assertRaisesRegex(ValueError, "Cannot assign"):
            assign_splits(rows)

    def test_window_aligns_to_nonzero_interval(self):
        rows, captures = fixture()
        row = dict(rows[0], start_frame=5, end_frame_exclusive=35, cut_frames=[])
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "processed.npz"
            result = prepare_windows(captures[row["video_id"]], row, path)
            with np.load(path) as saved:
                self.assertEqual(saved["eligible_window_starts"].tolist(), [5])
                self.assertEqual(saved["frame_indices"].tolist(), list(range(60)))
        self.assertEqual(result["starts"].tolist(), [5])

    def test_train_pipeline(self):
        rows, captures = fixture()
        windows = {row["video_id"]: prepare_windows(captures[row["video_id"]], row) for row in rows}
        for result in windows.values():
            self.assertEqual(result["starts"].tolist(), [0, 30])
            self.assertEqual(result["baseline"].shape, (2, 2970))
            self.assertEqual(result["enhanced"].shape, (2, 6180))
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            output = Path(directory)
            device = device_for(os.environ.get("CLASSIFICATION_TEST_DEVICE", "cpu"))
            split = assign_splits(rows)
            predictions = compare(rows, windows, split, output, 2, 42, device, smoke=True)
            self.assertEqual(len(predictions), 6)
            self.assertEqual({r["video_id"] for r in predictions}, {k for k, v in split.items() if v == "test"})
            report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["run_type"], "synthetic_smoke")
            for kind in ("baseline", "enhanced"):
                self.assertEqual(np.sum(report[kind]["test"]["confusion_matrix"]), 3)
            self.assertTrue(all(0 <= row["confidence"] <= 1 for row in predictions))
            for name in ("metrics.json", "accuracy.png", "confusion_matrix.png", "training_curves.png",
                         "predictions.csv", "checkpoints/baseline/best_mlp.pth",
                         "checkpoints/enhanced/best_mlp.pth"):
                self.assertGreater((output / name).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
