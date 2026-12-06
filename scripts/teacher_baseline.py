"""Run the teacher's height adjustment and export the course file layout."""

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np


def load_teacher_xyz(path):
    with np.load(path, allow_pickle=False) as archive:
        rows = archive["data"]
    if (rows.ndim != 2 or rows.shape[1] != 6 or not len(rows)
            or not np.isfinite(rows[:, :2]).all()
            or not np.equal(rows[:, :2], np.floor(rows[:, :2])).all()):
        raise ValueError("Expected numeric teacher rows with integer frame and landmark IDs")
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    frames, counts = np.unique(rows[:, 0], return_counts=True)
    if (frames[0] < 0 or np.any(counts != 33)
            or not np.array_equal(rows[:, 1], np.tile(np.arange(33), len(frames)))):
        raise ValueError("Expected exactly landmarks 0–32 per represented frame")
    return rows[:, 2:5].reshape(-1, 33, 3)


def height_adjustment(raw_seq):
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= ground[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def run_baseline(teacher_npz, output):
    raw = load_teacher_xyz(teacher_npz)
    target = height_adjustment(raw)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    name = teacher_npz.stem
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as tmp:
        stage = Path(tmp) / "baseline"
        stage.mkdir()
        np.save(stage / f"{name}_raw.npy", raw)
        np.save(stage / f"{name}_target.npy", target)
        with (stage / f"{name}_target.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
            for frame, joints in enumerate(target):
                for joint, xyz in enumerate(joints):
                    writer.writerow([frame, joint, *(float(v) if not np.isnan(v) else "" for v in xyz), 1.0])
        stage.rename(output)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher_npz", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        target = run_baseline(args.teacher_npz, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Teacher baseline saved: {target.shape}")


if __name__ == "__main__":
    main()
