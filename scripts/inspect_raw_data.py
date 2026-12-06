"""Validate a dense capture or inspect a tree of captures as JSON."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def load_capture(path):
    with np.load(path, allow_pickle=False) as archive:
        capture = {key: archive[key] for key in archive.files}
    xyz = capture["xyz"]
    visibility = capture["visibility"]
    observed = capture["observed_mask"]
    timestamps = capture["timestamps_s"]
    frames = int(capture["total_frames"])
    if (int(capture["schema_version"]) != 1 or frames < 1
            or xyz.shape != (frames, 33, 3) or visibility.shape != (frames, 33)
            or observed.shape != (frames, 33) or observed.dtype != np.bool_
            or timestamps.shape != (frames,)):
        raise ValueError("Unsupported schema or inconsistent array dimensions")
    if not np.isfinite(timestamps).all() or timestamps[0] != 0 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Expected a zero-based, strictly increasing timeline")
    if (not np.isfinite(xyz[observed]).all() or not np.isnan(xyz[~observed]).all()
            or not np.isfinite(visibility[observed]).all()
            or not np.isnan(visibility[~observed]).all()
            or np.any((visibility[observed] < 0) | (visibility[observed] > 1))
            or not np.array_equal(capture["missing_frames"], np.flatnonzero(~observed.any(axis=1)))):
        raise ValueError("Missingness, confidence or coordinates are inconsistent")
    return capture


def inspect(path, confidence_min, jump_speed):
    capture = load_capture(path)
    xyz = capture["xyz"]
    observed = capture["observed_mask"]
    visibility = capture["visibility"]
    reliable = observed & (visibility >= confidence_min)
    times = capture["timestamps_s"]
    dt = np.diff(times)
    pair = reliable[1:] & reliable[:-1]
    velocity = np.diff(xyz, axis=0) / dt[:, None, None]
    speed = np.linalg.norm(velocity, axis=2)
    triple = reliable[2:] & reliable[1:-1] & reliable[:-2]
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=2)
    acceleration /= ((dt[1:] + dt[:-1]) / 2)[:, None]
    missing = capture["missing_frames"]
    reported = int(capture["container_reported_frames"])
    fps = float(capture["fps"])
    anomalies = np.argwhere(pair & (speed > jump_speed))
    return {
        "path": path.as_posix(), "action": str(capture["action"]),
        "source": str(capture["source"]), "frames": len(xyz),
        "container_reported_frames": reported,
        "decoded_minus_reported": len(xyz) - reported if reported > 0 else None,
        "fps": fps if np.isfinite(fps) else None,
        "resolution": [int(capture["width"]), int(capture["height"])],
        "duration_first_to_last_s": float(times[-1]),
        "timestamp_source": str(capture["timestamp_source"]),
        "missing_frame_indices": missing.tolist(),
        "missing_keypoint_rate": float(1 - observed.mean()),
        "below_visibility_threshold_count": int((observed & ~reliable).sum()),
        "visibility_threshold": confidence_min,
        "reliable_adjacent_joint_pairs": int(pair.sum()),
        "reliable_joint_triples": int(triple.sum()),
        "speed_p95_m_s": float(np.percentile(speed[pair], 95)) if pair.any() else None,
        "acceleration_p95_m_s2": float(np.percentile(acceleration[triple], 95)) if triple.any() else None,
        "jump_threshold_m_s": jump_speed,
        "candidate_jump_count": len(anomalies),
        "candidate_jump_examples": [
            {"from_frame": int(i), "to_frame": int(i + 1), "landmark": int(j),
             "speed_m_s": float(speed[i, j])}
            for i, j in anomalies[:20]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="extended.npz or directory tree")
    parser.add_argument("--confidence-min", type=float, default=0.5)
    parser.add_argument("--jump-speed", type=float, default=5, help="Candidate jump threshold in m/s")
    parser.add_argument("--json", type=Path, dest="output")
    args = parser.parse_args()
    if not 0 <= args.confidence_min <= 1 or not np.isfinite(args.jump_speed) or args.jump_speed <= 0:
        parser.error("Visibility threshold must be 0..1 and jump speed must be finite and positive")
    files = sorted(args.path.rglob("extended.npz")) if args.path.is_dir() else [args.path]
    if not files:
        parser.exit(1, "No extended captures found.\n")
    summaries, failed = [], False
    for path in files:
        try:
            summaries.append(inspect(path, args.confidence_min, args.jump_speed))
        except (OSError, ValueError, KeyError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
    output = json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
