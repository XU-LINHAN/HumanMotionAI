"""Audit pilot inputs and compare adaptive smoothing windows on real captures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .inspect_raw_data import load_capture
from .missing_keypoint_recovery import runs
from .motion_filters import effective_fps, find_outliers, smooth_motion
from .p1_2_post_processing import process, summary
from .teacher_baseline import height_adjustment, load_teacher_xyz

# Major limb segments and torso connections in MediaPipe landmark order.
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
         (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 31), (28, 32)]


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def velocities(xyz, times):
    return np.diff(xyz, axis=0) / np.diff(times)[:, None, None]


def reliability(capture):
    return capture["observed_mask"] & (capture["visibility"] >= .5)


def describe_raw(capture):
    xyz, times = capture["xyz"], capture["timestamps_s"]
    valid = reliability(capture)
    vel = velocities(xyz, times)
    dt = np.diff(times)
    speed = np.linalg.norm(vel, axis=2)
    pair = valid[1:] & valid[:-1]
    triple = valid[2:] & valid[1:-1] & valid[:-2]
    accel = np.linalg.norm(np.diff(vel, axis=0), axis=2) / ((dt[1:] + dt[:-1]) / 2)[:, None]
    cv = {}
    for a, b in BONES:
        length = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)[valid[:, a] & valid[:, b]]
        cv[f"{a}-{b}"] = float(length.std() / length.mean()) if len(length) >= 2 and length.mean() > 0 else None
    feet = valid[:, 31] & valid[:, 32]
    hips = valid[:, 23] & valid[:, 24]
    toe_y = np.minimum(xyz[:, 31, 1], xyz[:, 32, 1])
    hip_y = (xyz[:, 23, 1] + xyz[:, 24, 1]) / 2
    toe_valid = feet & hips
    return {
        "speed_candidates_over_5_m_s": int((pair & (speed > 5)).sum()),
        "acceleration_p95_m_s2": percentile(accel[triple], 95),
        "bone_length_cv_by_edge": cv,
        "bone_length_cv_median": percentile([x for x in cv.values() if x is not None], 50),
        "hip_y_p05_p95_m": [percentile(hip_y[hips], q) for q in (5, 95)],
        "lower_toe_y_p05_p95_m": [percentile(toe_y[feet], q) for q in (5, 95)],
        "hip_to_lower_toe_y_p05_p95_m": [percentile((hip_y - toe_y)[toe_valid], q) for q in (5, 95)],
    }


def gap_records(capture, repaired):
    xyz, time, visibility = (capture[key] for key in ("xyz", "timestamps_s", "visibility"))
    gaps, neighbors = [], []
    for start, stop in runs(~capture["observed_mask"].any(axis=1)):
        left = int(start - 1) if start else None
        right = int(stop) if stop < len(xyz) else None
        count = repaired["repair_mask"][start:stop].sum(axis=1)
        gaps.append({
            "first_frame": int(start), "last_frame": int(stop - 1),
            "length_frames": int(stop - start), "first_timestamp_s": float(time[start]),
            "last_timestamp_s": float(time[stop - 1]), "left_frame": left, "right_frame": right,
            "anchor_span_s": float(time[right] - time[left]) if left is not None and right is not None else None,
            "repaired_joints_per_frame": count.tolist(),
        })
        for joint in range(xyz.shape[1]):
            row = {"first_missing_frame": int(start), "last_missing_frame": int(stop - 1), "landmark": joint}
            for side, index in (("left", left), ("right", right)):
                row[f"{side}_frame"] = index
                row[f"{side}_visibility"] = float(visibility[index, joint]) if index is not None else None
                for axis, column in enumerate("xyz"):
                    row[f"{side}_{column}_m"] = float(xyz[index, joint, axis]) if index is not None else None
            row["anchor_distance_m"] = (
                float(np.linalg.norm(xyz[right, joint] - xyz[left, joint]))
                if left is not None and right is not None else None
            )
            row["interpolated_frames"] = int(repaired["repair_mask"][start:stop, joint].sum())
            neighbors.append(row)
    return gaps, neighbors


def compare_windows(capture):
    xyz, time = capture["xyz"], capture["timestamps_s"]
    fps = effective_fps(float(capture["fps"]), time)
    valid = reliability(capture)
    pair = valid[:-1] & valid[1:]
    triple = valid[:-2] & valid[1:-1] & valid[2:]
    raw_v = velocities(xyz, time)
    speed = np.linalg.norm(raw_v, axis=2)
    measured_speed = np.where(pair, speed, 0)
    counts = pair.sum(axis=1)
    body_speed = np.divide(measured_speed.sum(axis=1), counts,
                           out=np.full(len(counts), np.nan), where=counts >= 10)
    quiet_cutoff = percentile(body_speed[np.isfinite(body_speed)], 25)
    quiet = np.zeros(len(counts) - 1, bool) if quiet_cutoff is None else (
        (body_speed[:-1] <= quiet_cutoff) & (body_speed[1:] <= quiet_cutoff))
    quiet_triple = triple & quiet[:, None]
    raw_vertical = np.abs(raw_v[:, :, 1])
    top_cutoff = percentile(raw_vertical[pair], 95)
    peaks = np.zeros_like(pair) if top_cutoff is None else pair & (raw_vertical >= top_cutoff)
    dt = np.diff(time)
    rows = []
    variants = [("raw", 0.0, xyz, [])]
    for method in ("moving-average", "savgol"):
        for seconds in (.16, .24, .36):
            filtered, widths = smooth_motion(xyz, time, fps, method, seconds)
            variants.append((method, seconds, filtered, widths))
    for method, seconds, motion, widths in variants:
        v = velocities(motion, time)
        acceleration = np.linalg.norm(np.diff(v, axis=0), axis=2) / ((dt[1:] + dt[:-1]) / 2)[:, None]
        vertical = np.abs(v[:, :, 1])
        denominator = np.sum(raw_vertical[peaks])
        rows.append({
            "video": str(capture["video_id"]), "method": method, "window_s": seconds,
            "applied_widths_frames": ";".join(map(str, widths)),
            "quiet_joint_triples": int(quiet_triple.sum()),
            "quiet_acceleration_p95_m_s2": percentile(acceleration[quiet_triple], 95),
            "raw_peak_joint_pairs": int(peaks.sum()),
            "vertical_peak_pair_speed_retention_percent": (
                float(100 * vertical[peaks].sum() / denominator) if denominator > 0 else None),
            "max_abs_vertical_speed_m_s": float(vertical[pair].max()) if pair.any() else None,
        })
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase2"))
    args = parser.parse_args()
    raw_root = Path("data/raw")
    previous = {item["path"]: item for item in json.loads(
        Path("results/phase1_raw_inspection.json").read_text(encoding="utf-8"))}
    sources = json.loads(Path("docs/video_sources.json").read_text(encoding="utf-8-sig"))
    expected = {"Walking": ("W001", 533, 0), "Jumping": ("J001", 1514, 21), "Squatting": ("S001", 235, 0)}
    captures = sorted(raw_root / action / values[0] / "extended.npz" for action, values in expected.items())
    reports, windows, neighbors = {}, [], []
    for path in captures:
        capture = load_capture(path)
        video, action = str(capture["video_id"]), str(capture["action"])
        baseline_raw = load_teacher_xyz(path.parent / "teacher" / f"{video}.npz")
        diagnostic = previous[path.as_posix()]
        source = sources[f"{action}/{capture['video_filename']}"]
        if action in reports or (video, int(capture["total_frames"]), len(capture["missing_frames"])) != expected[action]:
            raise ValueError(f"Unexpected pilot totals: {path}")
        if (not np.array_equal(baseline_raw, capture["xyz"], equal_nan=True)
                or diagnostic["frames"] != len(baseline_raw)
                or diagnostic["missing_frame_indices"] != capture["missing_frames"].tolist()
                or source["source"] != str(capture["source"])):
            raise ValueError(f"Phase 1 inputs disagree: {path}")
        recovered = process(capture, recover=True)
        gaps, anchors = gap_records(capture, recovered)
        windows.extend(compare_windows(capture))
        neighbors.extend(anchors)
        stats = describe_raw(capture)
        if stats["speed_candidates_over_5_m_s"] != diagnostic["candidate_jump_count"]:
            raise ValueError(f"Jump counts differ from the Phase 1 diagnostic: {path}")
        reports[action] = {
            "frames": len(baseline_raw), "source": source, "raw_diagnostics": stats,
            "recovery": summary(recovered), "full_frame_gaps": gaps,
            "teacher_baseline_invalid_keypoints": int((~np.isfinite(height_adjustment(baseline_raw)).all(axis=2)).sum()),
            "conservative_spike_candidates": int(find_outliers(
                capture["xyz"], capture["timestamps_s"], float(capture["fps"])).sum()),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "raw_and_recovery_audit.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(args.output / "jumping_gap_neighbors.csv", neighbors)
    write_csv(args.output / "smoothing_window_comparison.csv", windows)


if __name__ == "__main__":
    main()
