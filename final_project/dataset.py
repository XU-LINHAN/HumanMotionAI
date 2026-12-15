"""Approved-video ingestion, grouped splits, and paired motion windows."""

import csv
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from scripts.p1_create_raw_keypoints import extract_video
from scripts.p1_2_post_processing import process
from scripts.missing_keypoint_recovery import training_windows

CLASSES = ("Walking", "Jumping", "Squatting")
PREFIXES = dict(zip(CLASSES, "WJS"))
SPLITS = ("train", "validation", "test")
LENGTH, STRIDE = 30, 15
FIELDS = ("video_id", "action", "participant_id", "session_id", "recording_id",
          "start_frame", "end_frame_exclusive", "cut_frames", "approved", "notes")
ANGLES = ((23,25,27),(24,26,28),(11,23,25),(12,24,26),(11,13,15),
          (12,14,16),(25,27,31),(26,28,32))


def read_register(path, video_root):
    entries = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Use the supplied CSV header")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed registration row {line}")
            row = {k: v.strip() for k, v in row.items()}
            if row["approved"].lower() != "yes":
                continue
            clip = row["video_id"]
            prefix = PREFIXES.get(row["action"])
            if not prefix or not re.fullmatch(prefix + r"[0-9]{3}", clip):
                raise ValueError(f"Unrecognized class or video ID on row {line}")
            for key in ("participant_id", "session_id", "recording_id"):
                row[key] = row[key].casefold()
                if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", row[key]) or row[key] in {"unknown", "na", "none"}:
                    raise ValueError(f"Set an actual pseudonymous {key} for {clip}")
            row["path"] = video_root / row["action"] / f"{clip}.mp4"
            if not row["path"].resolve().is_relative_to(video_root.resolve()):
                raise ValueError(f"Video escapes the import directory: {clip}")
            with row["path"].open("rb") as media:
                row["sha256"] = hashlib.file_digest(media, "sha256").hexdigest()
            row["start_frame"] = int(row["start_frame"])
            row["end_frame_exclusive"] = int(row["end_frame_exclusive"])
            row["cut_frames"] = [int(v) for v in row["cut_frames"].split("|") if v]
            entries.append(row)
    reject_duplicates(entries)
    return entries


def reject_duplicates(entries):
    for key in ("video_id", "recording_id", "sha256"):
        values = [row[key] for row in entries]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key}; retain one original take per recording")


def capture_groups(entries):
    groups = [{i} for i in range(len(entries))]
    for key in ("participant_id", "session_id"):
        parents = {}
        for i, row in enumerate(entries):
            previous = parents.setdefault(row[key], i)
            left, right = groups[i], groups[previous]
            if left is not right:
                combined = left | right
                for j in combined:
                    groups[j] = combined
    return [sorted(group) for i, group in enumerate(groups) if i == min(group)]


def assign_splits(entries, seed=42):
    """Solve an indivisible-group split with per-class coverage and soft 60/20/20 targets."""
    reject_duplicates(entries)
    groups = capture_groups(entries)
    counts = np.asarray([[sum(entries[i]["action"] == name for i in group) for name in CLASSES]
                         for group in groups]).reshape(-1, len(CLASSES))
    totals = counts.sum(axis=0)
    if (totals < 5).any():
        raise ValueError(f"Need five approved independent original recordings per class: {dict(zip(CLASSES, totals.tolist()))}")
    n = len(groups)
    size = 3 * n + 9
    matrix, lows, highs = [], [], []
    for i in range(n):
        row = np.zeros(size)
        row[3*i:3*i+3] = 1
        matrix.append(row)
        lows.append(1)
        highs.append(1)
    for role, (ratio, minimum) in enumerate(zip((.6, .2, .2), (3, 1, 1))):
        for label, total in enumerate(totals):
            row = np.zeros(size)
            row[role:3*n:3] = counts[:, label]
            matrix.append(row.copy())
            lows.append(minimum)
            highs.append(np.inf)
            error_slot = 3*n + role*3 + label
            for sign in (1, -1):
                deviation = row * sign
                deviation[error_slot] = -1
                matrix.append(deviation)
                lows.append(-np.inf)
                highs.append(sign * (ratio * total))
    costs = np.r_[np.random.default_rng(seed).uniform(0, .00001, 3*n), np.ones(9)]
    result = milp(costs, integrality=np.r_[np.ones(3*n), np.zeros(9)],
                  bounds=Bounds(np.zeros(size), np.r_[np.ones(3*n), np.full(9, np.inf)]),
                  constraints=LinearConstraint(np.asarray(matrix), lows, highs),
                  options={"time_limit": 15.0})
    if not result.success:
        raise ValueError(f"Cannot assign subject/session-separated train/validation/test with per-class coverage: {result.message}")
    assigned = {}
    for members, role in zip(groups, result.x[:3*n].reshape(-1, 3).argmax(axis=1)):
        for i in members:
            assigned[entries[i]["video_id"]] = SPLITS[role]
    for key in ("participant_id", "session_id", "recording_id", "sha256"):
        seen = {}
        for row in entries:
            role = assigned[row["video_id"]]
            if seen.setdefault(row[key], role) != role:
                raise AssertionError(f"Split leakage through {key}")
    for role, minimum in zip(SPLITS, (3, 1, 1)):
        if any(sum(row["action"] == action and assigned[row["video_id"]] == role
                   for row in entries) < minimum for action in CLASSES):
            raise AssertionError(f"Class coverage violation: {role}")
    return assigned


def joint_angles(xyz):
    a, b, c = np.asarray(ANGLES).T
    left, right = xyz[..., a, :] - xyz[..., b, :], xyz[..., c, :] - xyz[..., b, :]
    divisor = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    if np.any(divisor < 1e-8):
        raise ValueError("Degenerate joint angle in candidate window")
    return np.arccos(np.clip(np.sum(left * right, axis=-1) / divisor, -1, 1))


def prepare_windows(capture, entry, pose_output=None):
    begin, end = entry["start_frame"], entry["end_frame_exclusive"]
    xyz = capture["xyz"]
    times = capture["timestamps_s"]
    if not 0 <= begin < end <= len(xyz) or end - begin < LENGTH:
        raise ValueError(f"Invalid reviewed frame interval for {entry['video_id']}: [{begin}, {end}) / {len(xyz)}")
    # Fix the comparison to the acquisition rate used by the 30-frame teacher baseline.
    if not np.isfinite(capture["fps"]) or abs(float(capture["fps"]) - 30.) > 1.:
        raise ValueError(f"{entry['video_id']}: use a recording near 30 fps")
    if any(not 0 < cut < len(xyz) for cut in entry["cut_frames"]):
        raise ValueError(f"Out-of-range cut for {entry['video_id']}")
    cuts = sorted(set(entry["cut_frames"] + [begin, end]) - {0, len(xyz)})
    baseline = process(capture, height=True, boundaries=cuts)
    enhanced = process(capture, recover=True, outliers=True, keep_unrepaired_outliers=True,
                       smoother="savgol", window_frames=5, floor=True, boundaries=cuts,
                       max_gap_s=.10, min_anchor_visibility=.60, max_anchor_speed=4.)
    valid = baseline["valid_mask"] & enhanced["valid_mask"]
    limits = [begin, *(cut for cut in cuts if begin < cut < end), end]
    candidates = []
    for start, stop in zip(limits, limits[1:]):
        starts, eligible = training_windows(valid[start:stop], LENGTH, STRIDE)
        candidates.extend(start + starts[eligible])
    base_features, rich_features, accepted = [], [], []
    for start in candidates:
        stop = start + LENGTH
        pose = enhanced["xyz"][start:stop].astype(np.float32)
        clock = times[start:stop]
        dt = np.diff(clock)
        if np.any(dt < 1/45) or np.any(dt > 1/20):
            continue
        try:
            angles = joint_angles(pose)
        except ValueError:
            continue
        velocity = np.zeros_like(pose)
        velocity[1:] = np.diff(pose, axis=0) / dt[:, None, None]
        base_features.append(baseline["xyz"][start:stop].ravel())
        rich_features.append(np.concatenate((pose.reshape(LENGTH, -1),
                                             velocity.reshape(LENGTH, -1), angles), axis=1).ravel())
        accepted.append(start)
    if not accepted:
        raise ValueError(f"No valid common windows in approved interval for {entry['video_id']}")
    if pose_output is not None:
        pose_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pose_output, baseline_xyz=baseline["xyz"], enhanced_xyz=enhanced["xyz"],
                            timestamps_s=times, frame_indices=np.arange(len(xyz)),
                            fps=capture["fps"], observed_mask=capture["observed_mask"],
                            input_visibility=capture["visibility"], repair_mask=enhanced["repair_mask"],
                            enhanced_visibility=enhanced["visibility"], outlier_mask=enhanced["outlier_mask"],
                            baseline_valid_mask=baseline["valid_mask"], enhanced_valid_mask=enhanced["valid_mask"],
                            boundary_mask=enhanced["shot_boundary_mask"], eligible_window_starts=accepted,
                            start_frame=begin, end_frame_exclusive=end)
    return {"baseline": np.asarray(base_features, dtype=np.float32),
            "enhanced": np.asarray(rich_features, dtype=np.float32),
            "starts": np.asarray(accepted, dtype=np.int64),
            "frames": len(xyz), "missing_frames": int((~capture["observed_mask"].any(axis=1)).sum()),
            "repaired_points": int(enhanced["repair_mask"][begin:end].sum()),
            "preprocessing": str(enhanced["processing_config"])}


def import_video(entry, pose_dir, processed_dir=None):
    with entry["path"].open("rb") as media:
        if hashlib.file_digest(media, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Video changed during import: {entry['video_id']}")
    capture = extract_video(entry["path"], entry["action"], f"local:{entry['recording_id']}")
    processed = None if processed_dir is None else processed_dir / f"{entry['video_id']}.npz"
    windows = prepare_windows(capture, entry, processed)
    pose_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pose_dir / f"{entry['video_id']}.npz", **capture)
    return windows
