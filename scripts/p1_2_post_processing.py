"""Batch post-process Phase 1 captures without modifying their original files."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

if __package__:
    from .inspect_raw_data import load_capture
    from .missing_keypoint_recovery import recover_missing, shot_slices, shot_start_mask, training_windows
    from .motion_filters import effective_fps, find_outliers, smooth_motion
    from .teacher_baseline import height_adjustment
else:
    from inspect_raw_data import load_capture
    from missing_keypoint_recovery import recover_missing, shot_slices, shot_start_mask, training_windows
    from motion_filters import effective_fps, find_outliers, smooth_motion
    from teacher_baseline import height_adjustment


def process(capture, *, recover=False, outliers=False, height=False, root=False,
            smoother=None, window_s=.20, max_gap_s=.15, window_length=30, stride=15,
            boundaries=(), window_frames=None, min_smoothing_width=None,
            floor=False, keep_unrepaired_outliers=False, min_anchor_visibility=.5,
            max_anchor_speed=5.):
    if floor and height:
        raise ValueError("Choose either the teacher ground correction or a shot-level floor")
    raw = capture["xyz"]
    xyz = raw.copy()
    time = capture["timestamps_s"]
    fps = effective_fps(float(capture["fps"]), time) if recover or outliers or smoother else None
    boundary_mask = shot_start_mask(len(xyz), boundaries)
    outlier_mask = np.zeros(xyz.shape[:2], bool)
    repair_mask = np.zeros_like(outlier_mask)
    floor_y = np.full(len(xyz), np.nan)
    widths = set()
    for shot in shot_slices(boundary_mask):
        points = xyz[shot]
        clock = time[shot]
        visibility = capture["visibility"][shot]
        flagged = outlier_mask[shot]
        if outliers:
            flagged[:] = find_outliers(points, clock, fps)
            points[flagged] = np.nan
        if recover:
            anchors = np.where(flagged, np.nan, visibility)
            points[:], repair_mask[shot] = recover_missing(
                points, clock, anchors, fps, max_gap_s, min_anchor_visibility, max_anchor_speed)
        if keep_unrepaired_outliers:
            retained = flagged & ~repair_mask[shot]
            points[retained] = raw[shot][retained]
        if height:
            points[:] = height_adjustment(points)
        if smoother:
            points[:], applied = smooth_motion(
                points, clock, fps, smoother, window_s,
                window_frames=window_frames, min_width=min_smoothing_width)
            widths.update(applied)
        if floor:
            # Use only measured, unflagged two-toe observations for a constant reference.
            toes = raw[shot][:, [31, 32], 1]
            usable = np.all(np.isfinite(toes) & (visibility[:, [31, 32]] >= .5)
                            & ~flagged[:, [31, 32]], axis=1)
            if usable.any():
                level = np.percentile(toes[usable].min(axis=1), 10)
                floor_y[shot] = level
                points[:, :, 1] -= level
    root_offset = np.zeros((len(xyz), 3), dtype=xyz.dtype)
    if root:
        root_offset = (xyz[:, 23] + xyz[:, 24]) / 2
        xyz = xyz - root_offset[:, None, :]
    valid = np.isfinite(xyz).all(axis=2)
    starts, eligible = training_windows(valid, window_length, stride, boundary_mask=boundary_mask)
    removed = outlier_mask if not keep_unrepaired_outliers else (outlier_mask & repair_mask)
    return {
        **capture,
        "processing_schema_version": 1,
        "xyz": xyz,
        "frame_indices": np.arange(len(xyz)),
        "valid_mask": valid,
        "shot_boundary_mask": boundary_mask,
        "ground_reference_y": floor_y,
        "input_observed_mask": capture["observed_mask"],
        "input_visibility": capture["visibility"],
        "xyz_missing_after": np.flatnonzero(~valid.any(axis=1)),
        "outlier_mask": outlier_mask,
        "repair_mask": repair_mask,
        "visibility": np.where(valid & ~repair_mask & ~removed, capture["visibility"], np.nan),
        "root_offset_xyz": root_offset,
        "training_window_starts": starts,
        "training_window_eligible": eligible,
        "training_window_length": window_length,
        "training_window_stride": stride,
        "smoothing_widths_frames": np.asarray(sorted(widths), dtype=np.int64),
        "processing_config": json.dumps(dict(
            recover=recover, outliers=outliers, height=height, root=root, smoother=smoother,
            window_s=window_s, max_gap_s=max_gap_s, window_length=window_length, stride=stride,
            boundaries=np.flatnonzero(boundary_mask).tolist(), floor=floor,
            window_frames=window_frames, min_smoothing_width=min_smoothing_width,
            keep_unrepaired_outliers=keep_unrepaired_outliers,
            min_anchor_visibility=min_anchor_visibility, max_anchor_speed=max_anchor_speed,
        )),
    }


def summary(processed):
    before = processed["input_observed_mask"]
    valid = processed["valid_mask"]
    repair = processed["repair_mask"]
    windows = processed["training_window_eligible"]
    return {
        "video": str(processed["video_id"]),
        "missing_keypoints_before": int((~before).sum()),
        "missing_keypoints_after": int((~valid).sum()),
        "missing_frame_indices_before": processed["missing_frames"].tolist(),
        "missing_frame_indices_after": processed["xyz_missing_after"].tolist(),
        "originally_missing_keypoints_recovered": int((repair & ~before).sum()),
        "outliers_flagged": int(processed["outlier_mask"].sum()),
        "outliers_repaired": int((repair & processed["outlier_mask"]).sum()),
        "ineligible_window_starts": processed["training_window_starts"][~windows].tolist(),
        "eligible_windows": int(windows.sum()),
        "total_windows": len(windows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="extended.npz or a directory tree")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--outliers", action="store_true", help="Flag and invalidate isolated spikes")
    parser.add_argument("--height", action="store_true")
    parser.add_argument("--root", action="store_true", help="Subtract hip midpoint after other operations")
    parser.add_argument("--smoother", choices=["moving-average", "savgol"])
    parser.add_argument("--window-s", type=float, default=.20)
    parser.add_argument("--max-gap-s", type=float, default=.15)
    parser.add_argument("--window-length", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15)
    args = parser.parse_args()
    if (not np.isfinite([args.window_s, args.max_gap_s]).all()
            or args.window_s <= 0 or args.max_gap_s <= 0
            or min(args.window_length, args.stride) < 1):
        parser.error("Window and gap parameters must be finite and positive")
    tree = args.input.is_dir()
    paths = sorted(args.input.rglob("extended.npz")) if tree else [args.input]
    if not paths:
        parser.exit(1, "No extended captures found.\n")
    failed = False
    for path in paths:
        try:
            capture = load_capture(path)
            subdir = path.parent.relative_to(args.input) if tree else Path(path.parent.name)
            output = args.output_root / subdir
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            result = process(capture, recover=args.recover, outliers=args.outliers,
                             height=args.height, root=args.root, smoother=args.smoother,
                             window_s=args.window_s, max_gap_s=args.max_gap_s,
                             window_length=args.window_length, stride=args.stride)
            with tempfile.TemporaryDirectory(prefix=".processing-", dir=output.parent) as tmp:
                stage = Path(tmp) / "clip"
                stage.mkdir()
                np.savez_compressed(stage / "processed.npz", **result)
                report = summary(result)
                (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                stage.rename(output)
            print(json.dumps(report))
        except (OSError, ValueError, KeyError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
