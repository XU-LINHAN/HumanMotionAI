"""Extract dense and course-compatible 3D poses from a video."""

import argparse
import json
import math
from pathlib import Path
import tempfile

import cv2
import mediapipe as mp
import numpy as np

CLASSES = ("Walking", "Jumping", "Squatting")
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
JOINTS = 33


def timeline(positions_ms, fps):
    """Use decoder positions when they form a complete, increasing timeline."""
    positions = np.asarray(positions_ms, dtype=np.float64)
    if (np.isfinite(positions).all() and positions[0] >= 0
            and np.all(np.diff(positions) > 0)):
        return (positions - positions[0]) / 1000, "opencv_pos_msec"
    if math.isfinite(fps) and fps > 0:
        return np.arange(len(positions), dtype=np.float64) / fps, "frame_index_over_fps"
    raise ValueError("No usable decoder timestamps or source FPS")


def extract_video(video, action, source):
    """Keep one time slot for every decoded frame, including absent poses."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        coords, confidence, positions = [], [], []
        with mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if not coords:
                    height, width = frame.shape[:2]
                elif frame.shape[:2] != (height, width):
                    raise ValueError("Frame resolution changed during decoding")
                positions.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                xyz = np.full((JOINTS, 3), np.nan, dtype=np.float32)
                visibility = np.full(JOINTS, np.nan, dtype=np.float32)
                if result.pose_world_landmarks is not None:
                    landmarks = result.pose_world_landmarks.landmark
                    if len(landmarks) != JOINTS:
                        raise ValueError(f"Expected {JOINTS} landmarks, got {len(landmarks)}")
                    xyz[:] = [(p.x, -p.y, p.z) for p in landmarks]
                    visibility[:] = [p.visibility for p in landmarks]
                coords.append(xyz)
                confidence.append(visibility)
    finally:
        cap.release()

    if not coords:
        raise ValueError(f"No frames decoded: {video}")
    timestamps, timestamp_source = timeline(positions, fps)
    xyz = np.stack(coords)
    visibility = np.stack(confidence)
    observed = np.isfinite(xyz).all(axis=2) & np.isfinite(visibility)
    xyz[~observed] = np.nan
    visibility[~observed] = np.nan
    return dict(
        schema_version=1, video_id=video.stem, video_filename=video.name,
        action=action, source=source, coordinate_system="mediapipe_world_metres_y_up",
        fps=fps if math.isfinite(fps) and fps > 0 else np.nan,
        total_frames=len(xyz),
        container_reported_frames=int(reported) if math.isfinite(reported) and reported > 0 else -1,
        width=width, height=height, timestamps_s=timestamps, timestamp_source=timestamp_source,
        missing_frames=np.flatnonzero(~observed.any(axis=1)), xyz=xyz,
        visibility=visibility, observed_mask=observed,
    )


def teacher_rows(data):
    """Write all frame/joint indices so teacher grouping preserves gaps."""
    count = len(data["xyz"])
    return np.column_stack((
        np.repeat(np.arange(count), JOINTS), np.tile(np.arange(JOINTS), count),
        data["xyz"].reshape(-1, 3), np.nan_to_num(data["visibility"], nan=0).ravel(),
    ))


def extract_to_directory(video, output, action, source):
    """Publish the two files together and refuse to overwrite raw results."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = extract_video(video, action, source)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=output.parent) as tmp:
        stage = Path(tmp) / "clip"
        teacher = stage / "teacher"
        teacher.mkdir(parents=True)
        np.savez_compressed(stage / "extended.npz", **data)
        np.savez_compressed(teacher / f"{video.stem}.npz", data=teacher_rows(data))
        stage.rename(output)
    return {
        "video": str(video), "output": str(output), "frames": data["total_frames"],
        "container_reported_frames": data["container_reported_frames"],
        "missing_frames": len(data["missing_frames"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--action", required=True, choices=CLASSES)
    parser.add_argument("--source", help="Source URL or description")
    parser.add_argument("--output-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    try:
        summary = extract_to_directory(
            args.video, args.output_root / args.action / args.video.stem,
            args.action, args.source or f"local:{args.video.name}",
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
