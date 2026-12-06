"""Detect local position spikes and smooth finite runs of joint trajectories."""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import savgol_filter

if __package__:
    from .missing_keypoint_recovery import runs
else:
    from missing_keypoint_recovery import runs


def effective_fps(fps, timestamps):
    if np.isfinite(fps) and fps > 0:
        return float(fps)
    if len(timestamps) > 1:
        return float(1 / np.median(np.diff(timestamps)))
    raise ValueError("Processing requires known FPS or at least two timestamped frames")


def find_outliers(xyz, timestamps, fps):
    """Flag isolated reversals substantially larger than their local baseline."""
    flagged = np.zeros(xyz.shape[:2], dtype=bool)
    for joint in range(xyz.shape[1]):
        points = xyz[:, joint]
        for start, stop in runs(np.isfinite(points).all(axis=1)):
            if stop - start < 5:
                continue
            segment = points[start:stop].astype(np.float64)
            dt = np.diff(timestamps[start:stop])
            speeds = np.diff(segment, axis=0) / dt[:, None]
            incoming, outgoing = speeds[:-1], speeds[1:]
            norms = np.linalg.norm(speeds, axis=1)
            reversal = np.sum(incoming * outgoing, axis=1) < -.75 * norms[:-1] * norms[1:]
            expected = segment[:-2] + (
                dt[:-1] / (dt[:-1] + dt[1:]))[:, None] * (segment[2:] - segment[:-2])
            residual = np.linalg.norm(segment[1:-1] - expected, axis=1)
            w = min(max(5, int(round(fps * .4)) | 1), (len(residual) - 1) // 2 * 2 + 1)
            center = median_filter(residual, size=w, mode="nearest")
            # Local median absolute deviation around each window's own median.
            pad = np.pad(residual, w // 2, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(pad, w)
            mad = np.median(np.abs(windows - center[:, None]), axis=1)
            residual_limit = np.maximum(.06, center + 6 * 1.4826 * mad)
            bridge_speed = np.linalg.norm(segment[2:] - segment[:-2], axis=1) / (dt[:-1] + dt[1:])
            flagged[start + 1:stop - 1, joint] = (
                reversal & (residual > residual_limit)
                & (np.minimum(norms[:-1], norms[1:]) > np.maximum(1.5, 3 * bridge_speed))
            )
    return flagged


def smooth_motion(xyz, timestamps, fps, method, window_s=.2, fast_speed=2., *,
                  window_frames=None, min_width=None):
    """Filter within contiguous finite runs, with lower weight during fast motion."""
    if method not in {"moving-average", "savgol"}:
        raise ValueError(f"Unknown smoother: {method}")
    result = xyz.copy()
    requested = max(3, int(round(window_s * fps)) | 1) if window_frames is None else window_frames
    minimum = min_width if min_width is not None else (5 if method == "savgol" else 3)
    if requested < 3 or requested % 2 != 1 or minimum < (5 if method == "savgol" else 3):
        raise ValueError("Invalid smoothing window")
    applied = set()
    for joint in range(xyz.shape[1]):
        for start, stop in runs(np.isfinite(xyz[:, joint]).all(axis=1)):
            width = min(requested, (stop - start - 1) // 2 * 2 + 1)
            if width < minimum:
                continue
            values = xyz[start:stop, joint].astype(np.float64)
            dt = np.diff(timestamps[start:stop])
            # Both filters assume approximately uniform samples. Preserve segments with irregular timing.
            if np.max(np.abs(dt - np.median(dt))) > .2 * np.median(dt):
                continue
            filtered = (uniform_filter1d(values, width, axis=0, mode="nearest")
                        if method == "moving-average"
                        else savgol_filter(values, width, 2, axis=0))
            speed = np.linalg.norm(np.diff(values, axis=0), axis=1) / dt
            peak = np.maximum(np.r_[0, speed], np.r_[speed, 0])
            weight = np.clip((fast_speed - peak) / (.5 * fast_speed), 0, 1)
            half = width // 2
            weight[:half] = 0
            weight[-half:] = 0
            result[start:stop, joint] = values + weight[:, None] * (filtered - values)
            applied.add(width)
    return result, sorted(applied)
