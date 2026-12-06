"""Recover short, bounded gaps without changing the original timeline."""

import numpy as np


def runs(mask):
    """Return half-open intervals for contiguous true elements."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def recover_missing(xyz, timestamps, visibility, fps, max_gap_s=.15,
                    min_visibility=.5, max_anchor_speed=5.):
    result = xyz.copy()
    filled = np.zeros(xyz.shape[:2], dtype=bool)
    nominal_step = 1 / fps
    max_frames = int(np.floor(max_gap_s * fps + 1e-9))
    for joint in range(xyz.shape[1]):
        valid = np.isfinite(xyz[:, joint]).all(axis=1)
        for start, stop in runs(~valid):
            if start == 0 or stop == len(xyz) or stop - start > max_frames:
                continue
            left, right = start - 1, stop
            if not (visibility[left, joint] >= min_visibility
                    and visibility[right, joint] >= min_visibility):
                continue
            duration = timestamps[right] - timestamps[left]
            if duration > max_gap_s + nominal_step + 0.001:
                continue
            delta = xyz[right, joint] - xyz[left, joint]
            if np.linalg.norm(delta) / duration > max_anchor_speed:
                continue
            alpha = (timestamps[start:stop] - timestamps[left]) / duration
            result[start:stop, joint] = xyz[left, joint] + alpha[:, None] * delta
            filled[start:stop, joint] = True
    return result, filled


def shot_start_mask(count, boundaries=()):
    mask = np.zeros(count, dtype=bool)
    for frame in boundaries:
        if not isinstance(frame, (int, np.integer)) or not 0 < frame < count or mask[frame]:
            raise ValueError(f"Invalid or duplicate shot boundary: {frame}")
        mask[frame] = True
    return mask


def shot_slices(boundary_mask):
    edges = np.r_[0, np.flatnonzero(boundary_mask), len(boundary_mask)]
    return [slice(start, stop) for start, stop in zip(edges[:-1], edges[1:])]


def training_windows(valid, length=30, stride=15, *, boundary_mask=None):
    starts = np.arange(0, len(valid) - length + 1, stride, dtype=np.int64)
    if not len(starts):
        return starts, np.zeros(0, dtype=bool)
    bad_frames = np.r_[0, np.cumsum(~valid.all(axis=1))]
    eligible = bad_frames[starts + length] == bad_frames[starts]
    if boundary_mask is not None:
        if boundary_mask.shape != (len(valid),):
            raise ValueError("Shot boundary mask must match frame count")
        cuts = np.r_[0, np.cumsum(boundary_mask)]
        eligible &= cuts[starts + length] == cuts[starts + 1]
    return starts, eligible


def select_training_sequences(xyz, length=30, stride=15, *, boundary_mask=None):
    """Return finite (N, length, 99) sequences and their original frame starts."""
    if min(length, stride) < 1 or xyz.ndim != 3 or xyz.shape[1:] != (33, 3):
        raise ValueError("Expected (T,33,3) coordinates and positive length and stride")
    starts, eligible = training_windows(np.isfinite(xyz).all(axis=2), length, stride, boundary_mask=boundary_mask)
    starts = starts[eligible]
    frames = starts[:, None] + np.arange(length)
    return xyz[frames].reshape(len(starts), length, 99), starts
