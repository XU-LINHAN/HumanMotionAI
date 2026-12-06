"""Evaluate availability and motion quality on common within-shot support."""

import numpy as np

from .audit_phase2 import BONES, percentile, reliability, velocities


def frame_pairs(mask, boundaries):
    return mask[:-1] & mask[1:] & ~boundaries[1:, None]


def pose_relative(xyz):
    return xyz - ((xyz[:, 23] + xyz[:, 24]) / 2)[:, None]


def evaluation_support(reference, motions, observed, times, boundaries):
    shared = observed & np.logical_and.reduce([np.isfinite(m).all(axis=2) for m in motions])
    # Motion metrics use hip-relative coordinates to control for floor translation.
    relative = shared & shared[:, 23, None] & shared[:, 24, None]
    pairs = frame_pairs(relative, boundaries)
    velocity = velocities(pose_relative(reference), times)
    speed = np.linalg.norm(velocity, axis=2)
    samples = pairs.sum(axis=1)
    mean = np.divide(np.where(pairs, speed, 0).sum(axis=1), samples,
                     out=np.full(len(samples), np.nan), where=samples >= 10)
    quiet_limit = percentile(mean[np.isfinite(mean)], 25)
    quiet = (mean <= quiet_limit) if quiet_limit is not None else np.zeros(len(mean), bool)
    triples = pairs[:-1] & pairs[1:] & (quiet[:-1] & quiet[1:])[:, None]
    raw_vertical = np.abs(velocity[:, :, 1])
    peak_limit = percentile(raw_vertical[pairs], 95)
    peaks = pairs & (raw_vertical >= peak_limit) if peak_limit is not None else np.zeros_like(pairs)
    return shared, pairs, triples, peaks, float(raw_vertical[peaks].sum())


def measure(xyz, times, boundaries, support):
    shared, pairs, triples, peaks, raw_peaks = support
    valid = np.isfinite(xyz).all(axis=2)
    velocity = velocities(pose_relative(xyz), times)
    speed = np.linalg.norm(velocity, axis=2)
    dt = np.diff(times)
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=2) / ((dt[:-1] + dt[1:]) / 2)[:, None]
    vertical = np.abs(velocity[:, :, 1])
    cv = []
    for a, b in BONES:
        length = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)[shared[:, a] & shared[:, b]]
        if len(length) >= 2 and length.mean() > 0:
            cv.append(100 * float(length.std() / length.mean()))
    possible = int((~boundaries[1:]).sum()) * xyz.shape[1]
    valid_pairs = int(frame_pairs(valid, boundaries).sum())
    return {
        "missing_keypoint_percent": float(100 * (~valid).mean()),
        "missing_keypoints": int((~valid).sum()),
        "fully_missing_frames": int((~valid.any(axis=1)).sum()),
        "jitter_p95_m_s2": percentile(acceleration[triples], 95),
        "bone_cv_median_percent": percentile(cv, 50),
        "continuity_pair_availability_percent": 100 * valid_pairs / possible if possible else None,
        "continuity_speed_p95_m_s": percentile(speed[pairs], 95),
        "continuity_jumps_over_5_m_s_percent": float(100 * (speed[pairs] > 5).mean()) if pairs.any() else None,
        "peak_retention_percent": float(100 * vertical[peaks].sum() / raw_peaks) if raw_peaks > 0 else None,
        "common_joint_pairs": int(pairs.sum()),
        "common_quiet_joint_triples": int(triples.sum()),
        "common_peak_joint_pairs": int(peaks.sum()),
        "common_bones": len(cv),
    }


def compare_groups(capture, results):
    time = capture["timestamps_s"]
    masks = [item["shot_boundary_mask"] for item in results.values()]
    if not all(np.array_equal(masks[0], mask) for mask in masks[1:]):
        raise ValueError("Expected identical shot boundaries for all groups")
    support = evaluation_support(capture["xyz"], [item["xyz"] for item in results.values()],
                                 reliability(capture), time, masks[0])
    return {group: measure(item["xyz"], time, masks[0], support) for group, item in results.items()}
