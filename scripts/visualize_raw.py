"""Render a timestamped 3D skeleton from a raw capture."""

import argparse
from pathlib import Path

import mediapipe as mp
import numpy as np

if __package__:
    from .inspect_raw_data import load_capture
else:
    from inspect_raw_data import load_capture


def draw_frame(ax, capture, frame, threshold):
    coords = capture["xyz"][frame]
    valid = capture["observed_mask"][frame] & (capture["visibility"][frame] >= threshold)
    if valid.any():
        # Display MediaPipe's vertical axis as the plotting Z axis.
        points = coords[:, [0, 2, 1]]
        ax.scatter(*points[valid].T, color="#1265a8", s=14)
        for a, b in sorted(mp.solutions.pose.POSE_CONNECTIONS):
            if valid[a] and valid[b]:
                ax.plot(*points[[a, b]].T, color="#263b52", linewidth=1.5)
        low, high = points[valid].min(axis=0), points[valid].max(axis=0)
        radius = max(float(np.max(high - low)) / 2, 0.2) * 1.10
        x, y, z = (low + high) / 2
        ax.set(xlim=(x-radius, x+radius), ylim=(y-radius, y+radius), zlim=(z-radius, z+radius))
    else:
        ax.text2D(0.5, 0.5, "No landmarks meet the visibility threshold",
                  transform=ax.transAxes, ha="center")
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="X (m)", ylabel="Depth Z (m)", zlabel="Up Y (m)")
    time = capture["timestamps_s"][frame]
    ax.set_title(f'{capture["action"]} / {capture["video_id"]} - raw frame {frame} ({time:.3f} s)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--frame", type=int, help="Zero-based index. Defaults to middle reliably visible frame.")
    parser.add_argument("--confidence-min", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="Save a PNG. Omit to open an interactive window.")
    args = parser.parse_args()
    if not 0 <= args.confidence_min <= 1:
        parser.error("Visibility threshold must be in 0..1")
    try:
        capture = load_capture(args.capture)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    frame = args.frame
    if frame is None:
        reliability = capture["observed_mask"] & (capture["visibility"] >= args.confidence_min)
        counts = reliability.sum(axis=1)
        candidates = np.flatnonzero(counts == counts.max())
        frame = int(candidates[len(candidates) // 2])
    if not 0 <= frame < int(capture["total_frames"]):
        parser.error("Frame index is outside the capture")
    import matplotlib
    if args.output:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 7))
    fig.subplots_adjust(left=0.09, bottom=0.13, right=0.88, top=0.92)
    draw_frame(fig.add_subplot(projection="3d"), capture, frame, args.confidence_min)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
