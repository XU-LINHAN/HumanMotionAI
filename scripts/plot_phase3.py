"""Render evaluation summaries, synchronized skeletons, and cut evidence."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .missing_keypoint_recovery import runs
from .run_phase3 import PILOTS
from .visualize_raw import draw_frame

COLORS = dict(A="#596275", B="#d68529", C="#2196aa", D="#3556bc")
GROUPS = tuple(COLORS)
FRAMES = dict(W001=48, J001=499, S001=160)


def load_groups(root, clip):
    groups = {}
    for group in GROUPS:
        with np.load(root / clip / f"{group}.npz", allow_pickle=False) as archive:
            groups[group] = {key: archive[key] for key in archive.files}
    return groups


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def group_chart(rows, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    fields = (
        ("missing_keypoint_percent", "Missing keypoints (%)"),
        ("jitter_p95_m_s2", "Quiet-period acceleration P95 (m/s²)"),
        ("bone_cv_median_percent", "Median bone-length CV (%)"),
        ("continuity_pair_availability_percent", "Adjacent pair availability (%)"),
        ("continuity_jumps_over_5_m_s_percent", "Joint pairs above 5 m/s (%)"),
        ("peak_retention_percent", "Vertical peak-pair retention (%)"),
    )
    index = {(row["action"], row["group"]): row for row in rows}
    actions = [clip.split("/")[0] for clip in PILOTS]
    x = np.arange(len(actions))
    for ax, (field, label) in zip(axes.flat, fields):
        for j, group in enumerate(GROUPS):
            ax.bar(x + (j - 1.5) * .19, [float(index[a, group][field] or "nan") for a in actions],
                   .17, color=COLORS[group], label=group)
        ax.set_xticks(x, actions)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Experiment group", loc="outside upper center", ncols=4, fontsize=8)
    axes[1, 2].axhline(100, linestyle=":", color="#222222", linewidth=1)
    save(fig, output / "group_metrics.png")


def filter_chart(rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, clip in zip(axes, PILOTS):
        action = clip.split("/")[0]
        raw = next(row for row in rows if row["action"] == action and row["method"] == "none")
        baseline = float(raw["jitter_p95_m_s2"])
        ax.axvspan(85, 115, color="#d8e9df", alpha=.55)
        for method, color in zip(("moving-average", "savgol"), ("#d68529", "#3556bc")):
            points = [row for row in rows if row["action"] == action and row["method"] == method]
            x = [float(p["peak_retention_percent"]) for p in points]
            y = [100 * (1 - float(p["jitter_p95_m_s2"]) / baseline) for p in points]
            ax.plot(x, y, "o-", color=color, label=method)
            for a, b, point in zip(x, y, points):
                width = int(point["window_frames"])
                dx = -6 if method == "moving-average" and width in (7, 9) else 5
                dy = -9 if width == 7 else 5
                ax.annotate(str(width), (a, b), xytext=(dx, dy),
                            ha="right" if dx < 0 else "left",
                            textcoords="offset points", fontsize=8)
        ax.set(title=action, xlabel="Vertical peak-pair retention (%)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Quiet-period acceleration P95 reduction (%)")
    axes[-1].legend(fontsize=8)
    save(fig, output / "filter_tradeoff.png")


def trajectories(data_root, output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout="constrained")
    for (raw_ax, rel_ax), clip in zip(axes, PILOTS):
        data = load_groups(data_root, clip)
        for group, variant in data.items():
            xyz = variant["xyz"]
            time = variant["timestamps_s"]
            cuts = variant["shot_boundary_mask"]
            hip = (xyz[:, 23, 1] + xyz[:, 24, 1]) / 2
            toe = np.minimum(xyz[:, 31, 1], xyz[:, 32, 1])
            values = np.array([hip, hip - toe])
            # Break curves at cuts while retaining both neighboring sample values.
            indices = np.flatnonzero(cuts)
            clock = np.insert(time, indices, np.nan)
            for ax, value in zip((raw_ax, rel_ax), values):
                ax.plot(clock, np.insert(value, indices, np.nan), color=COLORS[group], label=group, alpha=.8)
        for ax in (raw_ax, rel_ax):
            for i in np.flatnonzero(cuts):
                ax.axvline(time[i], color="#b14040", linewidth=.65, alpha=.55)
            ax.set_xlabel("Video time (s)")
            ax.set_ylabel("Y (m)")
            ax.grid(alpha=.18)
        raw_ax.set_title(f"{clip} · hip Y in output coordinates")
        rel_ax.set_title(f"{clip} · hip above lower toe")
    axes[0, 0].legend(ncols=4)
    save(fig, output / "vertical_trajectories.png")


def skeletons(groups, clip, output):
    frame = FRAMES[clip.split("/")[1]]
    fig = plt.figure(figsize=(11, 9))
    fig.subplots_adjust(left=.06, right=.94, bottom=.07, top=.91, hspace=.28, wspace=.15)
    point_sets = [variant["xyz"][frame] for variant in groups.values()]
    points = np.concatenate(point_sets)
    points = points[np.isfinite(points).all(axis=1)][:, [0, 2, 1]]
    lo, hi = points.min(axis=0), points.max(axis=0)
    radius = max(float((hi - lo).max()) / 2, .2) * 1.12
    cx, cy, cz = (hi + lo) / 2
    for n, (group, variant) in enumerate(groups.items(), start=1):
        ax = fig.add_subplot(2, 2, n, projection="3d")
        # Reuse Phase 1 geometry while displaying all valid points, including repairs.
        display = {**variant, "observed_mask": variant["valid_mask"],
                   "visibility": variant["valid_mask"].astype(np.uint8)}
        draw_frame(ax, display, frame, 0.)
        ax.set(xlim=(cx-radius, cx+radius), ylim=(cy-radius, cy+radius), zlim=(cz-radius, cz+radius))
        ax.view_init(elev=19, azim=-62)
        ax.set_title(f"Group {group}")
    time = groups["A"]["timestamps_s"][frame]
    fig.suptitle(f"{clip} · original frame {frame} · {time:.3f} s")
    save(fig, output / f"skeleton_{clip.split('/')[1]}.png")


def shot_evidence(groups, output):
    raw = groups["A"]
    proposed = groups["D"]
    indices = (459, 460, 461, 462, 470, 471)
    video = cv2.VideoCapture(str(Path("videos/Jumping") / str(raw["video_filename"])))
    images = {}
    try:
        for frame in range(indices[-1] + 1):
            ok, bgr = video.read()
            if not ok:
                raise ValueError(f"Cannot read Jumping video frame {frame}")
            if frame in indices:
                images[frame] = cv2.cvtColor(cv2.resize(bgr, (480, 270)), cv2.COLOR_BGR2RGB)
    finally:
        video.release()
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    layout = fig.add_gridspec(4, 3, height_ratios=[1, 1, .66, .66])
    for j, (frame, image) in enumerate(images.items()):
        ax = fig.add_subplot(layout[j // 3, j % 3])
        ax.imshow(image)
        ax.set_title(f"{frame} · {raw['valid_mask'][frame].sum()}/33 observed")
        ax.axis("off")
    cuts = np.flatnonzero(raw["shot_boundary_mask"])
    zoom = fig.add_subplot(layout[2, :])
    zoom.axvline(461, color="#b14040", label="Shot start")
    for start, stop in runs(~raw["valid_mask"].any(axis=1)):
        zoom.axvspan(start-.5, stop-.5, color="#ded6e6")
    loc = np.arange(455, 491)
    zoom.step(loc, raw["valid_mask"][loc].sum(axis=1), where="mid", color=COLORS["A"], label="Raw")
    zoom.step(loc, proposed["valid_mask"][loc].sum(axis=1), where="mid", color=COLORS["D"], label="Proposed")
    zoom.set(xlim=(455, 490), ylabel="Valid points", xlabel="Original frame index (zoom)")
    zoom.legend(ncols=3, loc="upper center", fontsize=8)
    all_frames = fig.add_subplot(layout[3, :])
    for i in cuts:
        all_frames.axvline(i, color="#b14040", linewidth=1)
        all_frames.annotate(str(i), (i, 1.01), xycoords=("data", "axes fraction"),
                            ha="center", fontsize=8)
    all_frames.scatter(raw["missing_frames"], np.zeros(len(raw["missing_frames"])), s=13,
                       color="#734d85", label="Fully missing raw frames")
    all_frames.set(xlim=(0, len(raw["xyz"])-1), ylim=(-.45,.45), yticks=[], xlabel="Original frame index (full clip)")
    all_frames.legend(loc="lower left", fontsize=8)
    fig.suptitle("Jumping J001 · shot boundaries and missing pose estimates")
    save(fig, output / "jumping_shot_boundaries.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/phase3"))
    parser.add_argument("--results", type=Path, default=Path("results/phase3"))
    parser.add_argument("--output", type=Path, default=Path("visualization/phase3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.results / "group_metrics.csv").open(encoding="utf-8", newline="") as stream:
        group_chart(list(csv.DictReader(stream)), args.output)
    with (args.results / "filter_sweep.csv").open(encoding="utf-8", newline="") as stream:
        filter_chart(list(csv.DictReader(stream)), args.output)
    trajectories(args.data, args.output)
    for clip in PILOTS:
        skeletons(load_groups(args.data, clip), clip, args.output)
    shot_evidence(load_groups(args.data, "Jumping/J001"), args.output)


if __name__ == "__main__":
    main()
