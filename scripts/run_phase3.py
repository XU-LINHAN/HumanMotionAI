"""Reproduce the four-group pilot and fair temporal-filter parameter sweep."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .audit_phase2 import write_csv
from .inspect_raw_data import load_capture
from .p1_2_post_processing import process, summary
from .phase3_metrics import compare_groups

PILOTS = ("Walking/W001", "Jumping/J001", "Squatting/S001")
WINDOWS = (5, 7, 9, 11)
FILTERS = ("moving-average", "savgol")
PROPOSED = dict(recover=True, outliers=True, max_gap_s=.10, min_anchor_visibility=.60,
                max_anchor_speed=4., keep_unrepaired_outliers=True, floor=True)
ORDERS = {
    "A": ["raw coordinates"],
    "B": ["teacher height adjustment (per-frame toe minimum and nonnegative clamp)"],
    "C": ["within-shot missing recovery", "teacher height adjustment", "within-shot smoothing"],
    "D": ["within-shot spike detection", "within-shot conservative recovery",
          "restore observed spike candidates without a reliable replacement",
          "within-shot smoothing when selected", "constant shot-level floor reference"],
}


def select_filter(rows):
    baseline = {row["video"]: row["jitter_p95_m_s2"] for row in rows if row["method"] == "none"}
    candidates = []
    for method in FILTERS:
        for width in WINDOWS:
            settings = [row for row in rows if (row["method"], row["window_frames"]) == (method, width)]
            if (len(settings) != len(baseline)
                    or any(row["peak_retention_percent"] is None or row["jitter_p95_m_s2"] is None
                           or not baseline[row["video"]] for row in settings)):
                continue
            if all(85 <= row["peak_retention_percent"] <= 115 for row in settings):
                reduction = float(np.median([
                    1 - row["jitter_p95_m_s2"] / baseline[row["video"]] for row in settings]))
                if reduction > 0:
                    candidates.append((reduction, width, method))
    if not candidates:
        return None, None, 0.
    reduction, width, method = min(candidates, key=lambda k: (-k[0], k[1], k[2]))
    return method, width, reduction


def run(data_output, report_output):
    if data_output.exists() or report_output.exists():
        raise FileExistsError("Choose new directories for Phase 3 outputs")
    boundaries = json.loads(Path("docs/phase3_shots.json").read_text(encoding="utf-8-sig"))
    captures = {key: load_capture(Path("data/raw") / key / "extended.npz") for key in PILOTS}
    grouping = {"none": (None, None)}
    grouping.update({f"{m}:{w}": (m, w) for m in FILTERS for w in WINDOWS})
    sweep = []
    for key, capture in captures.items():
        variants = {name: process(capture, boundaries=boundaries[key], smoother=method, window_frames=width,
                                  min_smoothing_width=5, **PROPOSED)
                    for name, (method, width) in grouping.items()}
        metrics = compare_groups(capture, variants)
        for name, (method, width) in grouping.items():
            sweep.append({
                "video": str(capture["video_id"]), "action": str(capture["action"]),
                "method": method or "none", "window_frames": width or 0,
                "applied_widths": ";".join(map(str, variants[name]["smoothing_widths_frames"])),
                **metrics[name],
            })
    method, width, reduction = select_filter(sweep)
    # C stays a smoothed teacher baseline even if every D sweep candidate fails.
    control = dict(smoother=method or "savgol", window_frames=width or 5, min_smoothing_width=5)
    chosen = dict(smoother=method, window_frames=width, min_smoothing_width=5)
    report_rows, manifest = [], []
    data_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=data_output.parent) as tmp_data,
          tempfile.TemporaryDirectory(dir=report_output.parent) as tmp_report):
        data_stage, report_stage = Path(tmp_data) / "data", Path(tmp_report) / "reports"
        report_stage.mkdir()
        for key, capture in captures.items():
            shared = dict(boundaries=boundaries[key])
            teacher_dir = Path("data/processed/phase2_teacher") / key
            video = str(capture["video_id"])
            teacher_raw = np.load(teacher_dir / f"{video}_raw.npy", allow_pickle=False)
            np.testing.assert_array_equal(teacher_raw, capture["xyz"])
            teacher_capture = {**capture, "xyz": teacher_raw}
            groups = {
                "A": process(capture, **shared),
                "B": process(teacher_capture, height=True, **shared),
                "C": process(teacher_capture, recover=True, height=True, **control, **shared),
                "D": process(capture, **chosen, **PROPOSED, **shared),
            }
            previous_teacher = np.load(teacher_dir / f"{video}_target.npy", allow_pickle=False)
            np.testing.assert_array_equal(groups["B"]["xyz"], previous_teacher)
            np.testing.assert_array_equal(groups["A"]["xyz"], capture["xyz"])
            metrics = compare_groups(capture, groups)
            for group, data in groups.items():
                relative_path = Path(key) / f"{group}.npz"
                file = data_stage / relative_path
                file.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(file, **data)
                stats = summary(data)
                manifest.append({
                    "group": group, "algorithm_order": ORDERS[group],
                    "output": (data_output / relative_path).as_posix(),
                    "source": str(capture["source"]), "fps": float(capture["fps"]),
                    "frames": len(data["xyz"]), "parameters": json.loads(str(data["processing_config"])),
                    "masks": ["valid_mask", "input_observed_mask", "shot_boundary_mask", "repair_mask",
                              "outlier_mask", "training_window_eligible"],
                    "summary": stats,
                })
                report_rows.append({
                    "action": str(capture["action"]), "video": str(capture["video_id"]), "group": group,
                    **metrics[group],
                    "eligible_windows": stats["eligible_windows"], "total_windows": stats["total_windows"],
                })
        write_csv(report_stage / "group_metrics.csv", report_rows)
        write_csv(report_stage / "filter_sweep.csv", sweep)
        (report_stage / "manifest.json").write_text(json.dumps({
            "selection": {"filter": method, "window_frames": width, "median_jitter_reduction": reduction,
                          "rule": "Keep 85–115% raw peak-pair vertical speed on every pilot; "
                                  "maximize median relative jitter reduction against D without smoothing; "
                                  "prefer smaller windows on ties; use no D smoothing if none qualify."},
            "runs": manifest,
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        data_stage.rename(data_output)
        report_stage.rename(report_output)
    print(f"Selection: {method or 'none'}, {width or 0} frames; {len(report_rows)} group evaluations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-output", type=Path, default=Path("data/processed/phase3"))
    parser.add_argument("--report-output", type=Path, default=Path("results/phase3"))
    args = parser.parse_args()
    run(args.data_output, args.report_output)


if __name__ == "__main__":
    main()
