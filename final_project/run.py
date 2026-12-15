"""Run the formal classification workflow on reviewed local recordings."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from .dataset import assign_splits, import_video, read_register
from .demo import render
from .train import compare, device_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-root", type=Path, default=Path("Final_Raw_Videos"))
    parser.add_argument("--register", type=Path, default=Path("Final_Raw_Videos/capture_register.csv"))
    parser.add_argument("--output", type=Path, default=Path("final_project/runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = device_for(args.device)
    try:
        rows = read_register(args.register, args.video_root)
        splits = assign_splits(rows, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    windows, records = {}, []
    for row in rows:
        clip = row["video_id"]
        print(f"{clip}: {splits[clip]}", flush=True)
        result = import_video(row, args.output / "raw_pose", args.output / "processed_pose")
        windows[clip] = result
        record = {key: value for key, value in row.items() if key not in {"path", "notes", "approved"}}
        record.update(split=splits[clip], window_starts=result["starts"].tolist(),
                      **{k: result[k] for k in ("frames", "missing_frames", "repaired_points", "preprocessing")})
        records.append(record)
    (args.output / "dataset.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    predictions = compare(rows, windows, splits, args.output, args.epochs, args.seed, device)
    if not args.skip_demo:
        demos = args.output / "demos"
        demos.mkdir()
        clips = {row["video_id"]: row for row in rows}
        for prediction in predictions:
            if prediction["model"] == "enhanced":
                clip = prediction["video_id"]
                render(clips[clip], prediction, demos / f"{clip}.mp4")
    print(f"Completed {args.output.resolve()}")


if __name__ == "__main__":
    main()
