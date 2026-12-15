"""Screen candidate footage locally; visual action and licensing review is still required."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.p1_create_raw_keypoints import extract_video

BODY = [0, 11, 12, 23, 24, 25, 26, 27, 28, 31, 32]


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2).tolist()


def screen(path, action, source, output):
    capture = extract_video(path, action, source)
    fps = float(capture["fps"])
    observed = capture["observed_mask"].all(1)
    visible = (capture["visibility"][:, BODY] >= .50).all(1)
    video = cv2.VideoCapture(str(path))
    previous = None
    transitions = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60)).astype(np.float32)
            transitions.append(0. if previous is None else float(np.abs(small-previous).mean()))
            previous = small
    finally:
        video.release()
    if len(transitions) != len(observed):
        raise ValueError("Independent decodes disagree on frame count")
    cuts = np.flatnonzero(np.array(transitions) >= 35)
    clear = observed & visible
    clear[cuts] = False
    candidates = [(a, b) for a, b in spans(clear) if b-a >= max(2, round(fps))]
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{path.stem}.npz", **capture)
    return dict(file=path.name, sha256=sha, source=source, action=action, fps=fps,
                frames=len(observed), width=int(capture["width"]), height=int(capture["height"]),
                complete_pose_frames=int(observed.sum()), confident_body_frames=int(visible.sum()),
                possible_cuts=cuts.tolist(), candidate_intervals=candidates,
                status="requires_visual_and_provenance_review" if candidates else "failed_pose_screen")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action")
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [screen(path, args.action, args.source, args.output) for path in args.videos]
    (args.output / "screen.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for row in results:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
