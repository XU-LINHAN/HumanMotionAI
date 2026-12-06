"""Batch extract categorized videos, preserving their relative directory layout."""

import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .p1_create_raw_keypoints import CLASSES, VIDEO_SUFFIXES, extract_to_directory
else:
    from p1_create_raw_keypoints import CLASSES, VIDEO_SUFFIXES, extract_to_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--output-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--sources", type=Path, help="JSON manifest keyed by relative video path")
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text(encoding="utf-8-sig")) if args.sources else {}
    jobs = []
    for action in CLASSES:
        for video in sorted((args.videos / action).rglob("*")):
            if video.is_file() and video.suffix.lower() in VIDEO_SUFFIXES:
                relative = video.relative_to(args.videos)
                jobs.append((video, relative, action))
    if not jobs:
        parser.exit(1, "No categorized videos found.\n")
    outputs = [rel.with_suffix("").as_posix().casefold() for _, rel, _ in jobs]
    if len(outputs) != len(set(outputs)):
        parser.exit(1, "Multiple videos map to the same output. Give them distinct stems.\n")
    failures = 0
    for video, relative, action in jobs:
        entry = sources.get(relative.as_posix(), {})
        source = entry.get("source") or f"local:{relative.as_posix()}"
        output = args.output_root / relative.with_suffix("")
        try:
            print(json.dumps(extract_to_directory(video, output, action, source),
                             ensure_ascii=False), flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"{relative}: {exc}", file=sys.stderr)
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
