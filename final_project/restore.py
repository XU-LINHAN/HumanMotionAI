"""Derive the four withheld inputs locally from licensed original files."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from .portable import KEYS, read_pose, pose_path
from scripts.p1_create_raw_keypoints import extract_video


def rebuild(row, source, target):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != row['original_sha256']:
            raise ValueError('Wrong original for ' + row['video_id'])
    v = cv2.VideoCapture(str(source))
    if not v.isOpened():
        raise ValueError(source)
    walking = row['action'] == 'Walking'
    n = int(v.get(7))
    start, stop = (0, n) if walking else row['source_interval']
    out = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), 30., (int(v.get(3)), int(v.get(4))))
    k = 0
    try:
        for i in range(stop):
            ok, frame = v.read()
            if not ok:
                raise ValueError('Incomplete recording')
            if i >= start:
                while (k*25//30 if walking else k+start) == i:
                    out.write(frame)
                    k += 1
    finally:
        out.release()
        v.release()
    return extract_video(target, row['action'], row['video_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    args = parser.parse_args()
    rows = json.loads(Path('data/labels.json').read_text(encoding='utf8'))
    for r in rows:
        if r['released']:
            continue
        dest = pose_path(r)
        if not dest.exists():
            with TemporaryDirectory() as folder:
                result = rebuild(r, args.sources / r.get('archive_member', 'rehab.mp4'), Path(folder)/'clip.mp4')
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                np.savez_compressed(f, **{k: result[k] for k in KEYS})
        read_pose(r)
        print('Exact reviewed pose digest', r['video_id'])


if __name__ == '__main__':
    main()
