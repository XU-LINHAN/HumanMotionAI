"""Run from the release root. No network calls and no test-time tuning."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from .dataset import CLASSES, SPLITS, prepare_windows
from .train import network, predict, metrics, compare, device_for

KEYS = ('xyz', 'visibility', 'observed_mask', 'timestamps_s', 'fps')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pose_path(row):
    return Path('data/poses' if row['released'] else 'private/poses') / (row['video_id'] + '.npz')


def load_rows(roles, check_files=True):
    rows = json.loads(Path('data/labels.json').read_text(encoding='utf-8-sig'))
    for key in ('video_id', 'recording_id', 'sha256'):
        require(len({r[key] for r in rows}) == len(rows) == 18, 'Duplicate or missing ' + key)
    for key in ('participant_id', 'session_id'):
        seen = {}
        for r in rows:
            require(seen.setdefault(r[key], r['split']) == r['split'], 'Split leakage in ' + key)
    for role, n in zip(SPLITS, (10, 5, 3)):
        labels = [r['action'] for r in rows if r['split'] == role]
        require(len(labels) == n and set(labels) == set(CLASSES), 'Invalid ' + role)
    rows = [r for r in rows if r['split'] in roles]
    missing = [str(pose_path(r)) for r in rows if not pose_path(r).is_file()]
    require(not check_files or not missing, 'Authorized inputs required: ' + ', '.join(missing))
    for row in rows:
        a, b = row['local_interval']
        row.update(start_frame=0, end_frame_exclusive=b-a, cut_frames=[],
                   relative_starts=[w-a for w in row['window_starts']])
    return rows


def read_pose(row):
    a, b = row['local_interval']
    with np.load(pose_path(row), allow_pickle=False) as src:
        clip = {k: src[k] if row['released'] or k == 'fps' else src[k][a:b] for k in KEYS}
    digest = hashlib.sha256()
    for k in KEYS:
        digest.update(clip[k].tobytes())
    require(digest.hexdigest() == row['pose_digest'], 'Pose mismatch ' + row['video_id'])
    return clip


def preview(output, rows, records, archived=False):
    import cv2
    from mediapipe.python.solutions.pose import POSE_CONNECTIONS
    output.parent.mkdir(parents=True, exist_ok=True)
    require(not output.exists(), 'Use a fresh filename')
    out = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), 15, (960, 540))
    require(out.isOpened(), 'MP4 encoder unavailable')
    try:
        for r, record in zip(rows, records):
            for xyz in read_pose(r)['xyz']:
                img = np.full((540, 960, 3), (43, 31, 17), np.uint8)
                points = (xyz[:, :2] * [205, -205] + [246, 256]).astype(int)
                for i, j in POSE_CONNECTIONS:
                    cv2.line(img, tuple(points[i]), tuple(points[j]), (127, 216, 252), 3, cv2.LINE_AA)
                for i, line in enumerate([r['video_id'] + (' / Archived test' if archived else ' / Original test'), 'True: ' + r['action'],
                                          'Enhanced: ' + record['predicted'], f"Score: {record['confidence']:.2%}"]):
                    cv2.putText(img, line, (500, 162+65*i), 0, .88, (233, 240, 244), 2, cv2.LINE_AA)
                out.write(img)
    finally:
        out.release()


def replay(demo=None):
    for alias in ('baseline', 'enhanced', 'recommended'):
        selected = alias == 'recommended'
        role = 'validation' if selected else 'test'
        rows = load_rows([role])
        windows = {r['video_id']: prepare_windows(read_pose(r), r) for r in rows}
        state = torch.load(f'checkpoints/{alias}/best_mlp.pth', weights_only=True, map_location='cpu')
        kind = state['kind']
        require(tuple(state['classes']) == CLASSES and not state['smoke'], 'Wrong training source')
        if selected:
            require(kind == 'baseline' and state['method'] == 'weighted_ce' and
                    state['seed'] == 42 and state['epoch'] == 1, 'Unexpected selection')
        model = network(kind, state['mean'].numel())
        model.load_state_dict(state['model'])
        records = predict(model, rows, windows, kind, state['mean'], state['scale'], torch.device('cpu'))
        file = 'phase9/validation_predictions.csv' if selected else 'original/predictions.csv'
        with open('results/' + file, encoding='utf-8-sig') as stream:
            expected = {x['video_id']: x for x in csv.DictReader(stream)
                        if (x.get('kind'), x.get('method'), x.get('seed')) == ('baseline', 'weighted_ce', '42')
                        or x.get('model') == alias}
        for rec in records:
            ref = expected[rec['video_id']]
            require(all(str(rec[k]) == ref[k] for k in ('actual', 'predicted', 'windows')), 'Prediction drift')
            for key in ('confidence', 'p_walking', 'p_jumping', 'p_squatting'):
                np.testing.assert_allclose(rec[key], float(ref[key]), atol=2e-5, rtol=0)
        m = metrics(records)
        print(alias, role, f"accuracy {m['accuracy']:.2%} macro F1 {m['macro_f1']:.2%}", m['confusion_matrix'])
        if demo and alias == 'enhanced':
            preview(demo, rows, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['replay', 'demo', 'train', 'check'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='auto', choices=['cpu', 'cuda', 'auto'])
    args = parser.parse_args()
    if args.mode in ('replay', 'demo'):
        replay((args.output or Path('runs/demo.mp4')) if args.mode == 'demo' else None)
    else:
        rows = load_rows(SPLITS)
        windows = {r['video_id']: prepare_windows(read_pose(r), r) for r in rows}
        for row in rows:
            require(windows[row['video_id']]['starts'].tolist() == row['relative_starts'], 'Window drift')
        print('All 18 inputs verified')
        if args.mode == 'train':
            output = args.output or Path('runs/original')
            output.mkdir(parents=True, exist_ok=False)
            compare(rows, windows, {r['video_id']: r['split'] for r in rows}, output, 30, 42, device_for(args.device))
