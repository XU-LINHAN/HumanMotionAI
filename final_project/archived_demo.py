"""Render recorded predictions from the CSV, without loading model weights."""
import csv
from pathlib import Path
from .portable import load_rows, preview
from .train import metrics


def main():
    rows = load_rows(['test'])
    with Path('results/original/predictions.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    for kind in ('baseline', 'enhanced'):
        lookup = {p['video_id']: p for p in records if p['model'] == kind}
        ordered = [lookup[r['video_id']] for r in rows]
        for row, p in zip(rows, ordered):
            if row['action'] != p['actual']:
                raise ValueError('Label mismatch')
            p['confidence'] = float(p['confidence'])
        scores = metrics(ordered)
        print('Archived test', kind, scores['accuracy'], scores['macro_f1'])
        if kind == 'enhanced':
            preview(Path('runs/archived.mp4'), rows, ordered, archived=True)


if __name__ == '__main__':
    main()
