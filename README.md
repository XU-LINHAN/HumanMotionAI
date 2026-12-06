# Week 14 · Assignment 5 Progress Snapshot

This project extracts and post-processes 3D human-motion landmarks from real video. The current repository contains the completed motion-data pipeline and its measured evaluation. **MLP classification training is in development.** The metrics below describe motion post-processing. Classifier weights and classification evaluation have yet to be produced.

## Data and methods

The pilot has one clip per action with 33 MediaPipe landmarks per frame. Walking contains 533 frames, Jumping 1,514, and Squatting 235. The archives retain timestamps, validity masks, and action labels. A is raw motion, B is teacher-style height adjustment, C adds short-gap recovery and smoothing, and D combines conservative recovery, local outlier handling, a shot-wise ground reference, and a five-frame second-order Savitzky–Golay filter. The pipeline respects verified shot boundaries.

| Action | Low-activity acceleration P95, A → D (m/s²) | D vertical-speed peak retention |
| --- | ---: | ---: |
| Walking | 39.77 → 22.42 | 88.77% |
| Jumping | 6.02 → 4.06 | 99.58% |
| Squatting | 23.67 → 12.02 | 98.85% |

These are pilot motion metrics. Hip-relative vertical speed is a proxy for peak motion preservation. See the [four-group CSV](results/phase3/group_metrics.csv), [method and parameter manifest](results/phase3/manifest.json), and [comparison plot](visualization/phase3/group_metrics.png).

## Install and reproduce

Run from this directory with Python 3.12 on Windows x64.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m unittest discover -s tests -p 'test_phase*.py' -v
& $py -m scripts.run_phase3 --data-output data/processed/phase3_recheck --report-output results/phase3_recheck
& $py -m scripts.view_phase3 data/processed/phase3/Jumping/J001
```

The evaluation command uses the included pose arrays. Open the local URL printed by Viser to inspect the four groups on one timeline. Optional video extraction and source-frame figure generation require locally obtained videos at the paths recorded in the [source register](docs/video_sources.json). The teacher-format directories contain generated numeric data, and the baseline code implements the reference method. Source credits and applicable terms are in [Data attribution](docs/DATA_ATTRIBUTION.md).
