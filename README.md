# Human action recognition from 3D pose sequences

A PyTorch classifier distinguishes natural walking, two-foot vertical jumping in place and bilateral bodyweight squats. This repository contains the December 2026 course experiments, code and archived predictions. The weighted Baseline led on validation. It has no new independent test score. Model weights are excluded because redistribution permission remains unconfirmed.

## Installation

Use Python 3.12 on 64-bit Windows. Run from the directory containing this README. CPU archive playback requires no GPU, video files or network access after installation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m unittest final_project.test_classification
```

For the original CUDA setup, install the following torch wheel **before** installing requirements. The recorded GPU was an RTX 5070 Ti.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

## Check archived results and run the demo

```powershell
python -m final_project.archived_demo
```

This command recomputes both original test scores from the archived predictions CSV. It renders the three real test pose sequences with the archived Enhanced predictions and confidence in `runs/archived.mp4`. It performs no new inference or training. The demo requires a new output file. If you have run it before, move the previous clip out of the way. No video is distributed.

## Reproducing training

The split is fixed. The repository includes labels for 18 videos and reviewed poses for 14 of them. Training needs four more inputs. See [source records and permissions](SOURCES.md) before obtaining them. Place the three original KTH AVI files and the matched REHAB26 member named `rehab.mp4` under `private/sources/`. Restore verifies the original SHA-256 values, converts KTH to 30 fps by selecting the previous available frame, extracts REHAB26 frames [91,224), runs MediaPipe and verifies the resulting pose bytes. These inputs remain local. A codec or platform change can cause a strict digest mismatch. Use the specified versions on Windows and inspect the difference before reporting a reproduction.

```powershell
python -m final_project.restore private/sources
python -m final_project.portable check
python -m final_project.portable train --device cuda --output runs/original
python -m final_project.phase9 runs/paired --device cuda
```

Use `--device cpu` for a CPU run. The last two commands start fresh training and require unused directories. The last command runs all 30 trials, using training and validation data only. For verification alone, stop after `check` and use the archived demo above. New training may vary with hardware. The checked-in tables are archival references. To check your own retrained weights on the original installation, put them in the expected locations after both training commands finish.

```powershell
New-Item -ItemType Directory -Force checkpoints/baseline, checkpoints/enhanced, checkpoints/recommended
Copy-Item runs/original/checkpoints/baseline/best_mlp.pth checkpoints/baseline/
Copy-Item runs/original/checkpoints/enhanced/best_mlp.pth checkpoints/enhanced/
Copy-Item runs/paired/checkpoints/baseline/weighted_ce/seed_42.pth checkpoints/recommended/best_mlp.pth
python -m final_project.portable replay
```

Replay checks original per-class scores with a 0.00002 absolute tolerance and checks seed 42 at epoch 1. Different hardware or nondeterministic training can cause a mismatch. The archive demo stays available without these weights.

The course rerun order is **p1_2 → p2 → p3 → p4**.

1. `scripts/p1_2_post_processing.py` processes poses within shots. `scripts/p1_create_raw_keypoints.py` extracts the 33 XYZ landmarks first if starting from videos.
2. `final_project/dataset.py` checks split membership and builds the two feature matrices on identical valid windows, length 30 and stride 15. Released arrays start at the reviewed interval. Subtract the first local frame from each recorded window start.
3. `final_project/train.py` trains and evaluates the original models. `phase9.py` compares training methods. The portable entry point calls stages 1–3 together for training.
4. `portable replay` and `portable demo` check the frozen outputs. For a new authorized video dataset, populate `Final_Raw_Videos/<Action>/<ID>.mp4` and `Final_Raw_Videos/capture_register.csv` using `final_project/capture_register_template.csv`, group related people and sessions, then run `python -m final_project.run --device auto --output runs/new_videos`. That is a new experiment.

## Data and models

| Class | Train videos | Validation | Test | Train windows |
|---|---:|---:|---:|---:|
| Walking | 3 | 3 | 1 | 5 |
| Jumping | 3 | 1 | 1 | 9 |
| Squatting | 4 | 1 | 1 | 65 |

We kept known participants, sessions and recordings together. We grouped unknown identities conservatively within source. We estimated mean and scale from training windows only. Each video receives the argmax of the mean window softmax vector. Scores are uncalibrated.

The course-style Baseline uses per-frame toe grounding, then 2,970 → 128 → 64 → 3. Enhanced uses shot boundaries, local outlier checks, conservative interpolation, quadratic Savitzky–Golay smoothing over five frames and a shot-level floor. Its XYZ, velocity and eight joint angles give 6,180 → 192 → 96 → 3 with dropout 0.2. Both use ReLU, Adam at 0.001, batch 16 and 30 epochs. Validation accuracy, macro F1 and the earliest epoch break ties in that order.

## Recorded results

| Model and evaluation set | Accuracy | Macro F1 |
|---|---:|---:|
| Original Baseline, test, 3 videos | 33.33% | 16.67% |
| Original Enhanced, test, 3 videos | 66.67% | 55.56% |
| Weighted Baseline, validation, 5 videos, mean of seeds 42–46 | 80.00% | 82.22% |

![Original test confusion matrices](results/original/confusion_matrix.png)

The original Enhanced model corrected W007. Both classified J001 as Squatting. The jump had a much deeper knee bend than the training jumps, and its one window missed the last ten landing frames. Hip-relative landmarks cannot measure global height. These are possible explanations.

![Paired validation comparisons](results/phase9/review/validation.png)

Two architectures each compared ordinary training against weighted loss and, separately, inverse-frequency sampling with replacement. We computed weights as 79/(3 × class count) from training windows. The weighted Baseline beat its control by 3.11 percentage points in mean validation macro F1, driven by one seed. It missed W006 in all five runs. We selected by mean validation macro F1, then mean accuracy. The protocol fixed representative seed 42 in advance. The selected checkpoint came from epoch 1. The replay command expects it in `checkpoints/recommended/best_mlp.pth`.

See `results/original/` for original predictions and curves and `results/phase9/` for all 30 trial summaries, 900 epochs, 150 validation predictions and the J001 review. Historical checkpoint paths in JSON refer to the original run. The repository contains no model checkpoints. `results/pilot/` describes earlier motion processing runs, with [separate clip IDs and credits](SOURCES.md#pilot-study-credits). Those measurements do not evaluate classification.

## Limitations

Only three independent classification test videos were available. Two source videos appeared in earlier motion preprocessing work. Recording conditions correlate with classes, and some room backgrounds may recur. The five validation videos informed model selection. A new cohort is necessary before claiming a generalization gain. Refer to [SOURCES.md](SOURCES.md) for attribution and release restrictions.
