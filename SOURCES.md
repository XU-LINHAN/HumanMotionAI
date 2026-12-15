# Data provenance and release scope

The original plan called for ten self-recorded videos per class. To avoid delays arranging independent sessions, the study used 18 public recordings. Each reviewed interval comes from a distinct recording. `data/labels.json` gives local and source intervals (zero-based, exclusive end), grouping keys, source pages and hashes. The two unresolved Commons subjects share a single conservative split group. IDs are grouping codes. They do not establish cross-dataset identity.

| ID | Source and attribution | Treatment |
|---|---|---|
| W001–W003 | [KTH Actions](https://www.csc.kth.se/cvap/actions/), Schuldt, Laptev and Caputo, *Recognizing Human Actions: A Local SVM Approach*, ICPR 2004 | Noncommercial use with citation. Obtain [walking.zip](https://www.csc.kth.se/cvap/actions/walking.zip) directly. Keep poses local. |
| W004–W006 | [Toronto Walking videos](https://springernature.figshare.com/articles/dataset/Walking_videos/19929893), [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | Reviewed XYZ intervals included. |
| W007 | [Walking in the sands](https://commons.wikimedia.org/wiki/File:Walking_in_the_sands.webm), sgu18ify, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Pose excerpt included with attribution. |
| J001 | [Power Jump](https://commons.wikimedia.org/wiki/File:Conditioning_Drill_1-_Power_Jump.webm), Army Combat Fitness Test, U.S. Army, marked public domain in the United States | Pose excerpt included. |
| J002–J005, S001–S005 | [MM-Fit RGB](https://zenodo.org/records/7672767), David Strömbäck, Sangxia Huang and Valentin Radu, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Workout table](https://github.com/KDMStromback/mm-fit/blob/master/EDA.ipynb) and [paper §3.2](https://vradu.uk/publications/UbiComp2020.pdf) | Poses from workouts 04, 17, 18, 20 (synchronization jumps identified manually) and 19, 05, 12, 13, 14 (squat annotations). |
| S006 | [REHAB26-ViewAngles](https://zenodo.org/records/23018128), Jánošová, Lang, Budikova and Sedmidubsky, [Impact of Patient Orientation in Single- and Multi-View Camera Environments for AI-based Rehabilitation Monitoring](https://doi.org/10.48550/arXiv.2609.35726), 2026 | Academic noncommercial research only. Obtain the original from the publisher. Keep poses local. |

## Pilot study credits

The two tables under `results/pilot/` measure landmark post-processing on three earlier recordings. Their identifiers belong to the pilot study. Keep them separate from `data/labels.json` when interpreting the classification results.

| Pilot ID | Original recording | Credit and terms | Relationship to classification |
|---|---|---|---|
| W001 | [Walking in the sands](https://commons.wikimedia.org/wiki/File:Walking_in_the_sands.webm) | sgu18ify, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | The same source recording supplied classification clip W007. Classification W001 is a different KTH recording. |
| J001 | [Conditioning Drill 1: Power Jump](https://commons.wikimedia.org/wiki/File:Conditioning_Drill_1-_Power_Jump.webm) | Army Combat Fitness Test / U.S. Army, [Public domain in the United States (U.S. Army official work)](https://commons.wikimedia.org/wiki/Template:PD-USArmy) | The classifier used a shorter, manually reviewed continuous interval from this source. |
| S001 | [Basic single leg squat](https://commons.wikimedia.org/wiki/File:Basic_single_leg_squat.webm) | RickyBennison, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | This single-leg movement was excluded from classification. Classification S001 is a bilateral squat from MM-Fit workout 19. |

The pilot extracted and processed 3D landmarks. Only its aggregate evaluation tables are included here. Retain the credits above when reusing this work. The original pilot's adapted motion data and adapted visuals for *Basic single leg squat* are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Local restoration

Use originals only if you meet their terms. From KTH use `person01_walking_d1_uncomp.avi`, `person04_walking_d1_uncomp.avi` and `person09_walking_d1_uncomp.avi`. From the authorized REHAB26 videos archive choose the exercise 6, camera 2 MP4 with SHA-256 `3d9db8de4a034072ebda67c7e3965b1c056f2df9ce61748cc07268e00430b564`. To identify the file without publishing its participant token, run `Get-ChildItem -Recurse -Filter '*cam2.mp4' | Get-FileHash` in the extracted exercise 6 folder. Copy that member as `private/sources/rehab.mp4`. See the README.

## Modifications and distribution

MediaPipe derived hip-relative XYZ coordinates with Y inverted, visibility, observed masks, timestamps and frame rates. The pose files cover approved intervals only. Class labels, split metadata and analysis were added. Keep the source credits and applicable attribution terms with derived material. The original recordings, participant names, videos, instructor materials and private reconstruction files are excluded.

This repository omits all model weights because their public redistribution has not been confirmed. No blanket license is asserted over third-party content.
