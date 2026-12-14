# Piloo AI CCTV Pose Anomaly POC

This repository contains the current proof-of-concept pipeline for:

```text
camera/video
-> RTMPose pose estimation
-> COCO 17-keypoint pose sequence
-> pose normalization
-> STG-NF-style temporal pose anomaly detector
-> NORMAL / ANOMALOUS MOTION result
```

The live demo is already working for the assigned combined pipeline:

- Task 2: RTMPose Pose Estimation
- Task 4: STG-NF-style Pose Anomaly Detection

Do not retrain or reinstall by default. The current checkpoint and threshold are already present locally.

## Read This First

For a complete handoff, start here:

- [HANDOFF_FOR_NEXT_DEVELOPER.md](HANDOFF_FOR_NEXT_DEVELOPER.md)
- [docs/QUICKSTART_COMMANDS.md](docs/QUICKSTART_COMMANDS.md)
- [docs/PIPELINE_OVERVIEW.md](docs/PIPELINE_OVERVIEW.md)
- [docs/CONTINUATION_NOTES.md](docs/CONTINUATION_NOTES.md)
- [docs/UNIFIED_PIPELINE.md](docs/UNIFIED_PIPELINE.md) for the CCTV runner from shelf detection through scoring and local review

## Working Environment

The environment that was verified in this project is:

```text
C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe
```

Verified versions:

```text
Python environment: pyrack_pose
PyTorch: 2.1.0+cu121
OpenCV: 4.11.0
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 4GB Laptop GPU
```

If normal PowerShell points to the wrong Python, use the full interpreter path in the commands below.

## Main Live Demo

Phone camera is camera index 1:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5
```

Save video and CSV log:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --output "outputs\pose_anomaly\phone_test.mp4" --log-csv "outputs\pose_anomaly\phone_test.csv"
```

Auto-stop after 300 frames:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --max-frames 300 --output "outputs\pose_anomaly\phone_test_300.mp4" --log-csv "outputs\pose_anomaly\phone_test_300.csv"
```

## Important Artifacts

```text
checkpoints\pose_anomaly\best_model.pth
checkpoints\pose_anomaly\threshold.json
data\pose_sequences_poc\sequences_raw.npy
data\pose_sequences_poc\sequences_normalized.npy
data\pose_sequences_poc\metadata.csv
data\pose_sequences_poc\split_manifest.csv
outputs\pose_anomaly\evaluation.json
outputs\pose_anomaly\video_level_predictions.csv
```

Some generated artifacts are ignored by `.gitignore`, including `outputs/`, `*.npy`, and `checkpoints/`. If this project is shared as a folder, include those files manually. If shared through Git, add a release bundle or separate drive link for the checkpoint, NumPy data, and demo outputs.

## Keypoint Format

Each pose has:

```text
shape: (17, 3)
value: [x, y, confidence]
```

Each sequence has:

```text
shape: (30, 17, 3)
```

The 17 COCO keypoints are:

```text
0 nose
1 left_eye
2 right_eye
3 left_ear
4 right_ear
5 left_shoulder
6 right_shoulder
7 left_elbow
8 right_elbow
9 left_wrist
10 right_wrist
11 left_hip
12 right_hip
13 left_knee
14 right_knee
15 left_ankle
16 right_ankle
```

## Current Model Status

The anomaly detector was trained only on normal pose sequences from real videos. It is an anomaly gate, not the final shoplifting or concealment classifier.

Current held-out sequence-level metrics:

```text
AUROC: 0.9779
AUPRC: 0.9958
Precision: 1.0000
Recall: 0.9128
F1: 0.9544
Confusion matrix: TN=39, FP=0, FN=17, TP=178
```

Current video-level check:

```text
Normal videos: 4/4 predicted NORMAL
Suspicious videos: 10/10 predicted ANOMALOUS
```

## What Not To Do Accidentally

- Do not use the random COCO image dataset to train the temporal anomaly model.
- Do not fine-tune RTMPose unless that becomes a separate planned task.
- Do not retrain the anomaly model unless you are intentionally starting a new experiment.
- Do not replace the trained STG-NF-style model with wrist/torso heuristics.
- Do not delete source datasets or generated POC artifacts without making a backup.

