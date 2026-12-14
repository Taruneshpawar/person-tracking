# Handoff For Next Developer

This file is the main continuation guide for the Piloo AI CCTV pose-anomaly POC.

## 1. Project Goal

The project proves this pipeline:

```text
real CCTV/video/webcam
-> RTMPose
-> one consistent person's 17 COCO keypoints
-> 30-frame temporal pose sequence
-> normalization
-> STG-NF-style pose anomaly detector
-> anomaly score
-> NORMAL / ANOMALOUS MOTION
```

The anomaly detector is only an anomaly gate. It is not the final shoplifting/concealment classifier.

## 2. Current Status

The combined Task 2 + Task 4 live demo works.

Verified components:

- RTMPose image inference works.
- RTMPose video inference works.
- Real video pose sequence extraction works.
- Raw sequence shape is `(N, 30, 17, 3)`.
- Pose normalization works and is reused by training and live inference.
- STG-NF-style anomaly model was trained on normal sequences only.
- Threshold was selected from normal validation scores.
- Recorded-video demo works.
- Webcam/phone-camera demo works.
- CSV logging and graceful shutdown were added to the live demo.

## 3. Correct Python Environment

Use this interpreter:

```text
C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe
```

Do not use:

```text
C:\Users\shrey\AppData\Local\Programs\Python\Python313\python.exe
```

That Python has been observed to have CPU-only PyTorch and missing OpenCV.

Verify the correct environment:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -c "import sys, cv2, torch; print('python:', sys.executable); print('cv2:', cv2.__version__); print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

Expected:

```text
cv2: 4.11.0
torch: 2.1.0+cu121
cuda: True
gpu: NVIDIA GeForce RTX 3050 4GB Laptop GPU
```

## 4. Repository Map

```text
anomaly/
  dataset.py              Dataset loading for normalized pose sequences.
  diagnostics.py          Extra motion diagnostics used for cheap live logging.
  evaluate.py             Sequence-level model evaluation.
  flow.py                 RealNVP-style normalizing flow.
  inference.py            Runtime anomaly scorer.
  metrics.py              Evaluation metrics.
  model.py                ST-GCN-style temporal pose encoder plus flow.
  preprocess.py           Runtime import path for pose normalization.
  skeleton.py             COCO skeleton definitions.
  test_inference_repro.py Inference reproducibility check.
  train.py                Training script.
  video_level.py          Aggregates sequence predictions into video-level results.

demo/
  webcam_pose_anomaly.py  Main live/recorded-video demo.

pose_anomaly_poc/
  check_env.py            Environment and CUDA checks.
  check_dataset.py        Old COCO pose dataset structure check.
  constants.py            COCO keypoint constants.
  dataset.py              COCO-format dataset helpers.
  draw.py                 Skeleton drawing helpers.
  extract_video.py        RTMPose video/keypoint extraction.
  make_sequence_previews.py Preview generator for pose sequences.
  rtmpose_infer.py        RTMPose/MMPose wrapper.
  run_image.py            Single-image RTMPose test.
  runtime.py              Runtime helpers.
  sequence.py             Sequence construction helpers.
  video_dataset_poc.py    Real video dataset inspection and POC extraction.

scripts/
  normalize_pose_sequences.py Normalizes raw pose sequences and creates report.

data/
  pose_sequences_poc/     Generated raw/normalized real-video pose sequence dataset.

checkpoints/
  pose_anomaly/           Trained anomaly checkpoint and threshold.

outputs/
  pose_anomaly/           Evaluation files, demo outputs, CSV logs.

video_dataset/
  dataset-video-split/    Human Activity & Suspicious Behavior video dataset.

pose_dataset/
  Old COCO pose image dataset. Do not use it for anomaly training.
```

## 5. Datasets

### Real Video Dataset

Path:

```text
C:\VIT COLLEGE\pyrack_shreyas\video_dataset\dataset-video-split
```

This is the dataset used for temporal anomaly work.

Observed layout:

```text
dataset-video-split/
  train/
  valid/
  test/
  lable.txt
  train.txt
  valid.txt
  test.txt
```

Discovered total:

```text
1,334 mp4 videos
approximately 6.05 GiB
```

The POC subset used these classes:

```text
NORMAL:
  Walking
  Standing_Still
  Sitting
  Walking_While_Using_Phone

SUSPICIOUS:
  Shoplifting
  Stealing
```

Selection:

```text
5 videos per selected class
30 total selected videos
fixed seed: 42
```

### Old COCO Pose Dataset

Path:

```text
pyrack_shreyas\pose_dataset
```

This was prepared for RTMPose/MMPose pose work only. It is random/non-temporal image data.

Do not use this dataset to train the temporal anomaly detector.

## 6. Generated Pose Sequence Dataset

Raw sequence file:

```text
data\pose_sequences_poc\sequences_raw.npy
```

Normalized sequence file:

```text
data\pose_sequences_poc\sequences_normalized.npy
```

Metadata:

```text
data\pose_sequences_poc\metadata.csv
data\pose_sequences_poc\split_manifest.csv
data\pose_sequences_poc\processing_report.json
data\pose_sequences_poc\normalization_report.json
```

Final raw shape:

```text
(393, 30, 17, 3)
```

Class counts:

```text
normal sequences: 198
suspicious sequences: 195
```

Split:

```text
train: 12 normal videos, 120 sequences
val: 4 normal videos, 39 sequences
test normal: 4 videos, 39 sequences
test suspicious: 10 videos, 195 sequences
```

The split is source-video-level, so the same video is not shared between train/val/test.

## 7. Keypoint Format

Each frame pose:

```text
(17, 3)
```

Values:

```text
[x, y, confidence]
```

Each model input sequence:

```text
(30, 17, 3)
```

COCO keypoint order:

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

## 8. Person Selection And Tracking

The current POC does not use ByteTrack.

Strategy:

- Select a primary person.
- Prefer the largest person when starting.
- Maintain consistency with simple bounding-box/position continuity.
- Reject unreliable sequences instead of silently stitching unrelated people.

The live demo should be treated as a primary-person demo, not a production multi-person tracker.

## 9. Missing Detections

The sequence generation tracks failed frames and rejects unreliable sequences.

The live demo keeps a 30-frame rolling buffer and only scores when enough frames are available.

Missing or low-confidence pose data is handled by the existing extraction and normalization code. Do not replace this with random filling.

## 10. Normalization

Normalization lives in:

```text
scripts\normalize_pose_sequences.py
anomaly\preprocess.py
```

Important behavior:

- Confidence threshold: `0.25`
- Center priority: hip midpoint, then shoulder midpoint, then confident-joint bounding-box center.
- Scale priority: torso distance, shoulder width, hip width, then bounding-box extent.
- Low-confidence joints are excluded from center/scale.
- Normalized x/y for low-confidence joints are set to 0.
- Confidence values are retained.

Do not change normalization without retraining and revalidating the model.

## 11. Model

Checkpoint:

```text
checkpoints\pose_anomaly\best_model.pth
```

Threshold:

```text
checkpoints\pose_anomaly\threshold.json
```

Architecture summary:

- Compact ST-GCN-style pose encoder.
- 3 ST-GCN blocks: `3 -> 32 -> 64 -> 128`.
- Global pooling.
- 64-dimensional embedding.
- 4-layer RealNVP-style normalizing flow.
- Approximately 236,672 trainable parameters.

Training:

- Trained on normal train sequences only.
- CUDA was used.
- Batch size: 16.
- Early stopped at epoch 10.
- Best epoch: 3.
- Best validation NLL: 28.6536.

Threshold:

- 95th percentile of normal validation scores.
- Current threshold: approximately `35.5992`.

## 12. Current Evaluation

Sequence-level metrics:

```text
normal mean score: 28.7212
normal median score: 29.6139
suspicious mean score: 64.4388
suspicious median score: 57.9291
AUROC: 0.9779
AUPRC: 0.9958
precision: 1.0000
recall: 0.9128
F1: 0.9544
confusion: TN=39, FP=0, FN=17, TP=178
```

Files:

```text
outputs\pose_anomaly\evaluation.json
outputs\pose_anomaly\predictions.csv
outputs\pose_anomaly\score_distribution.png
```

Video-level results:

```text
normal videos: 4/4 predicted NORMAL
suspicious videos: 10/10 predicted ANOMALOUS
normal mean video score: 28.69
suspicious mean video score: 68.45
normal average percent above threshold: 0%
suspicious average percent above threshold: 94.1%
```

File:

```text
outputs\pose_anomaly\video_level_predictions.csv
```

## 13. Live Demo

Main file:

```text
demo\webcam_pose_anomaly.py
```

Supported arguments:

```text
--source
--checkpoint
--threshold
--device
--inference-stride
--output
--max-frames
--no-display
--bbox-threshold
--keypoint-threshold
--log-csv
```

Behavior:

- Reads webcam or video.
- Runs RTMPose.
- Selects one primary person.
- Keeps a rolling 30-frame pose buffer.
- Runs anomaly inference every `--inference-stride` frames.
- Uses the trained model score and saved threshold.
- Shows `POSE STATUS: NORMAL` or `POSE STATUS: ANOMALOUS MOTION`.
- Optionally writes an annotated output video.
- Optionally writes CSV inference logs continuously.
- Handles Q, Ctrl+C, max frames, video EOF, and normal exit.

CSV columns:

```text
timestamp
frame_number
raw_anomaly_score
smoothed_anomaly_score
threshold
prediction
buffer_size
inference_ms
min_wrist_torso_distance
mean_wrist_torso_distance
wrist_toward_torso_delta
fraction_frames_wrist_near_torso
wrist_approach_withdraw_cycles
```

The wrist/torso diagnostics are cheap diagnostics only. They do not replace the trained anomaly model.

## 14. Main Commands

Live phone camera:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5
```

Live phone camera with saved video and CSV:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --output "outputs\pose_anomaly\phone_test.mp4" --log-csv "outputs\pose_anomaly\phone_test.csv"
```

Auto-stop after 300 frames:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --max-frames 300 --output "outputs\pose_anomaly\phone_test_300.mp4" --log-csv "outputs\pose_anomaly\phone_test_300.csv"
```

Recorded video:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source "C:\path\to\video.mp4" --inference-stride 5 --output "outputs\pose_anomaly\recorded_demo.mp4" --log-csv "outputs\pose_anomaly\recorded_demo.csv"
```

Help:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --help
```

## 15. Files To Share With The Next Developer

If sharing by zip/folder, include the whole project folder.

Make sure these ignored artifacts are included:

```text
checkpoints\pose_anomaly\best_model.pth
checkpoints\pose_anomaly\threshold.json
data\pose_sequences_poc\sequences_raw.npy
data\pose_sequences_poc\sequences_normalized.npy
data\pose_sequences_poc\metadata.csv
data\pose_sequences_poc\split_manifest.csv
outputs\pose_anomaly\evaluation.json
outputs\pose_anomaly\predictions.csv
outputs\pose_anomaly\video_level_predictions.csv
outputs\pose_anomaly\score_distribution.png
```

If sharing by Git, these may not be committed because `.gitignore` excludes generated artifacts. Put them in a drive link or release bundle.

## 16. Recommended Next Work

Good next steps:

1. Improve person identity continuity with ByteTrack or a lightweight tracker.
2. Collect more real shop/CCTV-like normal behavior.
3. Retrain only after adding data or changing normalization/model architecture.
4. Add a separate final concealment/shoplifting classifier after the anomaly gate.
5. Create clearer project reports and demo videos for presentation.

Do not jump straight to retraining unless there is a reason, because the current checkpoint is already working for the POC.

