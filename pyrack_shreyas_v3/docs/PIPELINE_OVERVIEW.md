# Pipeline Overview

This document explains how the current system works end to end.

## 1. High-Level Flow

```text
camera/video frame
-> RTMPose detection and keypoint estimation
-> selected primary person
-> raw COCO pose [x, y, confidence]
-> 30-frame rolling window
-> pose normalization
-> ST-GCN-style encoder
-> RealNVP-style flow
-> negative log likelihood anomaly score
-> threshold comparison
-> NORMAL / ANOMALOUS MOTION
```

## 2. RTMPose Stage

Code:

```text
pose_anomaly_poc\rtmpose_infer.py
pose_anomaly_poc\extract_video.py
demo\webcam_pose_anomaly.py
```

Output per detected person:

```text
(17, 3)
```

Value format:

```text
[x, y, confidence]
```

RTMPose is not fine-tuned in this POC. It uses pretrained MMPose RTMPose.

## 3. Person Selection

The current system selects one primary person.

For the POC:

- largest person is used when initializing selection.
- simple continuity logic is used across frames.
- ByteTrack is not implemented yet.

This is acceptable for a small demo but should be improved before a serious multi-person CCTV deployment.

## 4. Sequence Construction

The anomaly model input is a 30-frame temporal pose sequence:

```text
(30, 17, 3)
```

The live demo uses a rolling buffer:

```text
deque(maxlen=30)
```

Inference runs every `--inference-stride` frames. The commonly used value is:

```text
--inference-stride 5
```

## 5. Normalization

Training and live inference use the same normalization.

Code:

```text
scripts\normalize_pose_sequences.py
anomaly\preprocess.py
```

This matters: changing normalization without retraining invalidates the current checkpoint.

Normalization details:

- Confidence threshold: `0.25`
- Center uses hip midpoint when reliable.
- Shoulder midpoint is fallback.
- Confident-joint bounding-box center is final fallback.
- Scale uses torso distance first.
- Shoulder width, hip width, and bounding-box extent are fallbacks.
- Low-confidence joints get normalized x/y set to `0`.
- Confidence is retained as the third value.

## 6. Anomaly Model

Code:

```text
anomaly\model.py
anomaly\flow.py
anomaly\inference.py
```

Architecture:

```text
input: (30, 17, 3)
ST-GCN block 1: 3 -> 32
ST-GCN block 2: 32 -> 64
ST-GCN block 3: 64 -> 128
global pooling
embedding: 64
RealNVP flow: 4 layers
output: anomaly score
```

The model estimates how normal a pose sequence is. Higher score means more anomalous.

## 7. Thresholding

Threshold file:

```text
checkpoints\pose_anomaly\threshold.json
```

Current threshold:

```text
35.5992 approximately
```

Method:

```text
95th percentile of normal validation anomaly scores
```

Live prediction:

```text
score <= threshold: NORMAL
score > threshold: ANOMALOUS MOTION
```

The demo also smooths recent scores for display stability.

## 8. Live Demo Output

The display overlays:

- selected person's skeleton
- pose buffer progress
- anomaly score
- threshold
- pose status
- basic timing

The CSV log writes one row per anomaly inference event, not one row per video frame.

## 9. What The Model Is Not

The current model is not a complete theft/shoplifting classifier.

It detects pose/motion anomaly compared with normal training motion. A proper final product should add a second stage, for example:

```text
anomaly gate
-> suspicious segment proposal
-> concealment/shoplifting classifier
-> final event decision
```

