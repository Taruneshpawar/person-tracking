# Continuation Notes

These notes are for the next developer continuing from the current project state.

## Current Best Starting Point

Start by running the live demo with the existing checkpoint:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5
```

Then run a short logged demo:

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --max-frames 300 --output "outputs\pose_anomaly\phone_test_300.mp4" --log-csv "outputs\pose_anomaly\phone_test_300.csv"
```

## Do Not Change These Unless Starting A New Experiment

- `checkpoints\pose_anomaly\best_model.pth`
- `checkpoints\pose_anomaly\threshold.json`
- normalization logic in `scripts\normalize_pose_sequences.py`
- runtime normalization in `anomaly\preprocess.py`
- prediction logic in `anomaly\inference.py`

If any of these change, rerun evaluation and update the docs.

## Safe Areas To Improve Next

### 1. Tracking

Current person continuity is simple. The highest-value improvement is adding proper tracking.

Recommended:

- integrate ByteTrack or a lightweight tracker.
- keep track IDs stable across frames.
- reject windows with identity switches.
- log tracking failures.

Avoid silently switching people in a 30-frame sequence.

### 2. More Realistic Data

The current POC uses a small subset of a public suspicious behavior dataset.

For a better industry demo:

- collect real shop-like normal walking/browsing/standing/reaching behavior.
- include camera angles similar to the final deployment.
- include normal object handling so the model does not mark every reach as suspicious.
- keep source-video-level train/val/test splits.

### 3. Better Evaluation

Add:

- per-class confusion reports.
- per-video timelines of anomaly score.
- threshold sensitivity sweep.
- false-negative inspection clips.
- false-positive inspection clips.

### 4. Final Classifier

The anomaly model should remain an anomaly gate.

A final shoplifting/concealment model can later use:

- anomaly score history.
- pose features.
- wrist-to-torso diagnostics.
- object/person context from another teammate's detector.
- temporal classifier over proposed suspicious segments.

## Files To Check Before Continuing

```text
demo\webcam_pose_anomaly.py
anomaly\inference.py
anomaly\model.py
anomaly\flow.py
anomaly\preprocess.py
scripts\normalize_pose_sequences.py
data\pose_sequences_poc\processing_report.json
data\pose_sequences_poc\normalization_report.json
outputs\pose_anomaly\evaluation.json
outputs\pose_anomaly\video_level_predictions.csv
```

## Useful Existing Outputs

```text
outputs\pose_anomaly\demo_normal_walking.mp4
outputs\pose_anomaly\demo_suspicious_shoplifting.mp4
outputs\pose_anomaly\phone_test.mp4
outputs\pose_anomaly\phone_test.csv
outputs\pose_anomaly\webcam_demo_test.mp4
```

Some of these may be absent if the project was shared through Git only. They are generated outputs and may be ignored by `.gitignore`.

## Sharing Warning

The following are ignored by `.gitignore`:

```text
outputs/
*.npy
checkpoints/
pose_dataset/
```

So a Git handoff alone may miss the trained model and sequence arrays.

Before handing off, verify these exist:

```powershell
Test-Path "checkpoints\pose_anomaly\best_model.pth"
Test-Path "checkpoints\pose_anomaly\threshold.json"
Test-Path "data\pose_sequences_poc\sequences_raw.npy"
Test-Path "data\pose_sequences_poc\sequences_normalized.npy"
```

## Presentation Summary

One clean way to explain the project:

```text
We use RTMPose to convert CCTV frames into 17-point human skeletons. A 30-frame pose sequence is normalized and passed into a compact ST-GCN plus normalizing-flow model trained only on normal motion. The model returns an anomaly score. Scores above a validation-derived threshold are shown as ANOMALOUS MOTION in the live demo. This is an anomaly gate, not the final theft classifier.
```

