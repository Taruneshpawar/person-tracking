# Person Tracking and Shoplifting-Concealment Detection

This project combines person detection and re-identification, pose estimation,
pose-motion anomaly detection, shelf interaction logic, whole-video
concealment classification, event recording, and a local review interface.

The main integrated implementation is in `pyrack_shreyas_v3/`. The file
`person_tracking_reid.py` at the workspace root is the standalone person
tracking and Re-ID module.

## End-to-End Pipeline

```text
Video / RTSP / webcam
        |
        v
RF-DETR person detection
        |
        v
ByteTrack + OSNet Re-ID --> stable person ID
        |
        v
RTMPose --> 17 COCO keypoints per tracked person
        |
        v
Shelf + pose/trajectory rules --> suspicious event proposal
        |
        v
Five-second pre/post trigger clip
        |
        v
VideoMAE concealment classifier + pose evidence fusion
        |
        v
Annotated output, JSONL telemetry, event review, SQLite decisions
```

The trained pose-anomaly checkpoint is already included. Do not retrain or
replace it unless a new dataset or deliberate model experiment is planned.

## Repository Layout

```text
person tracking (NEW)/
|-- person_tracking_reid.py       Standalone RF-DETR/ByteTrack/OSNet module
|-- requirements.txt              Standalone tracking dependencies
|-- run_full_project.ps1          Top-level Windows launcher
|-- test_video.mp4                Example root-level input
|-- tracking_result.mp4           Example tracking output
|-- tracking_results.json         Example tracking metadata
|
`-- pyrack_shreyas_v3/
    |-- run_full_project.py        Runs pipeline + whole-video VideoMAE
    |-- run_full_project.ps1       Project-local Windows launcher
    |-- run_pipeline.py            Tracking, pose, events, and review runner
    |-- requirements-tracking-pose.txt
    |-- requirements-videomae.txt
    |-- requirements-windows-cu121.txt
    |-- anomaly/                   ST-GCN/RealNVP pose anomaly implementation
    |-- checkpoints/pose_anomaly/  Trained anomaly model and threshold
    |-- demo/                      Webcam/recorded pose-anomaly demo
    |-- models/                    RTMPose, RF-DETR, VideoMAE, shelf models
    |-- phase456/                  Shelf, trajectory, trigger, and event logic
    |-- videomae/                  VideoMAE training/inference and review
    |-- config/                    Unified runtime configuration example
    |-- docs/                      Technical pipeline documentation
    |-- input/                     Recorded test videos
    `-- outputs/                   Generated videos, telemetry, events, reviews
```

Large model files and virtual environments are local runtime dependencies.
Keep them with the project or restore them before running.

## Requirements

The integrated project uses two separate Python environments:

1. **Tracking and pose environment**: Python 3.10, PyTorch, RF-DETR,
   supervision/ByteTrack, torchreid, ONNX Runtime, and RTMPose dependencies.
2. **VideoMAE environment**: a compatible Transformers/PyTorch environment
   for the checkpoint under `models/videomae_mnnit_v1-.../`.

The repository includes project-local environments in `.venv/` and
`.cache/videomae-venv/`. For a fresh machine, create these environments
explicitly instead of relying on those paths.

### Tracking Environment

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
py -3.10 -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-tracking-pose.txt
```

The project is designed for CUDA 12.1, but CPU execution is supported by the
runner with `--device cpu`.

### VideoMAE Environment

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
py -3.10 -m venv .cache\videomae-venv
& ".cache\videomae-venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements-videomae.txt
```

VideoMAE inference must use `transformers==5.22.0` with the included MNNIT
checkpoint. Other versions may load silently but produce invalid predictions.

Verify the Python environments and CUDA:

```powershell
& ".\.venv\Scripts\python.exe" -c "import sys, torch, cv2; print(sys.executable); print(torch.__version__, torch.cuda.is_available(), cv2.__version__)"
& ".\.cache\videomae-venv\Scripts\python.exe" -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

## Required Models

Confirm these paths exist before running the integrated pipeline:

```text
pyrack_shreyas_v3\models\rtmpose\rtmpose-m.onnx
pyrack_shreyas_v3\checkpoints\pose_anomaly\best_model.pth
pyrack_shreyas_v3\checkpoints\pose_anomaly\threshold.json
pyrack_shreyas_v3\models\videomae_mnnit_v1-20261104T185742Z-1-001\
pyrack_shreyas_v3\rf-detr-base.pth
```

Grounding DINO and SAM 2.1 models may be local snapshots or downloaded from
their configured Hugging Face repositories when first used.

## Quick Start: Full Pipeline

Run the top-level PowerShell wrapper from the workspace root:

```powershell
cd "C:\path\to\person tracking (NEW)"
.\run_full_project.ps1 `
  -Source "pyrack_shreyas_v3\input\test_video.mp4" `
  -Device cpu `
  -Threshold 0.5
```

Set `-OutputVideo` to choose a destination:

```powershell
.\run_full_project.ps1 `
  -Source "pyrack_shreyas_v3\input\test_video.mp4" `
  -OutputVideo "pyrack_shreyas_v3\outputs\unified\test_processed.mp4" `
  -Device cpu
```

If both project-local environments are present, the full pipeline can also be
run directly:

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
.\.venv\Scripts\python.exe run_full_project.py `
  --source input\test_video.mp4 `
  --device cpu `
  --threshold 0.5 `
  --process-fps 5
```

The full runner:

1. runs tracking and pose extraction;
2. writes processed and alert videos;
3. runs the whole-video VideoMAE worker;
4. prints a `CONCEALMENT DETECTED` or `NORMAL` result.

## Pipeline Runner

For tracking, pose telemetry, shelf triggering, events, and local review without
the final whole-video wrapper, run:

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
.\.venv\Scripts\python.exe run_pipeline.py `
  --source input\test_video.mp4 `
  --allow-no-shelves `
  --process-fps 5 `
  --max-frames 300 `
  --output-video outputs\unified\test.mp4 `
  --output-jsonl outputs\unified\test.jsonl `
  --device cpu
```

`--allow-no-shelves` is suitable only for smoke tests. Production concealment
triggers require calibrated shelf zones or automatic shelf detection.

### Automatic Shelf Detection

```powershell
.\.venv\Scripts\python.exe run_pipeline.py `
  --source input\test_video.mp4 `
  --camera-id test_camera `
  --auto-shelves `
  --process-fps 5 `
  --output-video outputs\unified\test_auto_shelves.mp4 `
  --device cpu
```

Automatic mode uses Grounding DINO and SAM 2.1. Accepted polygons are cached
under `outputs/unified/shelf_cache/` and should be refreshed whenever the
camera position or resolution changes.

### Manual Shelf Calibration

```powershell
.\.venv\Scripts\python.exe -m phase456.configure_shelves `
  --source input\test_video.mp4 `
  --output phase456\my_camera_shelves.json
```

Then run with the calibrated zones:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py `
  --source input\test_video.mp4 `
  --camera-id test_camera `
  --shelves phase456\my_camera_shelves.json `
  --shelf-camera test_camera `
  --trigger-config phase456\config.example.json `
  --device cpu `
  --display
```

Press `Q` to stop or `R` to open the review page while display mode is active.

## Pose-Anomaly Webcam Demo

Run the existing 30-frame RTMPose anomaly demo:

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
.\.venv\Scripts\python.exe -m demo.webcam_pose_anomaly `
  --source 1 `
  --inference-stride 5 `
  --output outputs\pose_anomaly\phone_test.mp4 `
  --log-csv outputs\pose_anomaly\phone_test.csv
```

Use `--source 0` for another webcam or a video file for `--source`. Press `Q`
to exit.

## Standalone Person Tracking/Re-ID Module

The root-level module is useful for integrating RF-DETR tracking into another
application:

```python
import cv2
from person_tracking_reid import PersonTracker

capture = cv2.VideoCapture("test_video.mp4")
fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))

tracker = PersonTracker(fps=fps, frame_width=width)
frame_number = 0

while True:
    ok, frame = capture.read()
    if not ok:
        break

    people = tracker.process_frame(frame, frame_number)
    frame_number += 1
```

Each returned person is shaped as:

```json
{
  "stable_id": 7,
  "bbox": [412, 88, 501, 310],
  "confidence": 0.94,
  "class_name": "person",
  "frame_number": 44,
  "timestamp_sec": 1.76,
  "center": [456.5, 199.0]
}
```

Create one `PersonTracker` instance per video or camera stream. Stable IDs are
best-effort rather than guaranteed identities, particularly after long
occlusions or for overhead/top-down views.

## Configuration

The integrated runner accepts `--runtime-config`:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py `
  --runtime-config config\unified_pipeline.example.json `
  --source input\test_video.mp4 `
  --device cpu
```

Explicit command-line arguments override JSON values. Relative paths are
resolved from the directory from which the command is launched.

Key settings:

| Setting | Purpose |
|---|---|
| `--process-fps` | Subsample processing while preserving source-video timestamps |
| `--device` | `cpu` or `cuda` for the tracking/pose pipeline |
| `--detection-threshold` | RF-DETR confidence threshold |
| `--pre-trigger-seconds` | Frames retained before a rising-edge trigger |
| `--post-trigger-seconds` | Frames retained after a rising-edge trigger |
| `--review-threshold` | VideoMAE concealment review threshold |
| `--review-min-pose-score` | Minimum pose-evidence score for human review |
| `--retry-failed-scoring` | Retry event clips that exhausted scoring attempts |

## Outputs

Common generated locations:

```text
outputs/
|-- unified/
|   |-- *_processed.mp4
|   |-- *_concealment_alert.mp4
|   |-- *.jsonl
|   |-- shelf_cache/
|   `-- events/
|-- videomae_output/
|   |-- *.summary.json
|   |-- concealment/
|   `-- non-concealment/
|-- pose_anomaly/
|   |-- evaluation.json
|   |-- video_level_predictions.csv
|   `-- demo videos/logs
`-- sample_val_clip.mp4
```

Telemetry JSONL contains stable person IDs, bounding boxes, skeleton or pose
quality, trigger state, trigger reasons, and rising-edge events. Event metadata
and model sidecars are stored next to finalized event clips.

Open the local review page after scoring:

```powershell
cd "C:\path\to\person tracking (NEW)\pyrack_shreyas_v3"
.\.venv\Scripts\python.exe -m videomae.review `
  --events-dir outputs\unified\events
```

Reviewer decisions are persisted in `review.sqlite3` below the selected event
directory.

## Pose-Anomaly Model Status

The included pose anomaly model is trained only on normal pose sequences. It is
an anomaly gate, not a standalone shoplifting classifier.

The current held-out sequence metrics are:

```text
AUROC: 0.9779
AUPRC: 0.9958
Precision: 1.0000
Recall: 0.9128
F1: 0.9544
```

The live pipeline combines this evidence with shelf interaction and the
whole-video VideoMAE result. Thresholds and trajectory rules should be
calibrated with labelled footage from the target camera.

## Troubleshooting

### Wrong Python is selected

Use the environment interpreter explicitly:

```powershell
& ".\.venv\Scripts\python.exe" -c "import sys; print(sys.executable)"
```

### ONNX Runtime or CUDA is unavailable

Use `--device cpu`. For CUDA, verify that the selected PyTorch build and GPU
driver support the configured CUDA runtime.

### RTMPose model is missing

Confirm `models\rtmpose\rtmpose-m.onnx` exists. Do not replace it without
revalidating the pose wrapper.

### Shelf detection does not trigger

- recalibrate shelves after changing the camera or resolution;
- verify the shelf camera key;
- confirm `--trigger-config` is the intended JSON file;
- use `--allow-no-shelves` only for smoke testing;
- use `--display` to inspect the computed zones and evidence.

### VideoMAE scores are invalid or load warnings appear

Use `.cache\videomae-venv\Scripts\python.exe` and
`transformers==5.22.0`. The full runner may be configured to discover this
environment automatically at `.cache\videomae-venv\Scripts\python.exe`.

### The project was moved to a new Windows path

Update the commands and replace hard-coded paths in environment-specific
scripts or configuration files. Shell scripts use the project relative to
their own location.

## Documentation

Detailed handoff and implementation notes are in
`pyrack_shreyas_v3/docs/` and the project handoff files:

- `pyrack_shreyas_v3/README.md`
- `pyrack_shreyas_v3/docs/UNIFIED_PIPELINE.md`
- `pyrack_shreyas_v3/docs/QUICKSTART_COMMANDS.md`
- `pyrack_shreyas_v3/docs/PIPELINE_OVERVIEW.md`
- `pyrack_shreyas_v3/HANDOFF_FOR_NEXT_DEVELOPER.md`
- `pyrack_shreyas_v3/TRACKING_POSE_HANDOFF.md`
- `pyrack_shreyas_v3/NEXT_DEVELOPER_VIDEOMAE_HANDOFF.txt`
