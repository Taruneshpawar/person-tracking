# Unified CCTV review pipeline

`run_pipeline.py` handles shelf detection, tracking, candidate recording, scoring, and local review.

```text
CCTV file / webcam / RTSP
  -> RF-DETR person detector
  -> ByteTrack + OSNet Re-ID stable person_id
  -> RTMPose for every tracked box
  -> independent Phase 4--6 state for each person_id
  -> raw candidate MP4 and event metadata
  -> background VideoMAE inference and pose/VideoMAE fusion
  -> local review list and optional annotated video
```

The tracker creates the identity; pose estimation never invents an ID. Each
tracked ID gets a separate wrist history and trigger state. If an ID is missing
for a frame, its evidence is cleared so old wrist motion cannot be joined to a
later unrelated observation.

## Before running

Use the compatible Python 3.10 environment described in
`requirements-tracking-pose.txt`. It includes `onnxruntime-gpu`, which lets the
RTMPose wrapper use CUDA when available and fall back to CPU otherwise. The
system Python in this workspace is not the project runtime. Verify the model
exists at `models/rtmpose/rtmpose-m.onnx`.

For manual calibration, create a shelf polygon file.

```powershell
python -m phase456.configure_shelves --source 0 --output phase456/my_camera_shelves.json
```

Do not reuse shelf polygons after changing the camera viewpoint, resolution, or
crop. The runner deliberately rejects a resolution mismatch.

## Set up the VideoMAE worker

Install PyTorch and `requirements-videomae.txt` in a Python environment separate
from tracking. Save it under `.cache/videomae-venv` for automatic discovery, or
pass its executable with `--videomae-python`. The runner checks the
Transformers version, device and checkpoint weights before opening the feed.

## Run with automatic shelf detection

Automatic mode uses Grounding DINO Tiny and box-prompted SAM 2.1 Tiny.
With the existing Python 3.10 tracking environment active, install the compatible
CPU runtime into project-local directories.

```powershell
python -m pip install --target .cache/shelf-runtime "transformers==4.57.6" "numpy==1.26.4"
python -m pip install --target .cache/shelf-torch --no-deps "torch==2.5.1" "torchvision==0.20.1"
python run_pipeline.py --source input/videomae_demo/negative_return_to_shelf.mp4.mp4 --auto-shelves --camera-id angled_aisle --process-fps 12 --post-trigger-seconds 1 --output-video outputs/unified/auto_aisle.mp4
```

The runner looks for Hugging Face model snapshots in `models/grounding-dino-tiny`
and `models/sam2.1-hiera-tiny` first. Otherwise, it fetches the models from the
Hub on first use. You can select alternate snapshot directories with
`--shelf-detector-model` and `--shelf-segmenter-model`. The runner uses the two
CPU targets above in a shelf subprocess. To choose another prepared runtime,
pass `--shelf-python`.

- Each scan samples four frames about one second apart and requires spatial
  agreement in at least three. A supplemental display prompt recovers
  freestanding displays using separate masks. The overlay labels each accepted
  polygon with its median detector score when available.
- A camera without an accepted or saved polygon shows `Shelf detection pending`.
  People are still tracked, and shelf-based triggers are paused.
- The runner saves the latest accepted polygons per source and camera ID under
  `outputs/unified/shelf_cache`. A refresh keeps the ID of a geometrically
  matching shelf. A scan with no accepted polygon retains the last saved zones.
  Use a new camera ID after repositioning a live camera.
- Refresh defaults to 3,600 seconds. For a recording, the interval uses video
  time. For a live source, it uses elapsed wall time. Add
  `--shelf-refresh-seconds 4` to test refresh quickly.
- Auto-mode telemetry includes wrist coordinates, shelf observations and
  debounced shelf entry and exit events under `shelf_detection`.

Model references [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
and [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny).

## Run a short smoke test

From `pyrack_shreyas_v3`:

```powershell
python run_pipeline.py --source input/videomae_demo/negative_return_to_shelf.mp4.mp4 --max-frames 27 --allow-no-shelves --output-video outputs/unified/smoke.mp4
```

This confirms detection, stable IDs, RTMPose, per-person telemetry, and output
writing. `--allow-no-shelves` is a technical smoke-test override; strict
concealment triggering is disabled without calibrated shelf zones.

## Processing at 5 FPS

For the mentor-recommended lower compute rate, add `--process-fps 5`.
The runner samples the source at approximately five frames per second while
retaining source-video time. Tracking, trigger timing, annotated output, and
event recording all use that effective rate. A five-second-before/five-second-
after event therefore contains about 50 frames rather than 240 frames from a
24-FPS source.

```powershell
python run_pipeline.py --source input/Trigger_pipeline_testing_video-2.mp4 --camera-id video_2 --shelves phase456/shelves.video_2_rectangles_v2.json --shelf-camera video_2 --process-fps 5 --events-dir D:\PyrackOutputs\events_5fps --output-jsonl D:\PyrackOutputs\video_2_5fps.jsonl --output-video D:\PyrackOutputs\video_2_5fps.mp4 --device cpu
```

## Run a calibrated camera

```powershell
python run_pipeline.py --source 0 --camera-id warehouse_01 --shelves phase456/my_camera_shelves.json --trigger-config phase456/config.example.json --output-video outputs/unified/warehouse_01.mp4 --display
```

For RTSP, pass the URL as the `--source` value. Use the actual source FPS when
available; the runner uses `30` only if OpenCV cannot report one.

## Configuration

`config/unified_pipeline.example.json` contains runner defaults. Supply it with
`--runtime-config config/unified_pipeline.example.json`; explicit command-line
arguments override values in that file. Keep relative paths relative to the
folder from which you start the command.

`phase456/config.example.json` controls pose quality, shelf debounce,
trajectory timing, and proximity thresholds. The final trigger requires the
ordered shelf entry -> shelf exit -> approach to waist/torso -> sustained
proximity trajectory. These values remain provisional and must be tuned using
labelled footage from that camera.

## Outputs

The runner creates a JSONL telemetry file in `outputs/unified/` unless
`--output-jsonl` is supplied. Each line is one tracked person in one frame and
contains camera ID, stable person ID, bounding box, pose quality, trigger score,
trigger reasons, and `trigger_rising_edge`.

When `--output-video` is supplied, the annotated video shows shelf zones,
stable person IDs, COCO-17 skeletons, and event status. It labels pose evidence
and VideoMAE concealment separately. Recent events remain visible after a
person leaves the frame. The recording holds the final event status at the end.

A `trigger_rising_edge` starts an event recorder that retains the five-second
pre-buffer, records the next five seconds, then finalizes one raw MP4 and JSON metadata file. The scoring worker
picks up the finalized event and saves `.videomae.json`, `.fusion.json`, and
`.scoring.json` beside it under the same event ID.

For a low-free-space C: drive, keep events on D::

```powershell
python run_pipeline.py --source input/trigger_pipeling_testin_video_1.mp4 --camera-id camera_01 --shelves phase456/shelves.camera_01.json --shelf-camera camera_01 --events-dir D:\PyrackOutputs\events --output-jsonl D:\PyrackOutputs\telemetry.jsonl --device cpu
```

Events are stored under `events/<camera_id>/person_<id>/`. Metadata includes
source timestamp, clip bounds, score/reasons, tracking confidence, and status.
If a video ends before the five-second post-trigger period, it is marked
`source_ended` rather than presented as a full event clip.

## Score and review events

`--review-threshold` defaults to the existing 0.50 calibration.
`--review-min-pose-score` defaults to 0.0. Fusion requests human review when both
scores meet their thresholds. Strict pose triggers in the current rule have a
pose evidence score of 1.0.

The local review page lists `Review requested` alerts with the camera, track,
event time, scores, trigger reason and clip. Press R in the annotated view or
open the printed loopback URL. Open or download the clip, then acknowledge or
dismiss the alert. Reviewer decisions persist in `review.sqlite3` at the top of
the events directory. Use this command to reopen the page after tracking stops.

```powershell
python -m videomae.review --events-dir outputs/unified/events
```

Incomplete clips keep their metadata and are excluded from scoring. The worker
retries recoverable failures and resumes finalized clips on restart.
`--retry-failed-scoring` retries events that previously exhausted their attempts.
Replaying score/fusion sidecars preserves the existing review status.
