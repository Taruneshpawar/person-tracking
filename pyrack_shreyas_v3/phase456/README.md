# Piloo Phase 4-6: continuation and implementation report

This is the current guide for the NEW pose movement pipeline. Root documentation
and existing docs describe the preserved legacy STG-NF experiment. They remain
unchanged and do not define the new trigger.

## Scope and audit

Only phase456/ and demo/phase456_demo.py were added. No existing source files,
model checkpoints, thresholds, normalizers, datasets or old demos were modified.
No packages were installed and no training was performed.

Read during audit: README.md, HANDOFF_FOR_NEXT_DEVELOPER.md, all three docs guides,
concelament.docx, distribution.docx, RTMPose wrapper, runtime, drawing, existing
webcam demo, legacy diagnostics, and normalization script.

Reused unchanged:
- pose_anomaly_poc/rtmpose_infer.py: RTMPoseEstimator and primary-person selection.
- pose_anomaly_poc/runtime.py: automatic CUDA selection through the wrapper.
- pose_anomaly_poc/draw.py and constants.py: COCO skeleton rendering.
- scripts/normalize_pose_sequences.py: midpoint helper only. No sequence
  normalization or legacy training normalizer is called by this new path.

Audit findings:
- Actual project directory is C:\VIT COLLEGE\pyrack_shreyas_v1. Old docs have stale paths.
- Existing demo imports anomaly.inference and preserves a pose buffer across
  missing detections. It is deliberately not imported by the new demo.
- Legacy diagnostics combine both wrists and assume low-confidence zero-filled
  joints are meaningful. They are unsuitable for independent wrist tracking.
- Existing selection is nearest-center with no persistent tracking ID.
- Installed MMPose 1.3.2 exposes the model through
  estimator._inferencer.inferencer.model, not .pose2d.model.
- MMPose produces benign registry-scope and torch.meshgrid warnings in the
  existing environment. Real inference still succeeds.
- New tracked-bbox inference reuses the loaded RTMPose model. The existing wrapper
  also initializes its existing detector; the core bbox method does not run it.

## Files and responsibilities

```text
phase456/
  __init__.py
  types.py                 Dataclasses and validated provisional configuration
  phase4_pose.py           Full-frame pose adapter and confidence handling
  pose_history.py          Bounded per-person/per-wrist history
  person_state.py          Shelf, movement, cooldown and person state
  shelf_zones.py           Config loading, frame-size guard and debounced geometry
  phase5_movement.py       Body references, wrist features and movement events
  phase6_trigger.py        Interpretable temporal rules
  pipeline.py              Integration API and stale-person cleanup
  config.example.json     All provisional tuning values
  shelves.example.json    Illustrative polygons; NOT calibrated for your camera
  configure_shelves.py     Optional interactive manual polygon picker
  test_pipeline.py        Deterministic rules and quality regression tests
  test_demo.py            Mocked camera and shutdown/logging tests
  README.md               This complete handoff report
demo/
  phase456_demo.py         New standalone adapter; existing demo remains intact
```

## Run commands

Use the verified existing environment. Activation is unnecessary with this path:

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas_v1"
$py = "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe"
& $py -m demo.phase456_demo --source 0
& $py -m demo.phase456_demo --source 1
```

Without shelf configuration, stable body proximity can still trigger. Shelf
conditions additionally require configured polygons or --demo-shelf-half.
Phone camera index 1 uses standard OpenCV; no Phone Link-specific code exists.

Recorded-video command using an existing local source:
```powershell
& $py -m demo.phase456_demo --source "video_dataset\dataset-video-split\test\Standing_Still_(112).mp4" --max-frames 45 --no-display
```

Choose shelf polygons for the actual camera:
```powershell
& $py -m phase456.configure_shelves --source 1 --output "phase456\phone_shelves.json"
```

Click vertices around a shelf in perimeter order. N finishes the shelf and begins
the next; S finishes the current polygon and saves all shelves; Backspace undoes
a vertex; Q cancels. The picker freezes one full frame and stores original image
pixel coordinates. It never overwrites an existing config. Use a new filename
when recalibrating. Keep the camera fixed and do not mirror/resize its input later.

Then run the complete configured path:
```powershell
& $py -m demo.phase456_demo --source 1 --shelves "phase456\phone_shelves.json" --config "phase456\config.example.json" --max-frames 300
```

Logs default to outputs\phase456\phase456_<UTC timestamp>.csv with a matching MP4.
To select a log destination, add --log-csv "outputs\phase456\phone_trial_01.csv".
Existing files are refused, preserving earlier trials. Q, Ctrl+C, max frames and
video EOF close capture/log and finalize the annotated session MP4. Use
--no-save-video to disable recording. This is full-session recording, not
pre/post-event buffering.

Unlimited phone-camera demo with a left-half shelf:

```powershell
& $py -m demo.phase456_demo --source 1 --demo-shelf-half left
```

## Phase 4 contract

Input: BGR frame ndarray (H,W,3), integer person_id, bounding box
[x1,y1,x2,y2] in original-frame pixels, optional frame_number and timestamp.
Timestamp is finite seconds and must strictly increase per person.

Output PoseResult:
person_id, frame_number, timestamp, bbox, keypoints (17,3) float32,
pose_valid, valid_joint_count. COCO17 order is unchanged; channels are
[x,y,confidence]. Unavailable x/y are NaN, never fabricated zero measurements.
A pose is valid with at least 8 finite joints meeting confidence >= 0.3.
Confidence above 1 is rejected as malformed. Individual missing wrists still
remain unavailable even if the overall pose is valid.

The tracked-bbox path passes the full image and xyxy box to MMPose
inference_topdown. Its affine transform already restores original coordinates.
No manual bbox offset is applied. Invalid/empty clipped boxes return invalid pose;
malformed boxes raise ValueError. bbox=None explicitly reports a missing person.

## Phase 5 features and quality

References:
- Waist: midpoint of both valid hips.
- Torso: midpoint between valid shoulder midpoint and hip midpoint.
- Head: mean of available nose/eye/ear points.
- Scale: shoulder midpoint to hip midpoint distance; shoulder width then hip width
  are fallbacks. No origin or unit-scale fallback is fabricated.
- Measurements requiring unavailable references stay NaN.
- Trajectory telemetry requires reliable hip AND shoulder references. OR
  conditions require a valid pose/wrist and their own available measurements.
- Relative motion history is cleared when torso references disappear, avoiding
  fabricated velocity when the scale fallback changes.

Each wrist independently exposes:
waist/torso normalized distance and pixel distance; head normalized distance;
body-relative velocity magnitude and x/y direction (scale units/second);
displacement across recent history; signed change rates for waist and torso;
recent minimum/mean waist distance; consecutive near-waist/near-torso counts;
observed shelf inside/outside, confirmed shelf ID, shelf stability, dwell frames,
elapsed dwell seconds, and recent shelf interaction.

Velocity uses (wrist - waist)/body_scale to reduce effects of whole-body walking.
History is capped at 30 processed samples, and is cleared across loss or a long gap.
No unrelated frames are joined. Unlike the old anomaly model, rules do not wait
for a fixed 30-frame tensor.

Movement events use LEFT_WRIST_ or RIGHT_WRIST_ prefixes:
ENTERED_SHELF, EXITED_SHELF, MOVING_TOWARD_WAIST, MOVING_AWAY_FROM_WAIST,
NEAR_WAIST, MOVING_TOWARD_TORSO, MOVING_AWAY_FROM_TORSO, NEAR_TORSO, NEAR_HEAD.
Every event retains person_id, wrist, frame number, timestamp and optional
shelf_id. Geometry events occur once per confirmed transition; movement/proximity
events are observations that may repeat each frame.

## Shelf configuration

```json
{
  "cameras": {
    "default": {
      "frame_size": [640, 480],
      "shelves": [
        {
          "shelf_id": "shelf_A",
          "polygon": [[20,100], [170,100], [170,300], [20,300]]
        }
      ]
    }
  }
}
```

Use --shelves PATH --camera default (or another configured camera key).
Polygons are simple perimeter-ordered full-frame pixels. Multiple shelves are
supported; if overlapping, the first matching shelf wins, so avoid overlap.
A resolution mismatch raises an error instead of silently moving the shelf.
Recalibrate whenever viewpoint, resolution or crop changes.
Boundary points count as inside; entry and exit require 3 consecutive observations.
Unknown wrists generate neither entry nor exit. Dwell time is elapsed time since
confirmed entry; debounce tolerates brief noisy boundary excursions.

## Phase 6 OR decision and telemetry

Final decision: stable IN_SHELF OR NEAR_TORSO OR NEAR_WAIST OR NEAR_HEAD,
independently for each wrist and person. Each condition requires BOTH 5 consecutive
processed samples and 0.3 seconds, using the existing configurable persistence
values. IN_SHELF is counted only after the existing 3-frame shelf debounce.

Missing/invalid observations, leaving the condition, switching shelves and long
observation gaps clear the corresponding evidence. No counters are shared across
wrists or conditions. Phase 4 validity rules and Phase 5 measurements are unchanged.

trigger=True remains active every frame while any condition is stable. All
matching reasons are shown, e.g. LEFT_WRIST_IN_SHELF | RIGHT_WRIST_NEAR_WAIST.
evidence_score is 1 for a satisfied OR decision and 0 otherwise; this is not a
probability. Motion direction/velocity remains supporting evidence only.

The original trajectory state machine is retained as informational telemetry:

IDLE -> HAND_IN_SHELF -> HAND_EXITED_SHELF -> MOVING_TO_BODY
-> NEAR_WAIST_OR_TORSO -> TRIGGERED

It retains approach thresholds, timeout and cooldown, but cannot block the
independent OR decision. It may remain IDLE while proximity triggers. Separate
trajectory_reasons and trajectory_evidence_score fields preserve its diagnostics.

target=None was expected before consecutive approach samples AND enough net
distance reduction from shelf exit selected a target. Proximity or one approach
event alone did not satisfy that rule. Tests verify both waist/torso selection and
safe handling of an unavailable telemetry target; OR evidence never needs target.

The physical CSV phase456_20260914_173432_085499.csv has 276 frames over 52.844
seconds. Left states were IDLE (212), HAND_IN_SHELF (48), HAND_EXITED_SHELF (16);
the old movement-to-body stage was never reached.

## MP4 playback timing

Each annotated frame is written once to a temporary MJPEG AVI spool on disk,
with a flushed .timestamps.jsonl sidecar. There is no in-memory video buffer,
artificial inference delay or duplicated frames to manufacture 30 FPS.

On shutdown the spool is streamed to the final MP4 at:
effective_fps = frame_count / (last_timestamp - first_timestamp).

This matches overall video duration to the timestamp span. Live timestamps are
monotonic capture times; recorded videos retain their media frame/FPS timebase.
Startup and finalization are excluded. One-frame sessions use the fallback FPS.
Variable processing intervals are represented by an average FPS, not exact
variable-frame-rate pauses.

The final MP4 contains the displayed skeleton, shelf/divider/label, telemetry,
OR reasons and warning. A .video_timing.json report records the measured span
and verified container timing. Resolution changes create separate _partNN files.

Only successfully converted spools are deleted. Encoding errors retain the AVI
and timestamps and print an error. After Q, wait for finalization and the saved
path message before closing the terminal. The 276-frame/52.844-second regression
now produces 5.223 FPS and a 52.84-second MP4.

## Provisional configuration

All values are in Config and config.example.json. --config accepts an object with
any subset of these keys; unknown keys or invalid/nonpositive values are rejected.

| Key | Default | Meaning |
| --- | --- | --- |
| confidence_threshold | 0.3 | Joint confidence |
| min_valid_joints | 8 | Overall pose validity |
| shelf_debounce_frames | 3 | Consecutive entry/exit samples |
| near_waist / near_torso | 0.65 / 0.65 | Normalized proximity |
| near_head | 0.45 | Head-proximity cancellation |
| direction_speed | 0.15 | Minimum approach speed, body units/sec |
| approach_frames | 2 | Consecutive approaching samples |
| min_approach | 0.15 | Net normalized approach from shelf exit |
| persistence_frames | 5 | Minimum close samples |
| persistence_seconds | 0.3 | Minimum close elapsed time |
| state_timeout | 4.0 | Seconds from shelf entry |
| cooldown_seconds | 3.0 | Repeat suppression per wrist |
| max_gap_seconds | 0.75 | Reset after long observation gaps |
| person_ttl_seconds | 30.0 | Stale person-state removal |
| history_frames | 30 | Bounded recent samples |

These are provisional engineering defaults, not learned or scientifically
optimized values. Calibrate using fixed-view normal reaches, shelf returns,
scratching, occlusions and staged shelf-to-body trajectories.

## Logs

One CSV row per processed frame, flushed immediately. Blank cells indicate
unavailable numeric measurements. A real measured distance of zero is valid.
Timestamp is media time (frame/FPS) for recorded constant-FPS videos and monotonic
capture time for live cameras, not wall-clock time. The filename is UTC.

Common columns:
timestamp, frame_number, person_id, pose_valid, valid_joint_count, body_scale.

Both left_ and right_ prefixes:
waist_distance, torso_distance, head_distance, velocity, waist_speed, torso_speed,
shelf_observation, shelf_id, shelf_stable, dwell_frames, dwell_seconds, movement_state.

Decision columns:
latest_event, events, evidence_score, score_type, trigger, trigger_reasons,
evidence, trajectory_evidence_score, trajectory_reasons.
The evidence field is JSON with frames/seconds/stable for each of the eight
independent wrist conditions. Trajectory fields are informational only.
Event strings carry shelf IDs where relevant. Empty latest_event means no new
event that frame; the UI separately retains the last observed event.

## Future ByteTrack integration

```python
from phase456 import Phase456Pipeline, Config
from phase456.shelf_zones import ShelfZones
from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator

estimator = RTMPoseEstimator(device="auto")
pipeline = Phase456Pipeline(
    estimator=estimator,
    config=Config(),
    shelves=ShelfZones.load("phase456/phone_shelves.json", camera="default"),
)

# Use the SAME timestamp for all people in a frame. Convert track boxes to xyxy.
result = pipeline.process(
    frame=frame,
    person_id=int(track.track_id),
    bbox=track.bbox,
    frame_number=frame_number,
    timestamp=timestamp_seconds,
)
if result.trigger.trigger:
    downstream_event = result  # Consumer decides how to handle the event.
```

For missing known tracks call process(frame, person_id, bbox=None, ...)
to clear evidence promptly. Call reset_person(id) when the tracker removes/reuses
an ID, and expire(timestamp) on frames with no tracks. Use one pipeline instance
per camera, with stable IDs and monotonic timestamps. Calls are sequential;
this mutable per-camera instance is not thread-safe.

The standalone adapter alone assigns person_id=0. It reuses largest initial /
nearest-center selection with conservative distance and ambiguity guards, and
resets when selection is lost. This is not ByteTrack or reliable crowd tracking.
Future tracked inputs bypass this demo selection completely.

## Verification and limitations

Run:
```powershell
& $py -B -m unittest discover -s phase456 -t . -p 'test_*.py' -v
```

Verified environment: existing pyrack_pose, torch 2.1.0+cu121, OpenCV 4.11.0,
CUDA available. No dependency changes.

Real standing-person frame: 1080x1920, 17 valid joints, output (17,3),
body scale 375.16 pixels, no trigger. Tracked-bbox adapter versus existing
wrapper: maximum keypoint coordinate difference 0.0 pixels.
Runtime module check found no anomaly modules imported in the new core path.

New recorded demo: 45 processed frames, 45 continuously saved rows, all valid
poses, no triggers, exit code 0. Log:
outputs/phase456/session_20260913_182540_678048.csv.
This was movement-only mode, not a calibrated real shelf-trigger validation.

Legacy demo separately verified on 35 frames with one successful legacy anomaly
inference. This isolated regression check is not part of the new path.

Current verification: 69 tests pass, including independent OR evidence,
real-codec measured playback timing and the 276-frame/52.844-second regression.
The broad OR rules intentionally flag ordinary stable head/waist/torso proximity;
they are demo conditions, not a calibrated classifier.

Automated tests cover positive trajectories, negative cases, per-person/per-wrist
separation, confidence loss, timeouts, shelf debounce, no anomaly imports, and
mocked Q/Ctrl+C/EOF/max-frame cleanup. Interactive shelf picking and physical
webcam operation have not been manually validated in this implementation pass.

Known limits:
- Pose cannot establish object pickup, concealment, theft or hand-under-clothing.
- Perspective, camera movement, occlusion and noisy pose can cause false results.
- The fixed scale/thresholds and sampling-rate requirements need field calibration.
- Variable-frame-rate video is not supported accurately by the frame/FPS timebase.
- Per-person tracking quality belongs to the upstream teammate.
- The new path never calls anomaly/inference.py, loads best_model.pth or its
  threshold, or computes STG-NF scores. Old checkpoints/results remain legacy.
