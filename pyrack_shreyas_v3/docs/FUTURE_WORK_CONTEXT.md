# CCTV concealment-detection project: current context and future work

## Purpose

Build a CCTV-assisted retail-security pipeline that proposes suspicious
concealment events for human review. The system must not claim theft from one
frame or from object detection alone. Its first job is to answer:

```text
Which person performed a shelf-to-body movement that needs review?
```

The final product will save a short event clip, score it with a temporal model,
and send only high-confidence proposals to a security dashboard and human
operator.

## Target architecture

```text
CCTV / webcam / RTSP stream
  -> person detector
  -> ByteTrack + Re-ID stable person_id
  -> RTMPose for every tracked person
  -> per-person wrist/body/shelf movement history
  -> rule-based pose trigger
  -> 5-second rolling frame buffer
  -> 5 sec before + trigger + 5 sec after event clip
  -> VideoMAE temporal verification
  -> pose score + VideoMAE probability fusion
  -> security dashboard
  -> human verification and feedback labels
```

## What is implemented now

### Input, person detection, and identity

`person tracking/person_tracking_reid.py` implements:

```text
RF-DETR person detection
  -> ByteTrack association across frames
  -> OSNet appearance Re-ID after track loss
  -> stable_id, bbox, confidence per person
```

The stable ID is the only source of `person_id`. RTMPose does not create IDs.
IDs are useful but remain best-effort: long occlusions, similar clothing, and
overhead camera angles can still create an ID swap.

### Pose estimation

`pose_anomaly_poc/rtmpose_infer.py` uses an ONNX RTMPose-M COCO-17 model. It
runs top-down pose inference for each tracked bounding box and returns:

```text
[x, y, confidence] for 17 COCO body joints
```

Important joints for this work are shoulders, elbows, wrists, hips, knees, and
head landmarks. Coordinates remain in original full-frame pixels.

### Unified M1-M6 runner

`run_pipeline.py` now connects these components:

```text
one frame
  -> PersonTracker.process_frame(frame, frame_number)
  -> each returned stable_id + bbox
  -> Phase456Pipeline.process(frame, person_id, bbox, frame_number, timestamp)
  -> per-person trigger result
  -> JSONL telemetry and optional annotated video
```

Each person has independent history. A pose/movement observation from person 1
cannot be combined with a pose from person 2. When a tracked person disappears,
the movement evidence is cleared promptly.

### Movement analysis and rule trigger

`phase456/` calculates body-relative wrist features:

- wrist distance to waist, torso, and head;
- wrist velocity relative to the body;
- wrist presence in configured shelf polygons;
- shelf entry/exit debounce;
- per-wrist and per-person state/history.

`phase456/phase6_trigger.py` creates a rule-based trigger score and reasons,
such as `RIGHT_WRIST_NEAR_WAIST`.

The current trigger is **only a proposal gate** and not a final concealment
decision. It now requires the ordered shelf entry -> shelf exit -> approach to
waist/torso -> sustained proximity trajectory. A wrist near the body, head, or
shelf alone cannot trigger. It still requires calibration and real retail
testing before operational use.

### Current outputs

The unified runner produces:

- optional annotated video;
- JSONL telemetry, one record per tracked person per frame;
- camera ID, timestamp, stable person ID, bbox, pose quality, trigger score,
  trigger reasons, and `trigger_rising_edge`.

`trigger_rising_edge=true` means a person changed from no trigger to trigger.
It is the correct single signal to start one event recording. A sustained
trigger should not create a new event on every frame.

## Verified recent run

The 10-second input `input/trigger_pipeling_testin_video_1.mp4` is 240 frames
at 24 FPS. A previous run used `--max-frames 120`, so its `smoke.mp4` contained
only the first 5 seconds. That is why activity later in the supplied clip was
not processed.

Use the Python 3.12 executable, not the default Python 3.14 installation:

```powershell
$py = "C:\Users\LOQ\AppData\Local\Programs\Python\Python312\python.exe"
& $py run_pipeline.py --source input/trigger_pipeling_testin_video_1.mp4 --max-frames 240 --output-video D:\PyrackOutputs\smoke_10sec.mp4 --output-jsonl D:\PyrackOutputs\telemetry_10sec.jsonl --device cpu
```

The C: drive has very little free space, so write videos and telemetry to
`D:\PyrackOutputs` rather than the project `outputs/` directory.

## What is not implemented

The project has not yet implemented:

1. A calibrated false-positive/false-negative evaluation dataset.
2. VideoMAE temporal inference or training.
3. Pose + VideoMAE score fusion.
4. Dashboard/API/database delivery.
5. A human review and feedback workflow.

The old `anomaly/` STG-NF pose experiment is separate legacy work. It scores
unusual pose motion and is not a concealment classifier. Do not treat it as a
replacement for VideoMAE.

## Remaining implementation plan

### Step 1: calibrate and validate the strict trigger

Before saving events, calibrate the strict trigger policy on the real camera.

Desired positive sequence:

```text
wrist enters a calibrated shelf zone
  -> wrist leaves shelf
  -> wrist moves toward pocket / torso / bag / waistband region
  -> movement persists for a configured duration
  -> trigger proposal
```

Desired negative behavior:

```text
scratch head
adjust clothing
inspect item
return item to shelf
put item in trolley
normal walking
```

Implementation direction:

- Keep the existing shelf-entry, shelf-exit, velocity, and per-wrist state.
- Require a valid recent shelf interaction before body-proximity evidence can
  become a final trigger.
- Make `NEAR_HEAD` a cancellation/negative condition, not a standalone alert.
- Require the selected target region to be approached after shelf exit.
- Preserve trigger reasons in telemetry for every decision.
- Do not tune thresholds on the same clips used for final evaluation.

### Step 2: M7-M8 rolling event recording (implemented)

`phase456/event_recorder.py` is connected to `run_pipeline.py`. It keeps a
timestamp-based five-second raw-frame buffer and starts one event on each
`trigger_rising_edge`.

Inputs:

```text
every annotated or original frame
timestamp
all current telemetry records
trigger_rising_edge records
```

Current behavior:

1. Keep the latest five seconds of frames in a bounded deque.
2. On `trigger_rising_edge`, allocate an event ID such as:

   ```text
   warehouse_01_person_17_20261014T141500Z_001
   ```

3. Copy the buffered pre-trigger frames into the event session.
4. Continue collecting the next five seconds of frames.
5. Finalize exactly one MP4 file and one JSON metadata file:

   ```text
   events/
     warehouse_01/
       person_17/
         warehouse_01_person_17_...mp4
         warehouse_01_person_17_...json
   ```

6. Deduplicate repeated triggers from the same person during the active event
   and apply a per-person cooldown through the post-trigger period.

Required metadata:

```json
{
  "event_id": "...",
  "camera_id": "warehouse_01",
  "person_id": 17,
  "trigger_timestamp_sec": 42.5,
  "clip_start_timestamp_sec": 37.5,
  "clip_end_timestamp_sec": 47.5,
  "trigger_score": 1.0,
  "trigger_reasons": ["RIGHT_WRIST_SHELF_TO_WAIST"],
  "rule_config_version": "...",
  "source": "..."
}
```

The recorder uses a bounded in-memory deque for this short buffer and keeps
original frames for VideoMAE; an annotated session copy can be saved separately
for human review. If a production camera's resolution/FPS makes RAM usage too
high, replace this with a disk spool before deployment.

### Step 3: build the trigger test set

Create labelled short CCTV-style clips for every case below. Each clip needs a
camera ID, person ID if known, action label, trigger expected/not expected, and
the approximate action time.

Positive cases:

- pick item -> pocket;
- pick item -> under shirt/jacket;
- pick item -> bag;
- pick item -> waistband.

Negative cases:

- scratch head;
- adjust clothing;
- inspect item;
- return item to shelf;
- place item in trolley/basket;
- normal walking;
- hand occluded or person briefly lost.

Measure event-level precision, recall, false alerts per hour, misses, and
time-to-alert. Review recorded clips, not only telemetry rows.

### Step 4: add VideoMAE after clips are correct

VideoMAE consumes finalized event clips; it should not run continuously on the
full CCTV stream.

Implementation direction:

1. Define labels such as `normal`, `concealment`, and optionally `uncertain`.
2. Crop/track the triggering person consistently through each event clip.
3. Sample a fixed number of frames from the 10-second clip.
4. Fine-tune/evaluate VideoMAE on retail/CCTV clips, not generic action data.
5. Store `videomae_concealment_probability` with the event metadata.
6. Keep a validation set from different videos/cameras than the training set.

### Step 5: fuse the scores

Start with an explicit and auditable policy:

```text
final_score = fusion(pose_trajectory_score, videomae_concealment_probability,
                     pose_quality, tracking_quality)
```

Only emit an alert when pose/tracking quality is sufficient and the fused score
passes a threshold validated on held-out footage. Store both component scores;
never store only a final label.

### Step 6: dashboard and human review

Create an API/database event contract with:

- event ID;
- camera, person, timestamps;
- event clip URL/path;
- pose reasons and scores;
- VideoMAE score;
- final score and review status.

The operator must be able to mark an event as `confirmed`, `dismissed`, or
`uncertain`, with an optional reason. Those reviewed outcomes become the most
valuable data for improving rules and VideoMAE.

## Development principles

- Keep one `PersonTracker` and one `Phase456Pipeline` per camera stream.
- Keep timestamps strictly increasing for every person.
- Calibrate shelf polygons per fixed camera, resolution, and crop.
- Do not treat a stable ID as perfect identity proof.
- Do not overwrite clips or logs silently.
- Maintain event-level data splits to prevent training/evaluation leakage.
- Keep human review as the final decision during the pilot phase.

## Immediate next task

Run the full 240-frame/10-second video using calibrated shelf polygons and
inspect the emitted event MP4/JSON files. Then collect longer staged retail
clips for false-positive/false-negative testing. Only after clips are correctly
bounded and labelled should VideoMAE work begin.
