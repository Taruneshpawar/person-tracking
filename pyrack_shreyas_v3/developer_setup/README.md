# Piloo Phase 4-6 Developer Onboarding

Use this file as the starting point for the **active** pipeline:

```text
camera/video or tracked person box
  -> Phase 4: RTMPose, full-frame COCO17 pose
  -> Phase 5: independent wrist/body/shelf evidence
  -> Phase 6: persistent OR rules
  -> SUSPICIOUS POSE TRAJECTORY + transparent reasons
  -> continuously flushed CSV + annotated, correctly timed MP4
```

STG-NF is legacy experimental work. This execution path does not import it,
load its checkpoint, use its threshold, or compute an anomaly-model score.
Do not use the older demo as the onboarding entry point.

This guide was checked against the source and installed environment on
2026-09-15. The current checkout folder is named pyrack_shreyas_v2; the folder
name can differ on your machine. All commands below run from the repository
root containing phase456/, demo/ and developer_setup/.

## Contents

1. [Install from zero](#install-from-zero)
2. [Verify dependencies and models](#verify-dependencies-and-models)
3. [Run the demo](#run-the-demo)
4. [Configure shelves](#configure-shelves)
5. [Architecture and repository map](#architecture-and-repository-map)
6. [Configuration and calibration](#configuration-and-calibration)
7. [Outputs and CSV schema](#outputs-and-csv-schema)
8. [Programmatic integration](#programmatic-integration)
9. [Tests](#tests)
10. [Troubleshooting](#troubleshooting)
11. [Development and limitations](#development-and-limitations)
12. [First-run checklist](#first-run-checklist)

## Install from zero

### Known-working profile

| Component | Verified value |
| --- | --- |
| Operating system / architecture | Windows, x64 |
| Python | 3.10.21 |
| PyTorch | 2.1.0+cu121 |
| torchvision | 0.16.0+cu121 |
| PyTorch CUDA runtime build | 12.1 |
| CUDA available on inspected machine | Yes |
| GPU on inspected machine | NVIDIA GeForce RTX 3050 4GB Laptop GPU |
| NumPy | 1.26.4 |
| OpenCV distribution | opencv-python 4.11.0.86; cv2 reports 4.11.0 |
| MMEngine / MMCV | 0.10.5 / 2.1.0 |
| MMDetection / MMPose | 3.2.0 / 1.3.2 |
| setuptools | 80.10.2 |

These are observed versions, not a requirement to use the original developer's
absolute interpreter path. Python 3.10 x64 is the documented wheel target.
Do not substitute Python 3.13, NumPy 2, MMCV-lite or arbitrary newer Torch builds
in this profile. CUDA is strongly recommended for live use; --device auto falls
back to CPU. A CPU-only installation matrix was not validated here.

Install Git (if cloning), Miniconda/Anaconda, and an NVIDIA driver compatible
with CUDA 12.1 on your own machine. The documented binary wheels supply the
PyTorch CUDA runtime; a separate CUDA Toolkit/nvcc build is not part of this
wheel-based procedure. The local toolkit and exact driver version were not
audited. The CUDA version printed by nvidia-smi is the driver's capability,
not necessarily torch.version.cuda.

Official references:
- [PyTorch 2.1.0 previous-version installation](https://pytorch.org/get-started/previous-versions/#v210)
- [MMPose installation](https://mmpose.readthedocs.io/en/latest/installation.html)
- [MMCV CUDA 12.1 / Torch 2.1 wheel index](https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html)

The MMCV index lists a 2.1.0 cp310 win_amd64 wheel. Use that compiled package;
do not install mmcv-full 1.x or mmcv-lite alongside it.

### 1. Obtain the repository

The remote repository URL is not configured in the supplied folder, so obtain
the actual URL from the project owner. This command asks for it rather than
inventing one:

```powershell
$repoUrl = Read-Host "Paste the project Git repository URL"
git clone $repoUrl piloo
Set-Location piloo
```

For a shared folder/ZIP, extract it and use Set-Location on the folder containing
phase456 and demo instead. Do not move individual implementation files into
developer_setup. Datasets, outputs and weights are ignored by .gitignore and
will not necessarily be present in a Git clone. No training dataset is needed
for webcam inference.

### 2. Create and activate the environment

Run in a Conda-enabled PowerShell prompt:

```powershell
conda create -n pyrack_pose python=3.10.21 pip -y
conda activate pyrack_pose
python -c "import sys, platform; print(sys.executable); print(platform.python_version()); print(platform.architecture())"
```

If an environment with this name already works, activate it and verify it instead
of recreating it. If PowerShell does not know conda activate, use Anaconda
PowerShell Prompt, or run conda init powershell and reopen the terminal.
In VS Code select this environment using Python: Select Interpreter.

### 3. Install the verified Torch/CUDA pair first

Bootstrap the build dependencies needed by older source-distributed packages:

```powershell
python -m pip install "setuptools==80.10.2" wheel "numpy==1.26.4" "scipy==1.15.3" six Cython
python -m pip install "torch==2.1.0" "torchvision==0.16.0" --index-url https://download.pytorch.org/whl/cu121
```

Do not install torchaudio; this path does not use it. Using the CUDA index is
deliberate. The plain version guards in requirements.txt accept these installed
+cu121 builds, but running requirements.txt alone is not a CUDA setup procedure.

### 4. Install the active runtime dependencies

```powershell
python -m pip install --no-build-isolation -r developer_setup/requirements.txt
python -m pip check
```

The requirements file uses the official MMCV wheel index and requires a binary
MMCV wheel. It therefore fails instead of silently starting a large MMCV build
against the wrong Torch version. Keep Torch installed before this step.

--no-build-isolation allows the older chumpy build to see pip/setuptools and
lets compiled COCO dependencies build against the pinned NumPy if a source
build is needed. If xtcocotools/pycocotools fall back to source and report a
missing compiler, install Microsoft C++ Build Tools with MSVC and a Windows SDK,
then retry in the activated environment. The current machine has Windows x64
binary installs of both; their original acquisition/build process was not
recoverable from installed metadata. Do not assume a new machine already has
those compilers or that every optional source build is guaranteed to work.

This task verified the working environment and metadata; it did not create a
new Conda environment or perform a fresh online reinstall.

### Why these packages are included

| Import path | Required dependency group |
| --- | --- |
| phase456 and demo numerical/geometry/rendering/video code | NumPy and GUI-enabled opencv-python |
| existing RTMPoseEstimator -> MMPoseInferencer | Torch, torchvision, MMPose, MMEngine, compiled MMCV |
| inferencer's default human detector | MMDetection, its MMEngine/MMCV ops and COCO utilities |
| MMPose/MMDetection dataset/model registration and transforms | SciPy, xtcocotools, pycocotools, matplotlib, Pillow, chumpy, json-tricks, munkres, shapely, six, terminaltables, tqdm |
| MMEngine/MMCV config, progress, registries and formatting | addict, packaging, PyYAML, rich, termcolor, yapf, Windows regex, setuptools |
| scripts.normalize_pose_sequences.midpoint | NumPy and Python standard library only |

Declared transitive dependencies of these packages are installed by pip normally.
The file is curated to this import chain, not a dump of the Conda environment.
chumpy/COCO packages are upstream MMPose requirements even though this demo does
not explicitly call their model-training/evaluation functions. No tracking,
STG-NF, dashboard, training extras, pytest or separate ffmpeg executable is
required by the active source/test path.

## Verify dependencies and models

Run from the repository root after activating the environment:

```powershell
python -B developer_setup/verify_setup.py
python -c "import torch; print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m demo.phase456_demo --help
```

The setup checker validates installed requirements, imports the active demo,
runs compiled MMCV NMS on the selected device, and lists cached weights. It
does not install packages, train models or open a camera. Missing cache files
are reported as not cached yet, not as a broken package installation.

To initialize the actual wrapper and download weights if not already cached:

```powershell
python -B developer_setup/verify_setup.py --load-model
```

### Actual Phase 4 model resolution

The wrapper calls MMPoseInferencer(pose2d="human", device=...).
In installed MMPose 1.3.2, human resolves to:

- Model alias/config name: rtmpose-m_8xb256-420e_body8-256x192.
- Packaged config: mmpose/.mim/configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py.
- Pose weight: rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth,
  approximately 54.6 MB.
- Default person detector config:
  mmpose/.mim/demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py.
- Detector weight: rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth,
  approximately 99.0 MB.

The body8 config / body7 weight-name difference comes from the installed model
index and is not a filename typo. Both models are needed by the existing
standalone wrapper; even constructing it for tracked-box use initializes its
default detector, though the tracked-box API itself bypasses detector inference.

The following URLs are taken from that installed model index/default detector
configuration:
- [RTMPose-M weight](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth)
- [RTMDet person weight](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth)

MMPose/MMEngine use Torch's cache. Discover its actual location rather than
assuming a user profile path:

```powershell
python -c "import torch; from pathlib import Path; p=Path(torch.hub.get_dir())/'checkpoints'; print(p); print([f.name for f in p.glob('*.pth')])"
```

Normally this is under ~/.cache/torch/hub/checkpoints, unless TORCH_HOME or other
Torch cache configuration changes it. The packaged config files live in the
environment's site-packages, not under this repository's checkpoints folder.

The two pretrained weights were found in the current user's cache, outside the
repository. They are not supplied as active repo checkpoint files. Repository
checkpoints/pose_anomaly contains legacy assets and is not needed here.

First model initialization uses the official URLs if weights are absent.
Offline setup must copy the two exact files into the new user's discovered
Torch checkpoint cache before initialization. No separate dataset download is
required. Network/TLS/proxy failures, corrupt downloads or a missing packaged
.mim config can prevent model initialization.

## Run the demo

All examples assume the repository root and active pyrack_pose environment.

Laptop camera:

```powershell
python -m demo.phase456_demo --source 0
```

Phone / second camera:

```powershell
python -m demo.phase456_demo --source 1
```

Recommended physical demo:

```powershell
python -m demo.phase456_demo --source 1 --demo-shelf-half left
```

Camera indices vary between computers. There is no Phone Link-specific code:
the phone must already be exposed to OpenCV as a Windows camera.

For any recorded video, choose an existing path:

```powershell
$videoPath = Read-Host "Full path to an existing recorded video"
Test-Path -LiteralPath $videoPath
python -m demo.phase456_demo --source "$videoPath"
```

In the current copied layout the dataset is a sibling of the repository, and
this sample was verified to exist:

```powershell
python -m demo.phase456_demo --source "..\video_dataset\dataset-video-split\test\Standing_Still_(112).mp4"
```

That dataset is not part of a normal clone. The old repository-relative
video_dataset/... sample path is absent in the inspected checkout.

### CLI and session control

| Argument/control | Actual behavior |
| --- | --- |
| --source | Numeric camera index or file path; default 0 |
| --device | auto by default; resolves to cuda:0 if available, else cpu |
| --demo-shelf-half | left/right/top/bottom; overrides JSON shelves |
| --shelves | Polygon JSON path |
| --camera | JSON camera key; default default; not a camera device index |
| --config | JSON overrides for Config values |
| --bbox-threshold | Existing detector confidence threshold; default 0.3 |
| --log-csv | Optional explicit CSV path; existing files are refused |
| --max-frames N | Explicit frame cap; default None, unlimited; 0 processes zero frames |
| --no-display | No OpenCV window; recording/logging still work |
| --no-save-video | Disables video only; CSV remains enabled |
| Q/q in focused demo window | Stops capture and finalizes output |
| Ctrl+C in console | Requests stop; completes cleanup/finalization |
| Source end/read failure | Stops with a printed reason |

There is no implicit 45-frame or time limit. Without --max-frames a live session
continues until Q, Ctrl+C or source failure. Headless runs need Ctrl+C, a frame
cap or a finite source. After stopping, wait for the Finalized/saved path message.

A short headless check:

```powershell
python -m demo.phase456_demo --source 1 --demo-shelf-half left --max-frames 60 --no-display
```

## Configure shelves

### Demo halves

left/right select the corresponding 50% of the input frame width;
top/bottom select 50% of its height. The polygon is generated from decoded
frame dimensions and sent to the ordinary Phase 5 ShelfZones path.

For --demo-shelf-half left, the **left half of the displayed camera image** is
the shelf. Put the person's torso on screen-right and reach into screen-left.
Follow the drawn DEMO SHELF region and divider. Physical left/right may appear
reversed by the camera driver; the demo does not apply an extra mirror transform.

Changing input resolution regenerates the demo polygon and resets person 0's
history. The half is a development approximation, not a learned shelf detector.
If both --demo-shelf-half and --shelves are passed, the demo prints that it is
using the generated half and ignores the JSON file entirely.

### Real polygons

Freeze a frame and click shelf boundaries:

```powershell
python -m phase456.configure_shelves --source 1 --output "phase456/phone_shelves.json"
python -m demo.phase456_demo --source 1 --shelves "phase456/phone_shelves.json"
```

The command creates a calibration file when the developer runs it; it was not
created as part of this onboarding package.

Picker controls, verified from source:
- Left click: add a vertex, in perimeter order.
- N/n: commit the polygon and begin the next shelf.
- S/s: commit any unfinished valid polygon and save all shelves.
- Backspace/Delete: remove the most recent uncommitted point.
- Q/q, Escape, close picker window, or Ctrl+C: cancel without saving.

At least three vertices and nonzero area are required. Shelves are named shelf_1,
shelf_2, etc. A saved config is never overwritten; choose a new output filename
for recalibration. The picker supports --camera to choose the stored camera key.

The JSON format is:

```json
{
  "cameras": {
    "default": {
      "frame_size": [640, 480],
      "shelves": [
        {
          "shelf_id": "shelf_A",
          "polygon": [[20, 100], [170, 100], [170, 300], [20, 300]]
        }
      ]
    }
  }
}
```

Pixels are in the original full frame, not pose crops or the diagnostics band.
Use simple polygons without self-intersections. Avoid overlap: the first matching
shelf wins. Boundary points count as inside. Multiple shelves/camera config keys
are supported; --camera selects one key for a demo run.

A JSON frame-size mismatch raises an error. Recalibrate after a viewpoint,
resolution, crop or mirroring change. The supplied shelves.example.json is an
illustration for 640x480, not a calibration for your room.

## Architecture and repository map

```text
repository/
  developer_setup/
    README.md                 This standalone onboarding guide
    requirements.txt          Curated active runtime requirements
    verify_setup.py           Setup/import/compiled-op/cache checks
  phase456/
    __init__.py               Public imports
    types.py                  Config and structured results
    phase4_pose.py            Full-frame pose adapter and validity
    pose_history.py           Bounded pose/wrist samples
    person_state.py           Per-person/wrist persistent state
    shelf_zones.py            JSON polygons, geometry, entry/exit debounce
    phase5_movement.py        Body references, distances and movement events
    phase6_trigger.py         Final OR decision plus trajectory telemetry
    pipeline.py               Orchestration and person lifetime API
    video_recording.py        Disk spool and measured-FPS MP4 finalization
    configure_shelves.py      Manual polygon picker
    config.example.json       Provisional parameter values
    shelves.example.json      Illustrative geometry
    test_*.py                 unittest regression suite
    README.md                 Existing implementation notes, unchanged
  demo/
    phase456_demo.py           Active standalone entry point
  pose_anomaly_poc/
    __init__.py               Package initialization
    rtmpose_infer.py           Existing RTMPose + detector wrapper
    runtime.py                Automatic device selection
    draw.py, constants.py     COCO17 drawing and joint order
  scripts/
    normalize_pose_sequences.py  Only midpoint helper is used here
  checkpoints/                Legacy weights, not used by active path
  outputs/phase456/           Generated logs, spools and final recordings
```

The import chain is demo -> phase456 -> pipeline -> Phases 4/5/6, state/history,
types and shelf geometry. Phase 5 imports only midpoint from the existing
normalization script, whose imports are NumPy and standard library modules.
Its old normalization/training utilities do not execute. The demo separately
imports the existing RTMPose wrapper and renderer. Their external dependencies
are listed in the installation section. Python package initializers were also
checked; no active initializer imports anomaly.

### Phase 4: pose contract

Input: BGR image ndarray (height,width,3), person ID and full-frame bounding box
[x1,y1,x2,y2], optional frame number and finite timestamp in seconds.

Output PoseResult includes person_id, frame_number, timestamp, bbox, float32
keypoints of shape (17,3), pose_valid and valid_joint_count. Each joint is
[x,y,confidence] in original image pixels. A joint needs finite values and
confidence between confidence_threshold (default 0.3) and 1 inclusive.
Invalid joint x/y become NaN. Overall pose validity requires at least 8 valid joints.

COCO order:
0 nose; 1/2 left/right eye; 3/4 ear; 5/6 shoulder; 7/8 elbow; 9/10 wrist;
11/12 hip; 13/14 knee; 15/16 ankle. Left/right are anatomical pose labels,
not necessarily screen-left/screen-right.

The standalone demo uses the wrapper's detected poses directly through
from_keypoints. The tracked-box process method calls MMPose inference_topdown
on the loaded model. MMPose already restores crop transforms into full-frame
coordinates; do not add the box offset again. Boxes are clipped to frame bounds.
bbox=None or an empty clipped box yields an invalid pose; malformed boxes raise
ValueError. Model access depends on the pinned MMPose layout.

### Phase 5: independent wrist evidence

For each person, each wrist has its own history. The demo alone uses person_id=0:
largest person initially, then nearest-center selection, with distance/ambiguity
guards and resets on selection loss. This is not a robust multi-person tracker.

References are computed only where measurements are available:
- Waist center: midpoint of both hips.
- Torso center: midpoint between the shoulder midpoint and waist midpoint.
- Head reference: mean of available nose/eye/ear points.
- Body scale: torso length first, shoulder width then hip width as fallbacks.
  No fake origin/unit-scale measurement is inserted when references are missing.

Wrist features include normalized waist/torso/head distances, waist/torso pixel
distances, body-relative velocity and x/y direction, recent displacement,
signed waist/torso distance rates, recent minimum/mean waist distance, near-body
frame counts, observed/confirmed shelf state, dwell and recent interaction.

Velocity uses changes in (wrist - waist)/body_scale divided by elapsed seconds.
It is not just raw wrist pixel speed. History is bounded to 30 processed samples;
there is no fixed 30-frame model tensor or training step. Missing torso references
clear motion history to avoid false speed from changing body-scale definitions.

Missing pose/wrist/scale makes evidence unavailable; missing specific body
references keep those distances NaN. No zero placeholder generates motion.
Low-confidence joints are not interpolated through loss.

Shelf logic uses OpenCV pointPolygonTest on full-frame wrist coordinates.
Observed membership can differ from confirmed membership during debounce.
Entry and exit each need consecutive observations. Stable dwell counts and
elapsed time since confirmed entry are exposed. Geometry events occur on
confirmed transitions; proximity/direction events can repeat each sample.

Events carry person_id, wrist, frame/time and optional shelf ID. Names use
LEFT_WRIST_ or RIGHT_WRIST_ with ENTERED_SHELF, EXITED_SHELF,
MOVING_TOWARD_WAIST, MOVING_AWAY_FROM_WAIST, NEAR_WAIST,
MOVING_TOWARD_TORSO, MOVING_AWAY_FROM_TORSO, NEAR_TORSO and NEAR_HEAD.

### Phase 6: current final decision

```text
STABLE IN_SHELF OR STABLE NEAR_TORSO OR STABLE NEAR_WAIST OR STABLE NEAR_HEAD
              (either wrist, independently)
                           |
                           v
               SUSPICIOUS POSE TRAJECTORY
```

Each of eight wrist conditions needs BOTH persistence_frames (5) consecutive
observed samples AND persistence_seconds (0.3) elapsed time.
Shelf persistence starts after shelf_debounce_frames (3) confirms entry.
Changing shelf resets that condition. A missing observation, leaving a condition
or a long frame gap clears its evidence. Conditions and wrists cannot borrow
each other's persistence. For a 5 FPS processed stream, five samples span about
0.8 seconds: these are processed-sample requirements, not camera-FPS counts.

trigger remains True on every update while any condition is stable.
All active reasons are returned, for example LEFT_WRIST_IN_SHELF and
RIGHT_WRIST_NEAR_WAIST. evidence_score is exactly 0 or 1 for the final OR
decision and score_type is rule_based. It is not a theft probability.

MOVING_TOWARD_* and velocity are supporting evidence only. Shelf interaction
is not required before torso/waist/head proximity can trigger. No shelf config
is needed for proximity triggers.

The earlier trajectory state machine remains informational:
IDLE -> HAND_IN_SHELF -> HAND_EXITED_SHELF -> MOVING_TO_BODY ->
NEAR_WAIST_OR_TORSO -> TRIGGERED. It has separate reasons and a progression score.
Its target can remain None until consecutive approach/net-reduction tests pass.
Its state, target, timeout and cooldown do not gate the final OR decision.
A final trigger with informational state IDLE is therefore valid.

## Configuration and calibration

Config defaults live in phase456/types.py and are illustrated in
phase456/config.example.json. Pass a JSON object through --config; omitted keys
use defaults. Values must be finite and positive, integer settings must be
integers, confidence cannot exceed 1, and min_valid_joints cannot exceed 17.
person_ttl_seconds must exceed max_gap_seconds.

All distance/timing sensitivity values below are **provisional and calibration
sensitive**. They are not learned or backed by formal accuracy measurements.

| Key | Default / units | Increase | Decrease |
| --- | --- | --- | --- |
| confidence_threshold | 0.3, model confidence | Exclude more uncertain joints | Accept noisier joints |
| min_valid_joints | 8 joints | Require more complete poses | Accept more partial poses |
| shelf_debounce_frames | 3 samples | Slower, steadier shelf transitions | Faster, noisier transitions |
| near_waist | 0.65 body-scale units | Larger near-waist region, more matches | Smaller region |
| near_torso | 0.65 body-scale units | Larger near-torso region | Smaller region |
| near_head | 0.45 body-scale units | Larger head-proximity region | Smaller region |
| persistence_frames | 5 samples | Longer sustained observation needed | Faster/noisier OR triggers |
| persistence_seconds | 0.3 seconds | Longer elapsed persistence needed | Shorter elapsed persistence |
| max_gap_seconds | 0.75 seconds | Tolerate longer gaps before person-state reset | Reset more readily |
| history_frames | 30 samples | Longer recent feature history | Shorter history |
| person_ttl_seconds | 30 seconds | Retain unseen IDs longer | Prune unseen IDs sooner |
| direction_speed | 0.15 body units/sec | Require stronger approach/withdraw evidence | Report slower movement |
| approach_frames | 2 samples | Stricter trajectory approach telemetry | Faster trajectory progression |
| min_approach | 0.15 body units | Larger net approach for trajectory target | Smaller net approach |
| state_timeout | 4 seconds | Longer informational trajectory/recent-shelf window | Earlier expiry |
| cooldown_seconds | 3 seconds | Longer informational TRIGGERED cooldown | Shorter cooldown |

The last five movement/trajectory settings do not replace the OR condition tests.
near_head also cancels the old shelf-to-body telemetry path while independently
being a valid OR condition. max_gap_seconds never terminates the camera session.

--bbox-threshold (CLI, default 0.3) filters detector boxes; increasing it may
remove weak detections, decreasing it may include false positives. It is not a
Config JSON field. Drawing retains the renderer's default 0.3 threshold, which
can differ from a customized pose confidence setting.

## Outputs and CSV schema

Default directory: outputs/phase456, relative to your current working directory.
Run from the repository root to keep outputs there.

For one session, names share a UTC timestamp including microseconds:
- phase456_YYYYMMDD_HHMMSS_microseconds.csv: one flushed row per processed frame.
- Same stem .mp4: final annotated recording.
- Same stem .timestamps.jsonl: video sample indices/timestamps.
- Same stem .video_timing.json: measured span, encoded frame count/FPS/duration and errors.
- .capture.avi: temporary MJPEG spool; removed only after successful conversion.
- .finalizing.mp4: temporary final encode; renamed after verification.

A changed frame resolution creates _partNN segments. An explicit --log-csv
changes only the CSV destination/name; the automatically named video still goes
under outputs/phase456. Existing explicit logs are refused, never overwritten.

### Video overlays and timing

Video contains the same annotated composition shown on screen: skeleton/keypoints,
box, shelf polygon/divider/label, per-wrist distances, state, recent event, all
current OR reasons and suspicious warning. A bottom diagnostics band is included.
Even-dimension padding prevents codec cropping of annotations.

Annotated frames spool to disk during inference; frames are not accumulated in
memory or duplicated to manufacture 30 FPS. On shutdown the recorder uses:

```text
effective_fps = recorded_frame_count / (last_timestamp - first_timestamp)
```

Live timestamps are monotonic capture times; recorded files use frame_index /
source_FPS. The MP4 duration approximates that timestamp span, excluding startup
and final encoding time. One-frame clips have no measurable span and use the
source/fallback FPS. For webcams with absent/nonfinite/out-of-range FPS, 30 is
only the spool/single-frame fallback, not the final measured live FPS.

This constant effective FPS preserves total duration, not every irregular pause
as a variable-frame-rate recording would. Recorded videos with invalid FPS are
rejected; variable-frame-rate inputs are not precisely supported by frame/FPS.

Q/Ctrl+C/source-end/explicit-limit and ordinary exceptions run finalization.
Keep the terminal open until it prints the final saved path. Forced process
termination or power loss is not equivalent to graceful cleanup and can leave
spools instead of a final MP4. Encoding errors are printed; inspect errors in the
timing JSON even if the program reaches its summary.

### Exact CSV groups

The schema is defined by CSV_FIELDS in demo/phase456_demo.py.
Do not confuse dataclass-only features with columns.

| Group | Columns |
| --- | --- |
| Frame metadata | timestamp, frame_number, person_id |
| Pose | pose_valid, valid_joint_count, body_scale |
| Left wrist measurements | left_waist_distance, left_torso_distance, left_head_distance |
| Right wrist measurements | right_waist_distance, right_torso_distance, right_head_distance |
| Left motion | left_velocity, left_waist_speed, left_torso_speed |
| Right motion | right_velocity, right_waist_speed, right_torso_speed |
| Left shelf | left_shelf_observation, left_shelf_id, left_shelf_stable, left_dwell_frames, left_dwell_seconds |
| Right shelf | right_shelf_observation, right_shelf_id, right_shelf_stable, right_dwell_frames, right_dwell_seconds |
| Wrist state telemetry | left_movement_state, right_movement_state |
| Current observations | latest_event, events |
| Final decision | evidence_score, score_type, trigger, trigger_reasons, evidence |
| Trajectory telemetry | trajectory_evidence_score, trajectory_reasons |

timestamp is seconds on the media/monotonic clock, not a calendar timestamp.
frame_number is zero-based. Distances are body-normalized; body_scale is pixels.
Velocity and signed distance-change rates are body units/second; negative rates
mean moving closer. events contains semicolon-separated names, with :shelf_id on
geometry events. latest_event is empty when no new event occurs that frame.
The UI can retain an older event separately.

evidence is JSON with frames, seconds and stable for each of the eight wrist
conditions. trigger_reasons lists every active stable condition; trajectory_reasons
explains the separate sequential state. Final trigger is a sustained state, not
a one-shot event; downstream consumers should deduplicate if they need events.

Unavailable numeric measurements/IDs are blank in CSV; measurements remain NaN
in dataclasses and n/a on the display. Zero can be a genuine distance and is
never used as a missing-distance substitute. Raw pixels, direction vectors,
recent means/minima and some persistence features exist on MovementResult but
are not CSV columns.

## Programmatic integration

The upstream tracker supplies stable IDs and full-frame xyxy boxes.
Initialize once per camera:

```python
from phase456 import Config, Phase456Pipeline
from phase456.shelf_zones import ShelfZones
from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator

estimator = RTMPoseEstimator(device="auto")
pipeline = Phase456Pipeline(
    estimator=estimator,
    config=Config(),
    shelves=ShelfZones.load("phase456/phone_shelves.json", camera="default"),
)
```

Inside your existing frame/track loop (frame, track, frame_number and timestamp_seconds
come from your input/tracker; these are not supplied by this onboarding package):

```python
result = pipeline.process(
    frame=frame,
    person_id=int(track.track_id),
    bbox=track.bbox,  # Convert tracker output to [x1, y1, x2, y2] if necessary.
    frame_number=frame_number,
    timestamp=timestamp_seconds,
)

if result.trigger.trigger:  # result.trigger itself is a dataclass, not a bool.
    print(result.trigger.reasons)
    print(result.trigger.condition_evidence)
    print(result.trigger.score_type)

left = result.movement.wrists["left"]
right = result.movement.wrists["right"]
print(result.pose.pose_valid, result.pose.valid_joint_count)
print(left.waist_distance, right.head_distance)
print(result.trigger.states)  # Informational trajectory states.
```

Use one timestamp for all tracks in a frame, strictly increasing per person.
Provide a finite media/live timebase; omission uses time.monotonic().
Call process(..., bbox=None, ...) for a missing known track to report loss.
Call reset_person(id) before reusing a removed track ID, and expire(timestamp)
on frames with no tracks. Do not share one mutable pipeline across camera threads:
use one sequential instance per camera. This package does not implement ByteTrack.

The standalone largest/nearest selection is confined to the demo. Tracked-box
integration does not depend on person_id=0 or that selection logic.
Calling the core pipeline does not automatically open UI, create CSV or record
video; those responsibilities live in the demo.

## Tests

From the repository root:

```powershell
python -B -m unittest discover -s phase456 -t . -p "test_*.py" -v
```

This is unittest discovery; pytest installation is unnecessary. Test counts can
change, so use the current summary rather than relying on a fixed count.

The suite covers pose-quality contracts, missing measurements, person/wrist
independence, shelf geometry/debounce, OR conditions, persistence, motion-only
non-triggers, informational target selection, CSV, generated shelf overrides,
unlimited/explicit-limit loops, Q/Ctrl+C/EOF/exception cleanup, and real-codec
video timing. It uses synthetic pose fixtures/mocked cameras and temporary
recordings. It is not a trained-model accuracy benchmark or a physical-camera test.

The setup checker with --load-model verifies actual model initialization and
compiled operators. To inspect real inference, run a camera/recorded video and
check visible skeletons and valid-joint counts. A passed unit suite alone does
not guarantee pose accuracy in a new scene.

## Troubleshooting

### CUDA unavailable or wrong Torch/CUDA build

```powershell
Get-Command python
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
nvidia-smi
```

Check that VS Code and PowerShell use pyrack_pose, not another system Python.
The documented build is torch 2.1.0+cu121 with torchvision 0.16.0+cu121.
A different installed CUDA Toolkit does not make CPU-only Torch CUDA-enabled.

On a new/broken environment, repeat the documented CUDA-index install for both
packages together. Do not upgrade Torch independently of compiled MMCV.
If activation is unreliable, run the same command through Conda:

```powershell
conda run --no-capture-output -n pyrack_pose python -m demo.phase456_demo --source 1 --demo-shelf-half left
```

--device cpu is available for diagnosis but may be too slow for the configured
max-gap/persistence behavior. If your new GPU cannot run this old Torch wheel,
a separately validated dependency migration is needed; this guide does not
claim compatibility with every newer GPU architecture.

### MMCV import errors, missing DLLs or wheel not found

Run python -B developer_setup/verify_setup.py and python -m pip check.
For mmcv._ext, nms or DLL failures, compare Python architecture/version,
Torch build and MMCV wheel. Use compiled mmcv 2.1.0 from the supplied index,
not mmcv-lite/full. Missing-wheel errors should not be bypassed with an
unplanned source build. A 64-bit Python 3.10 environment matches the audited wheel.

For chumpy build failures, verify bootstrap packages exist and retain
--no-build-isolation. chumpy is an old upstream dependency; do not patch the
pose implementation merely to work around installation metadata.
For COCO extension compile failures, check the C++ Build Tools/SDK note above.
For GUI errors, check that opencv-python is installed, not a conflicting
headless-only cv2 distribution.

### Camera cannot open / wrong index

Close other applications holding the camera. Check Windows camera privacy
permissions and whether the phone is actually exposed as a webcam. Try --source 0,
then --source 1 or another known index. --camera is the JSON key, not this index.

A minimal diagnostic releases the camera after one read:

```powershell
python -c "import cv2; c=cv2.VideoCapture(1); print('opened:', c.isOpened()); print('frame:', c.read()[0]); c.release()"
```

If capture stops early, read Session ended in the console. A camera read failure
terminates the loop; there is no hidden 45-frame cap. Repeated physical
disconnections must be fixed at the device/driver level.

### Checkpoint missing / model initialization fails

Run python -B developer_setup/verify_setup.py --load-model and inspect the cache
paths/errors. Ensure network access to the documented weight URLs on first use,
or copy both exact weights for offline operation. Do not substitute legacy
best_model.pth. Missing .mim configs indicate an incomplete/wrong MMPose package.
Benign registry-scope warnings occurred on the working environment; a traceback
or setup-check failure is different and must be investigated.

### Pose not detected

Keep hips, shoulders and wrists visible with adequate lighting and body size in
the frame. Check the valid-joint display. Occlusion or low detector confidence
may cause loss. Increasing bbox/keypoint thresholds removes more observations;
blindly lowering them can produce false wrist positions. Confirm actual RTMPose
inference before tuning OR rules.

### Shelf never detected

Check the visible polygon, active --camera key and matching frame_size.
A wrist must lie inside for enough consecutive samples. Pose/wrist/scale must
be available; missing wrists generate no shelf event. Confirm --demo-shelf-half
is not unintentionally overriding --shelves. Use full-frame coordinates rather
than crop or diagnostics-band coordinates.

### Trigger never activates

Inspect evidence JSON: each condition has frames, seconds and stable.
Both sample and elapsed persistence requirements must pass. At low throughput,
max_gap_seconds=0.75 can reset history before enough observations accumulate.
Check pose_valid, valid_joint_count, per-wrist availability, blank measurements,
and whether the hand remains near the configured reference long enough.
A trajectory target=None or IDLE is not a final OR-trigger blocker.

### Trigger activates constantly

Stable ordinary head, waist or torso proximity intentionally qualifies under
these broad demo rules. Large demo halves can contain the person's whole body.
Inspect trigger_reasons to identify the condition. Prefer calibrated real shelf
polygons, position the torso outside the demo half, and evaluate threshold changes
on both normal and staged actions. Longer persistence or smaller proximity
thresholds can reduce matches; they do not establish intent or guarantee accuracy.

### Demo shelf appears on unexpected side

Follow the screen label/divider rather than physical left/right. The driver may
mirror its output. The code uses image coordinates, and the COCO left/right wrist
names are anatomical. Changing camera mirroring after polygon calibration changes
the geometry and requires recalibration.

### MP4/CSV missing / output-directory issues

```powershell
Get-Location
Get-ChildItem outputs/phase456 -ErrorAction SilentlyContinue
```

Ensure you ran from the repository root and have write permission/free disk space.
An explicit --log-csv path must not already exist. CSV creation occurs after
model initialization; a startup/model failure may leave no CSV.
No processed frame means no MP4. --no-save-video disables MP4; --no-display does
not. The final MP4 is created on shutdown, so stop with Q/Ctrl+C and wait.

After an encoding failure, inspect .video_timing.json errors, .capture.avi,
.timestamps.jsonl and any .finalizing.mp4. Preserve recovery files; do not delete
them to hide a failure. There is no documented automatic spool-resume CLI.

### Saved video speed incorrect

Inspect the matching .video_timing.json, not a previous run's MP4.
Compare measured_seconds and video_seconds. For live sessions the effective FPS
comes from actual frame timestamps; nominal camera FPS is only a spool fallback.
For recorded inputs the timebase is source FPS. Startup/encoding time is excluded.
A one-frame recording uses fallback FPS, and variable timing is represented by
an average, so individual pauses need not reproduce exactly. Resolution changes
split the session into separately timed parts.

## Development and limitations

Keep Phase 4-6 as the active entry point. Do not reconnect the legacy anomaly
model without an explicit architectural decision. Keep missing values unavailable,
wrist/person histories independent and evidence interpretable. Add regression
tests for behavioral changes; preserve CSV names/types where feasible.

RTMPose joint confidence is a pose measurement, not a theft probability.
The rule-based evidence score is not calibrated probability. Preserve this
distinction in downstream UIs and reports. Avoid unnecessary edits to the working
wrapper; upgrading model aliases or the compiled stack needs explicit validation.

Use manual polygons for real fixed-view shelves. Half-frame shelves are only a
demo aid. Track IDs, camera infrastructure and final intent/object verification
belong to upstream/downstream integrations, not this implementation.

Known limits:
- Thresholds and timing are provisional and sensitive to processing rate.
- Camera viewpoint, perspective, movement/mirroring and scale fallback matter.
- Occlusion, ID switches and wrist misdetections can reset or corrupt evidence.
- Normal body proximity can trigger; the OR decision is intentionally broad.
- The standalone selector is not robust crowd tracking.
- Pose cannot prove object pickup, concealment, theft or human intent.
- There is no formal real-world accuracy measurement for this current OR system.
- CPU operation and new hardware/software combinations need their own validation.

### What this onboarding task verified

The existing runtime versions, default model names/cache files, active imports,
CLI defaults, picker controls, CSV schema, OR logic and existing unittest command
were checked locally. The setup checker initialized the two cached models and
ran compiled MMCV NMS on CUDA. pip check reported no broken installed requirements.
Existing functional files and phase456/README.md were left unchanged.

Not verified: a clean-machine Conda/pip installation, future wheel availability
beyond the inspected official MMCV index, the repository's remote URL, a CPU-only
wheel matrix, another developer's driver/device support, or physical accuracy
at a new camera location. This is a documented known-working profile, not an
assertion that every target system was tested.

## First-run checklist

- [ ] Repository cloned/copied; terminal is at its root.
- [ ] Python 3.10 Conda environment created/selected.
- [ ] CUDA Torch pair and developer_setup requirements installed.
- [ ] pip check and setup checker pass; CUDA verified or CPU limitation understood.
- [ ] Both RTMPose and detector weights cached/model initialization succeeds.
- [ ] Correct camera index opens and produces a frame.
- [ ] Skeleton and valid joints appear.
- [ ] DEMO SHELF label/divider appears on the intended screen half.
- [ ] CSV rows save; missing distances remain blank.
- [ ] Hold a valid wrist inside the shelf for sufficient debounce/persistence.
- [ ] Suspicious trigger activates and an explicit reason appears.
- [ ] Press Q and wait; annotated MP4 saves and plays at the measured duration.

Final recommended command:

```powershell
python -m demo.phase456_demo --source 1 --demo-shelf-half left
```
