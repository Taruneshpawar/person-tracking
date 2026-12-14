# Stable person tracking plus RTMPose handoff

## What this package does

```text
video frame
-> RF-DETR person detection
-> ByteTrack association
-> OSNet Re-ID stable ID
-> tracker bbox + stable ID
-> RTMPose top-down keypoints for that bbox
-> annotated MP4 + frame-grouped JSON
```

`RTMPose` never creates person IDs. `person_id` in the JSON is always
`PersonTracker`'s `stable_id`.

## Files that matter

- `../person tracking/person_tracking_reid.py` — unchanged RF-DETR, ByteTrack and OSNet tracker.
- `run_pipeline.py` — integration entry point.
- `pose_anomaly_poc/rtmpose_infer.py` — existing MMPose model wrapper.
- `phase456/phase4_pose.py` — existing bbox-aware, top-down RTMPose adapter.
- `requirements-tracking-pose.txt` — combined runtime manifest.

Keep this folder layout when sharing. `run_pipeline.py` deliberately locates the
tracker at the sibling path `../person tracking/person_tracking_reid.py`.

## Required runtime

Use a fresh Windows x64 Conda environment with Python 3.10. The project expects
Torch 2.1/CUDA 12.1 because the compiled MMCV 2.1 wheel is matched to that
combination. Do not use `mmcv-lite`; MMPose/MMDetection need compiled `mmcv`.

```powershell
conda create -n pyrack_tracking_pose python=3.10.21 pip -y
conda activate pyrack_tracking_pose

python -m pip install "torch==2.1.0" "torchvision==0.16.0" --index-url https://download.pytorch.org/whl/cu121
python -m pip install --find-links https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html --only-binary=mmcv -r pyrack_shreyas_v3/requirements-tracking-pose.txt
python -m pip check
```

If `xtcocotools` or `pycocotools` falls back to a source build, install Microsoft
C++ Build Tools with MSVC and a Windows SDK, then repeat the final command.

The first RTMPose initialization downloads/caches the default RTMPose-M pose
weight and the RTMDet person-detector weight used by the wrapper. The actual
tracked-bbox loop bypasses detector inference, but the existing wrapper still
initializes it.

## Run

From the outer folder that contains both `person tracking/` and
`pyrack_shreyas_v3/`:

```powershell
python pyrack_shreyas_v3/run_pipeline.py --input pyrack_shreyas_v3/input/test_video.mp4 --max-frames 60
```

For the complete test video, omit `--max-frames`.

Optional arguments:

```text
--device cuda:0
--output-video pyrack_shreyas_v3/outputs/tracked_pose_output.mp4
--output-json pyrack_shreyas_v3/outputs/tracked_pose_results.json
--detection-threshold 0.3
--keypoint-threshold 0.3
```

## Output contract

`tracked_pose_results.json` is grouped by frame:

```json
{
  "frame_number": 120,
  "timestamp_sec": 4.0,
  "persons": [
    {
      "person_id": 7,
      "bbox": [100.0, 40.0, 240.0, 420.0],
      "tracking_confidence": 0.91,
      "pose_valid": true,
      "valid_joint_count": 17,
      "keypoints": [[x, y, confidence]]
    }
  ]
}
```

Keypoints are COCO-17 `[x, y, confidence]` in original video-frame pixel
coordinates. No crop offset is added. A tracked person with an unavailable pose
is still emitted with `pose_valid: false`, `valid_joint_count: 0`, and
`keypoints: []`.

## Verification checklist

1. `python pyrack_shreyas_v3/developer_setup/verify_setup.py --load-model` succeeds.
2. The video opens and `run_pipeline.py` starts both tracker and RTMPose.
3. The output video shows green tracker boxes/IDs and skeletons.
4. The JSON has one `frames` entry per written video frame.
5. Every `person_id` originates from the tracker, never pose-order indexing.

## Scope and limits

This package performs only person tracking plus pose extraction. It does not
run concealment detection, anomaly/action classification, alerting, databases or
web APIs. Stable IDs are best-effort: OSNet Re-ID can still make errors after
long occlusion or on top-down camera angles.
