
MNNIT SHOPLIFTING DATASET
PROCESSED VERSION
==============================

Classes
-------
0 = normal
1 = shoplifting

Original dataset
----------------
The dataset consists of video clips.

Original resolution:
640x480

Original frame rate:
30 FPS

Preprocessing
-------------
- Video-level split
- 60% train
- 20% validation
- 20% test
- Stratified by class
- One original video clip = one temporal sample
- 16 frames per video
- 8 uniform frames
- 8 motion-weighted frames
- Motion based on frame-to-frame grayscale difference
- Motion scores smoothed before selection
- Aspect-ratio preserving resize
- Letterbox padding
- Final resolution: 224x224
- JPEG quality: 95
- No MediaPipe landmarks
- No permanent augmentation
- No additional temporal clip generation

Metadata
--------
metadata.csv contains:
- selected_frame_indices
- max_motion_score
- original video properties
- split
- class
- label

video_splits.csv:
Exact video-level train/validation/test split.

processing_errors.csv:
Skipped, unreadable, and failed videos.

Important
---------
The split is performed BEFORE frame extraction.
Therefore frames from the same original video cannot
occur in different splits.

Sampling method:
8 uniform + 8 motion-weighted frames.
