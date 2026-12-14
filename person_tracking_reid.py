"""
person_tracking_reid.py

Reusable person detection + tracking + re-identification module.
(Tarunesh's part: Step 3 Person Tracking, Step 5 Object Detection,
Step 6 Re-identification)

WHAT THIS DOES
--------------
Given video frames (one at a time), detects people, and assigns each one
a STABLE person ID that survives brief occlusion and even full
disappearance/reappearance (within a configurable time window), using:
  - RF-DETR for detection
  - ByteTrack for frame-to-frame tracking
  - OSNet (torchreid) for appearance-based re-identification

HOW TO USE THIS (for teammates)
--------------------------------
    import cv2
    from person_tracking_reid import PersonTracker

    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    tracker = PersonTracker(fps=fps, frame_width=width)

    frame_number = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = tracker.process_frame(frame, frame_number)
        # results is a list of dicts, one per detected person, e.g.:
        # [
        #   {
        #     "stable_id": 7,
        #     "bbox": [x1, y1, x2, y2],
        #     "confidence": 0.94,
        #     "class_name": "person",
        #     "frame_number": 44,
        #     "timestamp_sec": 1.76,
        #     "center": [cx, cy]
        #   },
        #   ...
        # ]

        # Optional — only if you want a visual for a demo/debug, not needed
        # by any downstream pipeline stage:
        # annotated = tracker.draw_debug(frame)

        frame_number += 1

See run_demo.py in this folder for a complete working example (also
useful as a template if you need to feed frames from a live camera
instead of a file).

KNOWN LIMITATIONS (read before building on top of this)
---------------------------------------------------------
- Re-identification accuracy is noticeably weaker on overhead/top-down
  camera angles, since most clothing/body detail that ReID normally
  relies on is not visible from directly above. Expect occasional wrong
  re-identifications (a new person given an old ID) even with spatial
  gating enabled. If your downstream logic (pose anomaly / action
  recognition) assumes person IDs are 100% reliable across a full
  session, it should not — treat IDs as "best effort, usually correct,"
  and consider that a person's identity may very rarely swap after a
  long occlusion.
- Only the "person" class is kept by default (see wanted_classes param).
  If you need bags/containers/other objects from the same RF-DETR pass
  (e.g. for hand-object interaction work), pass a wanted_classes dict
  that includes those COCO class ids too — ask Tarunesh for the id
  mapping if unsure, or check RF-DETR's COCO class list.
- This module is STATEFUL — one PersonTracker instance remembers every
  person it has seen. Create ONE instance per video/camera stream and
  call process_frame() on it in strictly increasing frame order. Do not
  share a single instance across multiple unrelated videos/cameras.
- Frame numbers passed to process_frame() must increase by exactly 1
  each call for the same stream (timestamps and re-ID timing windows
  depend on this).

REQUIREMENTS
------------
See requirements.txt in this folder. Key packages: torch, torchvision,
rfdetr, supervision, torchreid, opencv-python.
"""

import cv2
import numpy as np
from rfdetr import RFDETRBase
import supervision as sv
import torchreid
import torch
import torch.nn.functional as F


class PersonTracker:
    """
    Stateful person detection + tracking + re-identification pipeline.

    Create ONE instance per video/camera stream and call process_frame()
    once per frame, in increasing frame-number order. Do not reuse an
    instance across unrelated videos — it remembers everyone it has seen.
    """

    def __init__(
        self,
        fps=25.0,
        frame_width=1280,
        wanted_classes=None,
        detection_threshold=0.3,
        track_activation_threshold=0.25,
        lost_track_buffer=60,
        reid_match_threshold=0.6,
        lost_buffer_seconds=300,
        max_speed_frame_widths_per_sec=0.5,
        box_smoothing_alpha=0.6,
        device=None,
    ):
        """
        Parameters
        ----------
        fps : float
            Frame rate of the video/stream this instance will process.
            Used to convert time-based settings (lost_buffer_seconds,
            max_speed_frame_widths_per_sec) into frame counts / pixels.
            IMPORTANT: pass the real fps of your source, don't leave the
            default if your video/camera isn't ~25fps — it changes how
            "5 minutes" and "plausible movement speed" are interpreted.
        frame_width : int
            Width in pixels of the video/stream. Used for spatial gating
            of re-identification matches.
        wanted_classes : dict[int, str] or None
            COCO class_id -> name to keep from RF-DETR's raw output.
            Defaults to {1: "person"}. Extend this if downstream stages
            need other object classes (bags, containers, etc.) from the
            same detector pass instead of running detection twice.
        detection_threshold : float
            Confidence threshold for RF-DETR to keep a raw detection at
            all, BEFORE it reaches ByteTrack. Kept intentionally low
            (0.3 default) because ByteTrack needs some low-confidence
            boxes to do its own occlusion-recovery matching — don't raise
            this without understanding that tradeoff (see the ByteTrack
            paper: low-score boxes are how it survives occlusion).
        track_activation_threshold, lost_track_buffer : ByteTrack params
            Passed straight to supervision's sv.ByteTrack. lost_track_buffer
            is in FRAMES that ByteTrack will keep a track alive with zero
            detections before dropping it (default here: 60 frames, i.e.
            ~2.4s at 25fps — more tolerant than supervision's own default
            of 30, found to reduce spurious ID churn in crowded scenes).
        reid_match_threshold : float
            Cosine similarity required to accept a re-identification
            match. Lower = more re-identifications but more false
            positives. Tune per camera angle — overhead angles typically
            need this lower than eye-level footage, but going too low
            causes wrong-person matches (see limitations above).
        lost_buffer_seconds : float
            How long (in seconds) a missing person stays eligible for
            re-identification before being forgotten permanently.
        max_speed_frame_widths_per_sec : float
            Spatial gating parameter — max plausible movement speed, as a
            fraction of frame width per second. Prevents matching two
            different people who happen to look similar (e.g. matching
            uniforms) but are in physically implausible locations
            relative to each other. Raise for small/narrow camera views
            where people cross the frame fast; lower for wide static
            overhead views.
        box_smoothing_alpha : float
            Exponential-smoothing strength for the OPTIONAL debug drawing
            only (0-1, higher = smoother but laggier boxes on screen).
            Does not affect the raw boxes returned by process_frame() or
            the crops used for re-identification.
        device : str or None
            'cuda' or 'cpu'. Auto-detected if not specified.
        """
        self.wanted_classes = wanted_classes or {1: "person"}
        self.wanted_ids = list(self.wanted_classes.keys())

        self.detection_threshold = detection_threshold
        self.reid_match_threshold = reid_match_threshold
        self.box_smoothing_alpha = box_smoothing_alpha

        self.fps = fps
        self.frame_width = frame_width
        self.lost_buffer_frames = int(lost_buffer_seconds * fps)
        self.max_pixels_per_frame = (max_speed_frame_widths_per_sec * frame_width) / fps

        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = RFDETRBase()
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
        )
        self.extractor = torchreid.utils.FeatureExtractor(
            model_name='osnet_x1_0', model_path='', device=device
        )

        self._box_annotator = sv.BoxAnnotator()
        self._label_annotator = sv.LabelAnnotator()

        # --- internal state (grows over the life of this instance) ---
        self.raw_to_stable = {}       # raw ByteTrack id -> our stable id
        self.stable_embeddings = {}   # stable id -> running-average embedding
        self.stable_last_seen = {}    # stable id -> last frame index seen active
        self.stable_positions = {}    # stable id -> last known (cx, cy)
        self.lost_gallery = {}        # stable id -> frame index it went missing
        self.smoothed_boxes = {}      # raw id -> smoothed (x1,y1,x2,y2), drawing only
        self.next_stable_id = 1
        self.active_raw_ids_prev_frame = set()

        # kept for optional debug drawing between calls
        self._last_draw_detections = None
        self._last_labels = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_embedding(self, crop_bgr):
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return self.extractor([crop_rgb])[0]

    @staticmethod
    def _box_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _pixel_distance(p1, p2):
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

    def _match_or_mint(self, raw_id, crop, center, frame_number, active_stable_ids_this_frame):
        """Try to re-identify a brand-new raw track against the lost
        gallery (with spatial gating); mint a genuinely new stable_id if
        no plausible match is found."""
        emb = self._get_embedding(crop)
        best_match_id = None
        best_score = 0.0

        for lost_id, lost_frame in list(self.lost_gallery.items()):
            if lost_id in active_stable_ids_this_frame:
                continue  # never match something already active this frame
            frames_missing = frame_number - lost_frame
            if frames_missing > self.lost_buffer_frames:
                continue

            last_pos = self.stable_positions.get(lost_id)
            if last_pos is not None:
                dist = self._pixel_distance(center, last_pos)
                max_allowed_dist = self.max_pixels_per_frame * max(frames_missing, 1)
                if dist > max_allowed_dist:
                    continue  # too far away to plausibly be this person

            score = F.cosine_similarity(
                emb.unsqueeze(0), self.stable_embeddings[lost_id].unsqueeze(0)
            ).item()
            if score > best_score:
                best_score = score
                best_match_id = lost_id

        if best_match_id is not None and best_score >= self.reid_match_threshold:
            stable_id = best_match_id
            del self.lost_gallery[stable_id]
        else:
            stable_id = self.next_stable_id
            self.next_stable_id += 1

        self.raw_to_stable[raw_id] = stable_id
        self.stable_embeddings[stable_id] = emb
        self.stable_last_seen[stable_id] = frame_number
        self.stable_positions[stable_id] = center
        return stable_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process_frame(self, frame, frame_number):
        """
        Run detection + tracking + re-identification on a single frame.

        Parameters
        ----------
        frame : np.ndarray
            A single BGR frame (as read by cv2.VideoCapture).
        frame_number : int
            Index of this frame in the overall video/stream (0-based).
            Call this in strictly increasing order for one stream —
            timestamps and re-ID timing windows depend on it.

        Returns
        -------
        list[dict]
            One dict per detected person this frame:
                {
                    "stable_id": int,
                    "bbox": [x1, y1, x2, y2],   # ints, raw (unsmoothed)
                    "confidence": float,
                    "class_name": str,
                    "frame_number": int,
                    "timestamp_sec": float,
                    "center": [cx, cy],
                }
        """
        detections = self.model.predict(frame, threshold=self.detection_threshold)
        keep_mask = np.isin(detections.class_id, self.wanted_ids)
        detections = detections[keep_mask]
        detections = self.tracker.update_with_detections(detections)

        current_raw_ids = set(detections.tracker_id.tolist()) if len(detections) else set()

        # --- PASS 1: lock in stable IDs already active this frame,
        #             evict any raw_id whose stable_id would conflict ---
        active_stable_ids_this_frame = set()
        for raw_id in detections.tracker_id:
            raw_id = int(raw_id)
            if raw_id in self.raw_to_stable:
                candidate_stable = self.raw_to_stable[raw_id]
                if candidate_stable in active_stable_ids_this_frame:
                    del self.raw_to_stable[raw_id]  # force re-decision in pass 2
                else:
                    active_stable_ids_this_frame.add(candidate_stable)

        results = []

        # --- PASS 2: refresh known tracks, match/mint new ones ---
        for box, raw_id, conf, cls_id in zip(
            detections.xyxy, detections.tracker_id, detections.confidence, detections.class_id
        ):
            raw_id = int(raw_id)
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            center = self._box_center((x1, y1, x2, y2))

            if raw_id in self.raw_to_stable:
                stable_id = self.raw_to_stable[raw_id]
                if frame_number % 15 == 0:
                    new_emb = self._get_embedding(crop)
                    old_emb = self.stable_embeddings[stable_id]
                    self.stable_embeddings[stable_id] = F.normalize((old_emb + new_emb) / 2.0, dim=0)
                self.stable_last_seen[stable_id] = frame_number
                self.stable_positions[stable_id] = center
            else:
                stable_id = self._match_or_mint(raw_id, crop, center, frame_number, active_stable_ids_this_frame)
                active_stable_ids_this_frame.add(stable_id)

            # box smoothing — for optional debug drawing only
            raw_box = np.array([x1, y1, x2, y2], dtype=float)
            if raw_id in self.smoothed_boxes:
                prev = self.smoothed_boxes[raw_id]
                self.smoothed_boxes[raw_id] = (
                    self.box_smoothing_alpha * prev + (1 - self.box_smoothing_alpha) * raw_box
                )
            else:
                self.smoothed_boxes[raw_id] = raw_box

            results.append({
                "stable_id": stable_id,
                "bbox": [x1, y1, x2, y2],
                "confidence": float(conf),
                "class_name": self.wanted_classes.get(int(cls_id), str(cls_id)),
                "frame_number": frame_number,
                "timestamp_sec": round(frame_number / self.fps, 3),
                "center": [center[0], center[1]],
            })

        # --- bookkeeping: who went missing this frame? ---
        missing_raw_ids = self.active_raw_ids_prev_frame - current_raw_ids
        for raw_id in missing_raw_ids:
            stable_id = self.raw_to_stable.get(raw_id)
            if stable_id is not None and stable_id not in self.lost_gallery:
                self.lost_gallery[stable_id] = frame_number
            self.smoothed_boxes.pop(raw_id, None)

        # --- forget anyone gone too long to plausibly reappear ---
        for lost_id in list(self.lost_gallery.keys()):
            if frame_number - self.lost_gallery[lost_id] > self.lost_buffer_frames:
                del self.lost_gallery[lost_id]

        self.active_raw_ids_prev_frame = current_raw_ids

        # stash for optional draw_debug() call
        self._last_draw_detections = detections
        self._last_labels = (
            [f"ID:{self.raw_to_stable.get(int(rid), rid)} person" for rid in detections.tracker_id]
            if len(detections) else []
        )

        return results

    def draw_debug(self, frame):
        """
        OPTIONAL — not needed by any downstream pipeline stage.

        Returns a copy of `frame` annotated with smoothed boxes and
        stable ID labels, using the results from the most recent
        process_frame() call. Useful for demos, debugging, and sanity
        checks; skip entirely in production use to save compute.
        """
        if self._last_draw_detections is None or len(self._last_draw_detections) == 0:
            return frame.copy()

        detections = self._last_draw_detections
        smoothed_xyxy = np.array([
            self.smoothed_boxes.get(int(rid), box)
            for rid, box in zip(detections.tracker_id, detections.xyxy)
        ])
        draw_detections = detections
        draw_detections.xyxy = smoothed_xyxy

        annotated = self._box_annotator.annotate(scene=frame.copy(), detections=draw_detections)
        annotated = self._label_annotator.annotate(
            scene=annotated, detections=draw_detections, labels=self._last_labels
        )
        return annotated

    @property
    def total_unique_people(self):
        """Total number of distinct stable IDs minted so far (includes
        people currently on screen and people who have left/been lost)."""
        return self.next_stable_id - 1