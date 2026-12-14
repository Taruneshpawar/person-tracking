"""Grounding DINO box agreement and SAM 2 shelf outlines in source pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


PROMPTS = "retail shelf. storage rack. supermarket shelving. grocery store shelf."
DISPLAY_PROMPTS = ("freestanding display. center display. merchandise island. "
                   "gondola shelf. endcap display. retail display table.")
BOX_THRESHOLD = 0.28
DISPLAY_THRESHOLD = 0.34
BOX_MATCH_IOU = 0.50
MAX_BOXES = 8


def box_iou(a, b):
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(common.prod())
    return intersection / (float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])) - intersection)


def position_matches(left, right, minimum_iou):
    """Return one-to-one index pairs, strongest overlap first."""
    overlaps = [(box_iou(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right)]
    used_left, used_right = set(), set()
    for overlap, i, j in sorted(overlaps, reverse=True):
        if overlap >= minimum_iou and i not in used_left and j not in used_right:
            yield i, j
            used_left.add(i)
            used_right.add(j)


@dataclass
class BoxTrack:
    detections: dict

    @property
    def box(self):
        return np.median(list(self.detections.values()), axis=0)


@dataclass
class ShelfDetection:
    polygon: np.ndarray
    confidence: float


def stable_boxes(samples):
    tracks = []
    for frame_index, boxes in enumerate(samples):
        used = []
        for i, j in position_matches([track.box for track in tracks], boxes, BOX_MATCH_IOU):
            tracks[i].detections[frame_index] = boxes[j]
            used.append(boxes[j])
        for box in boxes:
            if all(box_iou(box, other) < 0.60 for other in used):
                tracks.append(BoxTrack({frame_index: box}))
                used.append(box)
    required = len(samples) // 2 + 1
    return [track for track in tracks if len(track.detections) >= required]


def mask_outline(mask):
    """Prefer a quadrilateral when it preserves the observed contour."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1:
        return None
    perimeter = cv2.arcLength(contour, True)
    outline = cv2.approxPolyDP(contour, 0.006 * perimeter, True)
    reference = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, cv2.FILLED)
    for epsilon in (0.010, 0.018, 0.025, 0.035):
        corners = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        if len(corners) < 4:
            break
        if len(corners) == 4:
            filled = cv2.fillPoly(np.zeros_like(mask), [corners], 1)
            if np.count_nonzero(filled & reference) >= 0.93 * np.count_nonzero(filled | reference):
                outline = corners
            break
    if len(outline) >= 3 and cv2.contourArea(outline) >= 1:
        return outline.reshape(-1, 2).astype(np.float32)
    return None


class GroundedShelfDetector:
    """Zero-shot detection with box-prompted SAM 2, running on CPU by default."""

    def __init__(self, detector_model, segmenter_model, device="cpu"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device
        self.detector_processor = AutoProcessor.from_pretrained(detector_model)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector_model, use_safetensors=True, disable_custom_kernels=True,
        ).to(device).eval()
        self.segmenter_processor = Sam2Processor.from_pretrained(segmenter_model)
        self.segmenter = Sam2Model.from_pretrained(segmenter_model, use_safetensors=True).to(device).eval()

    def detect_boxes(self, rgb, display=False):
        height, width = rgb.shape[:2]
        prompt = DISPLAY_PROMPTS if display else PROMPTS
        threshold = DISPLAY_THRESHOLD if display else BOX_THRESHOLD
        labels = {"retail display table", "merchandise island", "freestanding display", "center display"}
        inputs = self.detector_processor(images=rgb, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.detector(**inputs)
        detections = self.detector_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=0.20,
            target_sizes=[(height, width)],
        )[0]
        scores = detections["scores"].cpu().numpy()
        boxes = detections["boxes"].cpu().numpy()
        proposals = []
        for index in np.argsort(-scores):
            label = detections["text_labels"][index]
            if display and label not in labels:
                continue
            if not display and not {"shelf", "rack"}.intersection(label.split()):
                continue
            box = np.clip(boxes[index], 0, [width - 1, height - 1, width - 1, height - 1])
            w, h = box[2:] - box[:2]
            if not (w >= 8 and h >= 8 and 0.015 <= w * h / (width * height) <= 0.70):
                continue
            if all(box_iou(box, other) < 0.60 for other, _ in proposals):
                proposals.append((box, float(scores[index])))
            if len(proposals) >= MAX_BOXES:
                break
        return proposals

    def segment_boxes(self, rgb, boxes, display=False):
        inputs = self.segmenter_processor(
            images=rgb, input_boxes=[[box.tolist() for box in boxes]], return_tensors="pt",
        ).to(self.device)
        outputs = self.segmenter(**inputs, multimask_output=display)
        masks = self.segmenter_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
        )[0].numpy().astype(np.uint8)
        for variants, box in zip(masks, boxes):
            # Require a substantial mask in the prompt region. Keep contour
            # detail just beyond the detector box, where an edge can be clipped.
            x1, y1, x2, y2 = np.rint(box).astype(int)
            w, h = x2 - x1 + 1, y2 - y1 + 1
            supported = [(np.count_nonzero(mask[y1:y2 + 1, x1:x2 + 1]), mask) for mask in variants]
            supported = [(inside, mask) for inside, mask in supported
                         if inside >= 0.15 * w * h and inside >= 0.65 * np.count_nonzero(mask)]
            if not supported:
                yield None
                continue
            # A display can span several groups of merchandise. Prefer the
            # object-scale SAM mask to masks that cover a single group.
            _, mask = max(supported, key=lambda item: item[0])
            mx, my = round(0.05 * w), round(0.05 * h)
            mask[:max(0, y1 - my)] = 0
            mask[y2 + my + 1:] = 0
            mask[:, :max(0, x1 - mx)] = 0
            mask[:, x2 + mx + 1:] = 0
            yield mask

    def __call__(self, frames):
        with self.torch.inference_mode():
            images = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
            primary = self._stable_outlines(images)
            accepted_boxes = [box for box, _ in primary]
            displays = self._stable_outlines(images, display=True, exclude=accepted_boxes)
        return [detection for _, detection in primary + displays]

    def _stable_outlines(self, images, display=False, exclude=()):
        required = len(images) // 2 + 1
        proposals = []
        positive_frames = 0
        for index, rgb in enumerate(images):
            sample = [(box, score) for box, score in self.detect_boxes(rgb, display)
                      if all(box_iou(box, other) < 0.50 for other in exclude)]
            proposals.append(sample)
            positive_frames += bool(sample)
            if positive_frames + len(images) - index - 1 < required:
                return []
        tracks = stable_boxes([[box for box, _ in sample] for sample in proposals])
        votes = [np.zeros(images[0].shape[:2], np.uint8) for track in tracks]
        confidences = [[] for track in tracks]
        for index, rgb in enumerate(images):
            candidates = [(i, track.detections[index]) for i, track in enumerate(tracks)
                          if index in track.detections]
            if not candidates:
                continue
            masks = self.segment_boxes(rgb, [box for _, box in candidates], display)
            scores = {id(box): score for box, score in proposals[index]}
            for (i, box), mask in zip(candidates, masks):
                if mask is not None:
                    votes[i] += mask
                    confidences[i].append(scores[id(box)])

        results = []
        for track, vote, scores in zip(tracks, votes, confidences):
            outline = mask_outline((vote >= required).astype(np.uint8))
            box_size = np.prod(track.box[2:] - track.box[:2])
            if outline is not None and cv2.contourArea(outline) >= 0.15 * box_size:
                results.append((track.box, ShelfDetection(outline, float(np.median(scores)))))
        return results


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys

    frames_path, result_path, detector_model, segmenter_model, device = sys.argv[1:]
    cv2.setNumThreads(1)
    detector = GroundedShelfDetector(detector_model, segmenter_model, device)
    detections = detector(np.load(frames_path, allow_pickle=False))
    Path(result_path).write_text(json.dumps([{"polygon": item.polygon.tolist(),
                                            "confidence": item.confidence} for item in detections]),
                                encoding="utf-8")
