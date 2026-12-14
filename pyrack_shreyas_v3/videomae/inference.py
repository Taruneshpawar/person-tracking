"""Run a retail-fine-tuned VideoMAE classifier on completed candidate clips.

This program intentionally rejects generic action-recognition checkpoints.
Only a model whose configured labels include both ``normal`` and
``concealment`` can emit a concealment probability.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from videomae.event_io import iter_completed_events, iter_manifest, utc_now, write_result


def sample_frames(video_path: Path, num_frames: int) -> list[np.ndarray]:
    """Uniformly sample RGB frames from the full raw event clip."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise RuntimeError(f"Video has no frames: {video_path}")
        indices = np.linspace(0, total - 1, num=num_frames, dtype=np.int64)
        frames: list[np.ndarray] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index} from {video_path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        capture.release()


def load_retail_model(model_name: str, device_name: str, strict_weights=False):
    """Import heavy ML dependencies only when inference is explicitly requested."""
    try:
        import torch
        from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
    except ImportError as error:
        raise RuntimeError(
            "VideoMAE dependencies are missing. Install requirements-videomae.txt first."
        ) from error
    device = torch.device(device_name)
    processor = VideoMAEImageProcessor.from_pretrained(model_name)
    model, loading = VideoMAEForVideoClassification.from_pretrained(model_name, output_loading_info=True)
    if strict_weights:
        differences = {key: loading[key] for key in ("missing_keys", "mismatched_keys", "unexpected_keys")
                       if loading.get(key)}
        if differences:
            raise ValueError(f"VideoMAE checkpoint has incompatible weights: {differences}")
    model = model.to(device).eval()
    labels = {str(value).strip().lower(): int(key) for key, value in model.config.id2label.items()}
    required = {"normal", "concealment"}
    if not required.issubset(labels):
        raise ValueError(
            f"{model_name!r} is not a retail concealment classifier. Model labels are "
            f"{list(labels)}; expected at least {sorted(required)}. Fine-tune a model first."
        )
    return torch, processor, model, device, labels


def infer_one(video_path: Path, *, torch, processor, model, device, labels, input_frames: int,
              concealment_threshold: float | None) -> dict[str, Any]:
    frames = sample_frames(video_path, input_frames)
    # See mnnit_dataset.make_collate_fn: VideoMAEImageProcessor takes the
    # video frame sequence positionally in the installed Transformers release.
    inputs = processor(frames, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits[0], dim=-1).detach().cpu().numpy()
    normal = float(probabilities[labels["normal"]])
    concealment = float(probabilities[labels["concealment"]])
    raw_prediction = "concealment" if concealment >= normal else "normal"
    prediction = raw_prediction if concealment_threshold is None else (
        "concealment" if concealment >= concealment_threshold else "normal"
    )
    return {
        "model_name": str(model.config._name_or_path),
        "model_version": "retail-v1-unset",
        "input_frames": input_frames,
        "input_strategy": "uniform_full_frame_raw_event",
        "normal_probability": normal,
        "concealment_probability": concealment,
        "raw_argmax_prediction": raw_prediction,
        "concealment_threshold": concealment_threshold,
        "prediction": prediction,
        "inference_timestamp_utc": utc_now(),
    }


def manifest_result_path(output_dir: str | Path, video_path: str | Path, prediction: str) -> Path:
    """Choose a prediction-specific destination for direct/manifest inference."""
    category_dirs = {"concealment": "concealment", "normal": "non-concealment"}
    try:
        category_dir = category_dirs[prediction]
    except KeyError as error:
        raise ValueError(f"Unsupported VideoMAE prediction: {prediction!r}") from error
    return Path(output_dir) / category_dir / f"{Path(video_path).stem}.videomae.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--events-dir", help="Recursive event directory; processes only status=complete.")
    source.add_argument("--manifest", help="JSONL of labelled/direct test clips.")
    parser.add_argument("--model", required=True, help="Local or Hugging Face retail-fine-tuned VideoMAE checkpoint.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--input-frames", type=int, default=16)
    parser.add_argument("--concealment-threshold", type=float,
                        help="Calibrated concealment probability threshold. Omit only for technical tests.")
    parser.add_argument("--output-dir",
                        help="Required with --manifest; results are grouped by prediction in subfolders.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.input_frames < 2:
        parser.error("--input-frames must be at least 2")
    if args.concealment_threshold is not None and not 0 < args.concealment_threshold < 1:
        parser.error("--concealment-threshold must be between 0 and 1")
    if args.manifest and not args.output_dir:
        parser.error("--output-dir is required with --manifest")

    import torch
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this Python environment has CPU-only PyTorch.")
    torch, processor, model, device, labels = load_retail_model(args.model, device_name)
    records = iter_completed_events(args.events_dir) if args.events_dir else iter_manifest(args.manifest)
    count = 0
    for record in records:
        result = infer_one(record["video_path"], torch=torch, processor=processor, model=model,
                           device=device, labels=labels, input_frames=args.input_frames,
                           concealment_threshold=args.concealment_threshold)
        result.update({"video_path": str(record["video_path"]), "runtime_device": device_name})
        if record["kind"] == "event":
            result.update({"event_id": record["data"].get("event_id"), "camera_id": record["data"].get("camera_id"),
                           "person_id": record["data"].get("person_id"), "pose_trigger_score": record["data"].get("trigger_score")})
            destination = Path(record["metadata_path"]).with_suffix(".videomae.json")
        else:
            result["ground_truth_label"] = record["data"].get("label")
            destination = manifest_result_path(args.output_dir, record["video_path"], result["prediction"])
        write_result(destination, result, overwrite=args.overwrite)
        print(f"{result['prediction']:11} concealment={result['concealment_probability']:.4f} -> {destination}")
        count += 1
    if count == 0:
        print("No completed event clips found; no VideoMAE inference was run.")
    else:
        print(f"Completed VideoMAE inference for {count} clip(s) on {device_name}.")


if __name__ == "__main__":
    main()

