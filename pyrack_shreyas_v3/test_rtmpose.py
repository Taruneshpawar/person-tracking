from pathlib import Path

import cv2
import numpy as np

from pose_anomaly_poc.rtmpose_infer import RTMPoseEstimator


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "rtmpose" / "rtmpose-m.onnx"

IMAGE_PATH = (
    PROJECT_ROOT
    / "models"
    / "rtmpose"
    / "extracted"
    / "20230831"
    / "rtmpose_onnx"
    / "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504"
    / "output_onnxruntime.jpg"
)

OUTPUT_PATH = PROJECT_ROOT / "rtmpose_test_output.jpg"


def draw_keypoints(
    image: np.ndarray,
    keypoints: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """Draw detected COCO17 keypoints on an image."""

    output = image.copy()

    for x, y, score in keypoints:
        if score < threshold:
            continue

        cv2.circle(
            output,
            (int(round(x)), int(round(y))),
            4,
            (0, 255, 0),
            -1,
        )

    return output


def main() -> None:
    print("Checking files...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Image not found:\n{IMAGE_PATH}"
        )

    print(f"Model: {MODEL_PATH}")
    print(f"Image: {IMAGE_PATH}")

    # Use CPU first because your CUDA provider currently has
    # a missing cublasLt64_12.dll dependency.
    estimator = RTMPoseEstimator(
        model_path=MODEL_PATH,
        input_size=(192, 256),
        device="cpu",
        keypoint_threshold=0.3,
    )

    detections = estimator.infer(IMAGE_PATH)

    print(
        f"\nNumber of pose detections: "
        f"{len(detections)}"
    )

    if not detections:
        print("No pose detection returned.")
        return

    detection = detections[0]

    print("\nBounding box:")
    print(detection.bbox)

    print("\nBounding-box score:")
    print(detection.bbox_score)

    print("\nKeypoints shape:")
    print(detection.keypoints.shape)

    print("\nKeypoints [x, y, confidence]:")
    print(np.round(detection.keypoints, 2))

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise RuntimeError(
            f"Could not load image: {IMAGE_PATH}"
        )

    result = draw_keypoints(
        image=image,
        keypoints=detection.keypoints,
        threshold=0.3,
    )

    success = cv2.imwrite(
        str(OUTPUT_PATH),
        result,
    )

    if not success:
        raise RuntimeError(
            f"Could not save output image: {OUTPUT_PATH}"
        )

    print(f"\nSaved visualization to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()