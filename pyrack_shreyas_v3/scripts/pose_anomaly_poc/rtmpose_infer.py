from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class PoseDetection:
    """
    Represents one pose detection.

    keypoints:
        NumPy array with shape (17, 3)
        Each row is [x, y, confidence].

    bbox:
        Bounding box in full-image coordinates:
        [x1, y1, x2, y2].

    bbox_score:
        Confidence score associated with the detection.
    """

    keypoints: np.ndarray
    bbox: np.ndarray
    bbox_score: float

    @property
    def center(self) -> np.ndarray:
        """Return the center of the bounding box."""

        if not np.all(np.isfinite(self.bbox)):
            xy = self.keypoints[:, :2]
            scores = self.keypoints[:, 2]

            valid = (
                np.isfinite(xy).all(axis=1)
                & (scores > 0)
            )

            if np.any(valid):
                return xy[valid].mean(axis=0)

            return np.array(
                [np.nan, np.nan],
                dtype=np.float32,
            )

        x1, y1, x2, y2 = self.bbox

        return np.array(
            [
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
            ],
            dtype=np.float32,
        )

    @property
    def area(self) -> float:
        """Return bounding-box area."""

        if not np.all(np.isfinite(self.bbox)):
            return 0.0

        x1, y1, x2, y2 = self.bbox

        return float(
            max(0.0, x2 - x1)
            * max(0.0, y2 - y1)
        )


class RTMPoseEstimator:
    """
    RTMPose inference using ONNX Runtime.

    Model:
        RTMPose-M COCO17

    Input:
        [batch, 3, 256, 192]

    Outputs:
        simcc_x: [batch, 17, 384]
        simcc_y: [batch, 17, 512]

    Returned keypoints:
        [17, 3] => x, y, confidence
    """

    def __init__(
        self,
        *,
        model_path: str | Path,
        input_size: tuple[int, int] = (192, 256),
        device: str = "cpu",
        keypoint_threshold: float = 0.3,
    ) -> None:
        """
        Parameters
        ----------
        model_path:
            Path to the RTMPose ONNX model.

        input_size:
            (width, height).
            For this model: (192, 256).

        device:
            "cpu" or "cuda".

        keypoint_threshold:
            Keypoints below this confidence are set to zero.
        """

        self.model_path = str(model_path)
        self.input_size = input_size
        self.keypoint_threshold = keypoint_threshold

        requested_device = device.lower()

        available_providers = ort.get_available_providers()

        if (
            requested_device == "cuda"
            and "CUDAExecutionProvider" in available_providers
        ):
            providers = [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

            if requested_device == "cuda":
                print(
                    "Warning: CUDAExecutionProvider is unavailable. "
                    "Falling back to CPU."
                )

        self.session = ort.InferenceSession(
            self.model_path,
            providers=providers,
        )

        self.input_name = self.session.get_inputs()[0].name

        print("\nRTMPose ONNX initialized")
        print(f"Model: {self.model_path}")
        print(f"Providers: {self.session.get_providers()}")

        print("Inputs:")
        for item in self.session.get_inputs():
            print(
                f"  {item.name}: "
                f"shape={item.shape}, type={item.type}"
            )

        print("Outputs:")
        for item in self.session.get_outputs():
            print(
                f"  {item.name}: "
                f"shape={item.shape}, type={item.type}"
            )

    def infer(
        self,
        image_or_path: str | Path | np.ndarray,
    ) -> list[PoseDetection]:
        """
        Run pose estimation on a full image.

        This method is useful for initial model validation.

        Note:
            RTMPose is a top-down pose estimator. For the final
            tracking pipeline, use infer_on_bbox() for each tracked
            person's bounding box.
        """

        image = self._load_image(image_or_path)

        image_height, image_width = image.shape[:2]

        input_tensor = self._preprocess(image)

        outputs = self.session.run(
            None,
            {
                self.input_name: input_tensor,
            },
        )

        simcc_x, simcc_y = self._identify_simcc_outputs(outputs)

        keypoints = self._decode_simcc(
            simcc_x=simcc_x,
            simcc_y=simcc_y,
            original_width=image_width,
            original_height=image_height,
        )

        bbox = np.array(
            [
                0.0,
                0.0,
                float(image_width),
                float(image_height),
            ],
            dtype=np.float32,
        )

        valid_scores = keypoints[:, 2]
        valid_scores = valid_scores[valid_scores > 0]

        bbox_score = (
            float(np.mean(valid_scores))
            if len(valid_scores) > 0
            else 0.0
        )

        return [
            PoseDetection(
                keypoints=keypoints,
                bbox=bbox,
                bbox_score=bbox_score,
            )
        ]

    def infer_on_bbox(
        self,
        image: np.ndarray,
        bbox: list[float] | tuple[float, float, float, float] | np.ndarray,
    ) -> PoseDetection | None:
        """
        Run pose estimation on a person crop and map keypoints
        back to full-image coordinates.

        Parameters
        ----------
        image:
            Full BGR image in HWC format.

        bbox:
            Person bounding box in full-image coordinates:
            [x1, y1, x2, y2].

        Returns
        -------
        PoseDetection or None
            Pose keypoints are returned in full-image coordinates.
        """

        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.ndim != 3:
            raise ValueError(
                f"Expected HWC image, got {image.shape}"
            )

        image_height, image_width = image.shape[:2]

        x1, y1, x2, y2 = [
            float(value)
            for value in bbox
        ]

        # Clamp the bounding box to the image boundaries.
        x1 = max(0.0, min(x1, image_width - 1))
        y1 = max(0.0, min(y1, image_height - 1))
        x2 = max(0.0, min(x2, image_width))
        y2 = max(0.0, min(y2, image_height))

        if x2 <= x1 or y2 <= y1:
            return None

        # Convert to integer crop coordinates.
        crop_x1 = int(round(x1))
        crop_y1 = int(round(y1))
        crop_x2 = int(round(x2))
        crop_y2 = int(round(y2))

        crop = image[
            crop_y1:crop_y2,
            crop_x1:crop_x2,
        ]

        if crop.size == 0:
            return None

        crop_height, crop_width = crop.shape[:2]

        input_tensor = self._preprocess(crop)

        outputs = self.session.run(
            None,
            {
                self.input_name: input_tensor,
            },
        )

        simcc_x, simcc_y = self._identify_simcc_outputs(outputs)

        crop_keypoints = self._decode_simcc(
            simcc_x=simcc_x,
            simcc_y=simcc_y,
            original_width=crop_width,
            original_height=crop_height,
        )

        # Map crop coordinates back to full-frame coordinates.
        crop_keypoints[:, 0] += crop_x1
        crop_keypoints[:, 1] += crop_y1

        valid_scores = crop_keypoints[:, 2]
        valid_scores = valid_scores[valid_scores > 0]

        bbox_score = (
            float(np.mean(valid_scores))
            if len(valid_scores) > 0
            else 0.0
        )

        full_bbox = np.array(
            [
                crop_x1,
                crop_y1,
                crop_x2,
                crop_y2,
            ],
            dtype=np.float32,
        )

        return PoseDetection(
            keypoints=crop_keypoints.astype(np.float32),
            bbox=full_bbox,
            bbox_score=bbox_score,
        )

    @staticmethod
    def _load_image(
        image_or_path: str | Path | np.ndarray,
    ) -> np.ndarray:
        """Load an image from a path or accept an existing NumPy image."""

        if isinstance(image_or_path, (str, Path)):
            image = cv2.imread(str(image_or_path))

            if image is None:
                raise FileNotFoundError(
                    f"Could not read image: {image_or_path}"
                )

            return image

        if not isinstance(image_or_path, np.ndarray):
            raise TypeError(
                "Expected an image path or numpy.ndarray"
            )

        if image_or_path.ndim != 3:
            raise ValueError(
                f"Expected HWC image, got "
                f"shape={image_or_path.shape}"
            )

        if image_or_path.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel image, got "
                f"shape={image_or_path.shape}"
            )

        return image_or_path

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess BGR image into NCHW float32 tensor.

        Model input:
            [1, 3, 256, 192]
        """

        input_width, input_height = self.input_size

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        resized = cv2.resize(
            image_rgb,
            (input_width, input_height),
            interpolation=cv2.INTER_LINEAR,
        )

        resized = resized.astype(np.float32) / 255.0

        # RTMPose standard normalization.
        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )

        resized = (resized - mean) / std

        # HWC -> CHW -> NCHW.
        tensor = np.transpose(
            resized,
            (2, 0, 1),
        )

        tensor = np.expand_dims(
            tensor,
            axis=0,
        )

        return tensor.astype(np.float32)

    @staticmethod
    def _identify_simcc_outputs(
        outputs: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Identify SimCC X and Y outputs.

        For this exact model:

            simcc_x: [batch, 17, 384]
            simcc_y: [batch, 17, 512]
        """

        if len(outputs) < 2:
            raise RuntimeError(
                f"Expected at least two outputs, "
                f"got {len(outputs)}."
            )

        candidates = [
            np.asarray(output)
            for output in outputs
            if np.asarray(output).ndim == 3
        ]

        if len(candidates) < 2:
            raise RuntimeError(
                "Could not find two 3D SimCC outputs. "
                f"Output shapes: "
                f"{[np.asarray(x).shape for x in outputs]}"
            )

        simcc_x = None
        simcc_y = None

        for output in candidates:
            if output.shape[1] != 17:
                continue

            if output.shape[-1] == 384:
                simcc_x = output

            elif output.shape[-1] == 512:
                simcc_y = output

        if simcc_x is None or simcc_y is None:
            raise RuntimeError(
                "Expected output shapes "
                "[batch, 17, 384] and [batch, 17, 512]. "
                f"Received: "
                f"{[output.shape for output in candidates]}"
            )

        return simcc_x, simcc_y

    def _decode_simcc(
        self,
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> np.ndarray:
        """
        Decode SimCC outputs into [17, 3] keypoints.

        SimCC split ratio:
            2.0

        The model output dimensions are:
            X: 192 * 2 = 384
            Y: 256 * 2 = 512
        """

        simcc_x = np.asarray(simcc_x)[0]
        simcc_y = np.asarray(simcc_y)[0]

        if simcc_x.shape != (17, 384):
            raise RuntimeError(
                f"Unexpected simcc_x shape: "
                f"{simcc_x.shape}"
            )

        if simcc_y.shape != (17, 512):
            raise RuntimeError(
                f"Unexpected simcc_y shape: "
                f"{simcc_y.shape}"
            )

        # Argmax gives the most likely coordinate for each keypoint.
        x_indices = np.argmax(
            simcc_x,
            axis=1,
        )

        y_indices = np.argmax(
            simcc_y,
            axis=1,
        )

        # RTMPose SimCC split ratio.
        simcc_split_ratio = 2.0

        # Convert SimCC coordinates to model-input coordinates.
        x_coordinates = (
            x_indices.astype(np.float32)
            / simcc_split_ratio
        )

        y_coordinates = (
            y_indices.astype(np.float32)
            / simcc_split_ratio
        )

        # Map model-input coordinates to original-image coordinates.
        input_width, input_height = self.input_size

        x_coordinates = (
            x_coordinates
            / float(input_width)
            * float(original_width)
        )

        y_coordinates = (
            y_coordinates
            / float(input_height)
            * float(original_height)
        )

        # Use the maximum values as confidence-like scores.
        #
        # The exported ONNX model returns SimCC scores. We normalize
        # them using sigmoid to obtain values in approximately [0, 1].
        x_scores = np.max(
            simcc_x,
            axis=1,
        )

        y_scores = np.max(
            simcc_y,
            axis=1,
        )

        x_scores = self._sigmoid(x_scores)
        y_scores = self._sigmoid(y_scores)

        scores = np.sqrt(
            x_scores * y_scores
        )

        keypoints = np.stack(
            [
                x_coordinates,
                y_coordinates,
                scores.astype(np.float32),
            ],
            axis=1,
        )

        keypoints[
            keypoints[:, 2] < self.keypoint_threshold,
            2,
        ] = 0.0

        return keypoints.astype(np.float32)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid."""

        values = np.clip(
            values,
            -50.0,
            50.0,
        )

        return 1.0 / (
            1.0 + np.exp(-values)
        )


def select_largest_detection(
    detections: list[PoseDetection],
) -> PoseDetection | None:
    """Select the detection with the largest bounding box."""

    if not detections:
        return None

    return max(
        detections,
        key=lambda detection: (
            detection.area,
            detection.bbox_score,
        ),
    )


def select_nearest_detection(
    detections: list[PoseDetection],
    previous_center: np.ndarray | None,
) -> PoseDetection | None:
    """Select the detection nearest to a previous center."""

    if not detections:
        return None

    if (
        previous_center is None
        or not np.all(np.isfinite(previous_center))
    ):
        return select_largest_detection(detections)

    return min(
        detections,
        key=lambda detection: float(
            np.linalg.norm(
                detection.center - previous_center
            )
        ),
    )