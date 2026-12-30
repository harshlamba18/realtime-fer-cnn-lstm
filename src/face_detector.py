"""Detect the largest visible face and return a square RGB crop for the CNN."""

import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "blaze_face_short_range.tflite"


def _eye_angle(keypoints, width: int, height: int) -> float | None:
    """Return the signed correction in degrees, using BlazeFace's first two points."""
    if not keypoints or len(keypoints) < 2:
        return None

    eyes = []
    for point in keypoints[:2]:
        x, y = point.x, point.y
        if x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1):
            return None
        eyes.append((x, y))

    (x1, y1), (x2, y2) = sorted(eyes)
    dx = (x2 - x1) * width
    dy = (y2 - y1) * height
    if dx < 1:
        return None
    return math.degrees(math.atan2(dy, dx))


def _level_crop(
    rgb: np.ndarray, left: int, top: int, side: int, angle: float
) -> np.ndarray:
    """Rotate around the crop center using nearby pixels to fill the corners."""
    height, width = rgb.shape[:2]
    margin = math.ceil(side * (math.sqrt(2) - 1) / 2) + 2
    x0, y0 = left - margin, top - margin
    x1, y1 = left + side + margin, top + side + margin

    # Copy only the local region. Extend its edges where it crosses the frame.
    region = rgb[max(0, y0):min(height, y1), max(0, x0):min(width, x1)]
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        region = np.pad(
            region,
            ((max(0, -y0), max(0, y1 - height)),
             (max(0, -x0), max(0, x1 - width)), (0, 0)),
            mode="edge",
        )

    rotated = Image.fromarray(region).rotate(angle, resample=Image.Resampling.BILINEAR)
    return np.array(rotated.crop((margin, margin, margin + side, margin + side)))


class FaceDetectorWrapper:
    """Reuse one detector in a with block. Set alignment_threshold=None to skip leveling."""

    def __init__(
        self, min_confidence: float = 0.5, *, alignment_threshold: float | None = 10.0
    ):
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1.")
        if alignment_threshold is not None and not 0 <= alignment_threshold <= 90:
            raise ValueError("alignment_threshold must be 0 to 90 degrees or None.")
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing face detector: {MODEL_PATH}")

        self.alignment_threshold = alignment_threshold
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect_and_crop(
        self, frame_bgr: np.ndarray, padding: float = 0.15
    ) -> np.ndarray | None:
        """Accept an OpenCV BGR frame. Return an unscaled RGB crop or None."""
        if not math.isfinite(padding) or padding < 0:
            raise ValueError("padding must be finite and non-negative.")
        if (frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
                or frame_bgr.size == 0 or frame_bgr.dtype != np.uint8):
            raise ValueError("Expected a nonempty uint8 BGR image with three channels.")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        faces = self.detector.detect(image).detections

        # Keep the keypoints belonging to the same box we select.
        largest = None
        max_area = 0
        for face in faces:
            box = face.bounding_box
            if (box.width <= 0 or box.height <= 0
                    or box.origin_x >= width or box.origin_y >= height
                    or box.origin_x + box.width <= 0 or box.origin_y + box.height <= 0):
                continue
            area = box.width * box.height
            if area > max_area:
                largest, max_area = face, area
        if largest is None:
            return None

        box = largest.bounding_box
        side = round(max(box.width, box.height) * (1 + 2 * padding))
        side = min(side, width, height)
        cx = box.origin_x + box.width // 2
        cy = box.origin_y + box.height // 2
        left = min(max(cx - side // 2, 0), width - side)
        top = min(max(cy - side // 2, 0), height - side)

        threshold = self.alignment_threshold
        if threshold is not None:
            angle = _eye_angle(largest.keypoints, width, height)
            if angle is not None and abs(angle) >= threshold:
                return _level_crop(rgb, left, top, side, angle)

        return rgb[top:top + side, left:left + side].copy()

    def close(self) -> None:
        self.detector.close()

    def __enter__(self) -> "FaceDetectorWrapper":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
