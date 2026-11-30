"""Shared object selection and cropping for reference and camera images."""

import numpy as np

from src.models import DetectedObject


CROP_VERSION = "clipped-bounding-box-v1"


def bounding_box_area(detected: DetectedObject) -> int:
    if detected.bounding_box is None:
        return 0
    x1, y1, x2, y2 = detected.bounding_box
    return max(0, x2 - x1) * max(0, y2 - y1)


def select_target_object(
        objects: list[DetectedObject], object_type: str
) -> DetectedObject | None:
    candidates = [
        obj for obj in objects
        if obj.object_type.casefold() == object_type.casefold()
        and bounding_box_area(obj) > 0
    ]
    return max(candidates, key=bounding_box_area, default=None)


def crop_object(
        image: np.ndarray, detected: DetectedObject
) -> np.ndarray | None:
    if detected.bounding_box is None:
        return None
    height, width = image.shape[:2]
    x1, y1, x2, y2 = detected.bounding_box
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]
