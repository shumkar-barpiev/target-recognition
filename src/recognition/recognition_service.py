from dataclasses import replace

import numpy as np

from src.models import Target, DetectedObject
from src.recognition.object_detector import ObjectDetector
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.similarity_matcher import SimilarityMatcher
from src.recognition.target_registry import TargetRegistry


class RecognitionService:

    def __init__(
            self,
            target: Target,
            confidence_threshold: float = 0.70,
            model_path: str = "yolo11n.pt"
    ):
        self.target = target

        self.object_detector = ObjectDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold
        )

        self.feature_extractor = FeatureExtractor()
        self.similarity_matcher = SimilarityMatcher()

        registry = TargetRegistry(
            self.feature_extractor
        )

        self.reference_features = registry.register(target)

    def recognize(
            self,
            frame: np.ndarray
    ) -> DetectedObject | None:

        objects = self.object_detector.detect(frame)

        if not objects:
            return None

        # Select the largest detected object.
        detected = max(
            objects,
            key=self._bounding_box_area
        )

        if detected.object_type.lower() != self.target.object_type.lower():
            return detected

        if detected.bounding_box is None:
            return detected

        x1, y1, x2, y2 = detected.bounding_box

        height, width = frame.shape[:2]

        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        cropped_object = frame[y1:y2, x1:x2]

        if cropped_object.size == 0:
            return detected

        detected_features = self.feature_extractor.extract(
            cropped_object
        )

        similarity = self.similarity_matcher.compare(
            detected_features,
            self.reference_features
        )

        return replace(
            detected,
            similarity=similarity
        )

    @staticmethod
    def _bounding_box_area(
            detected: DetectedObject
    ) -> int:

        if detected.bounding_box is None:
            return 0

        x1, y1, x2, y2 = detected.bounding_box

        return max(0, x2 - x1) * max(0, y2 - y1)
