from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from src.models import Target, DetectedObject
from src.recognition.object_detector import ObjectDetector
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.similarity_matcher import SimilarityMatcher
from src.recognition.target_registry import TargetRegistry
from src.recognition.object_crop import bounding_box_area, crop_object, select_target_object


class RecognitionService:

    def __init__(
            self,
            target: Target,
            confidence_threshold: float = 0.70,
            model_path: str = "yolo11n.pt",
            image_size: int = 320,
            cache_directory: Path | None = None
    ):
        self.target = target
        self.last_timings_ms = {"detection": 0.0, "features": 0.0}

        self.object_detector = ObjectDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            image_size=image_size
        )

        self.feature_extractor = FeatureExtractor()
        self.similarity_matcher = SimilarityMatcher()

        registry = TargetRegistry(
            self.feature_extractor,
            self.object_detector,
            cache_directory=cache_directory
        )

        self.reference_features = registry.register(target)

    def recognize(
            self,
            frame: np.ndarray
    ) -> DetectedObject | None:

        self.last_timings_ms = {"detection": 0.0, "features": 0.0}
        started = perf_counter()
        objects = self.object_detector.detect(frame)
        self.last_timings_ms["detection"] = (perf_counter() - started) * 1000

        if not objects:
            return None

        # Prefer the target category so a larger background object cannot hide it.
        # Evaluate one target crop per frame to bound feature-extraction work.
        detected = select_target_object(objects, self.target.object_type)
        if detected is None:
            return max(objects, key=bounding_box_area)

        cropped_object = crop_object(frame, detected)
        if cropped_object is None:
            return detected

        started = perf_counter()
        detected_features = self.feature_extractor.extract(
            cropped_object
        )
        self.last_timings_ms["features"] = (perf_counter() - started) * 1000

        similarity = self.similarity_matcher.compare(
            detected_features,
            self.reference_features
        )

        return replace(
            detected,
            similarity=similarity
        )
