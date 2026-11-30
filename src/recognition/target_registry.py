import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.models import Target
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.object_detector import ObjectDetector
from src.recognition.object_crop import CROP_VERSION, crop_object, select_target_object


class TargetRegistry:

    def __init__(
            self,
            feature_extractor: FeatureExtractor,
            object_detector: ObjectDetector,
            cache_directory: Path | None = None
    ):
        self.feature_extractor = feature_extractor
        self.object_detector = object_detector
        self.cache_directory = cache_directory

    def register(
            self,
            target: Target
    ) -> list[np.ndarray]:

        directory = target.reference_directory

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Target directory not found: {directory}"
            )

        reference_features = []
        image_count = 0
        cache_context = None
        if self.cache_directory is not None:
            cache_context = json.dumps({
                "extractor": self.feature_extractor.CACHE_VERSION,
                "detector": self.object_detector.cache_signature(),
                "crop": CROP_VERSION,
                "category": target.object_type.casefold(),
            }, sort_keys=True).encode()

        supported_formats = {
            ".jpg", ".jpeg", ".png"
        }

        for image_path in sorted(directory.iterdir()):

            if not image_path.is_file() or image_path.suffix.lower() not in supported_formats:
                continue
            image_count += 1

            cache_path = None
            if self.cache_directory is not None:
                digest = hashlib.sha256(
                    cache_context + image_path.read_bytes()
                ).hexdigest()
                cache_path = self.cache_directory / f"{digest}.npy"
                try:
                    features = np.load(cache_path, allow_pickle=False)
                    if (features.ndim == 1 and features.size > 0
                            and np.issubdtype(features.dtype, np.floating)
                            and np.isfinite(features).all()
                            and np.isclose(np.linalg.norm(features), 1.0)):
                        reference_features.append(features)
                        print(f"[TARGET] Cached: {image_path.name}")
                        continue
                except (OSError, ValueError, EOFError):
                    pass

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Skipping invalid image: {image_path}")
                continue

            detected = select_target_object(
                self.object_detector.detect(image), target.object_type
            )
            if detected is None:
                print(
                    f"[TARGET] Skipping {image_path.name}: no detectable "
                    f"'{target.object_type}'. Use a clearer photo of the target."
                )
                continue

            cropped_object = crop_object(image, detected)
            if cropped_object is None:
                print(f"[TARGET] Skipping {image_path.name}: invalid object bounding box")
                continue

            features = self.feature_extractor.extract(cropped_object)

            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, features, allow_pickle=False)
                except OSError as error:
                    print(f"[TARGET] Could not cache {image_path.name}: {error}")

            reference_features.append(features)

            print(f"[TARGET] Registered: {image_path.name}")

        if not reference_features:
            raise ValueError(
                f"No valid target images found for '{target.object_type}' in {directory}. "
                "Add clear photos where the detector can locate the target category."
            )

        print(f"[TARGET] Ready: {len(reference_features)}/{image_count} reference images usable")
        return reference_features
