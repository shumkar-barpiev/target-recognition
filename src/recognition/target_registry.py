import cv2
import numpy as np

from src.models import Target
from src.recognition.feature_extractor import FeatureExtractor


class TargetRegistry:

    def __init__(
            self,
            feature_extractor: FeatureExtractor
    ):
        self.feature_extractor = feature_extractor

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

        supported_formats = {
            ".jpg", ".jpeg", ".png"
        }

        for image_path in sorted(directory.iterdir()):

            if image_path.suffix.lower() not in supported_formats:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Skipping invalid image: {image_path}")
                continue

            features = self.feature_extractor.extract(image)

            reference_features.append(features)

            print(f"[TARGET] Registered: {image_path.name}")

        if not reference_features:
            raise ValueError("No valid target images found")

        return reference_features
