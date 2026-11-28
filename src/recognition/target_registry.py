import hashlib
from pathlib import Path

import cv2
import numpy as np

from src.models import Target
from src.recognition.feature_extractor import FeatureExtractor


class TargetRegistry:

    def __init__(
            self,
            feature_extractor: FeatureExtractor,
            cache_directory: Path | None = None
    ):
        self.feature_extractor = feature_extractor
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

        supported_formats = {
            ".jpg", ".jpeg", ".png"
        }

        for image_path in sorted(directory.iterdir()):

            if not image_path.is_file() or image_path.suffix.lower() not in supported_formats:
                continue

            cache_path = None
            if self.cache_directory is not None:
                digest = hashlib.sha256(
                    self.feature_extractor.CACHE_VERSION.encode() + image_path.read_bytes()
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

            features = self.feature_extractor.extract(image)

            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, features, allow_pickle=False)
                except OSError as error:
                    print(f"[TARGET] Could not cache {image_path.name}: {error}")

            reference_features.append(features)

            print(f"[TARGET] Registered: {image_path.name}")

        if not reference_features:
            raise ValueError("No valid target images found")

        return reference_features
