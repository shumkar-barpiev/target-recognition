import hashlib
import json
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics import YOLO

from src.models import DetectedObject


class ObjectDetector:

    def __init__(
            self,
            model_path: str = "yolo11n.pt",
            confidence_threshold: float = 0.70,
            image_size: int = 320
    ):
        self.model = YOLO(model_path, task="detect")
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.model_path = model_path

    def cache_signature(self) -> str:
        """Identify the detector weights and settings used to produce crops."""
        model_path = Path(self.model_path)
        if not model_path.exists():
            checkpoint = getattr(self.model, "ckpt_path", None)
            if checkpoint:
                model_path = Path(checkpoint)
        digest = hashlib.sha256(json.dumps({
            "model": str(model_path.resolve()),
            "confidence": self.confidence_threshold,
            "image_size": self.image_size,
            "ultralytics": ultralytics.__version__,
        }, sort_keys=True).encode())
        files = sorted(path for path in model_path.rglob("*") if path.is_file()) \
            if model_path.is_dir() else [model_path]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"Cannot identify detector weights for cache: {path}")
            digest.update(path.name.encode())
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        return digest.hexdigest()

    def detect(
            self,
            frame: np.ndarray
    ) -> list[DetectedObject]:

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device="cpu",
            verbose=False
        )

        detected_objects = []

        for result in results:

            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                object_type = result.names[class_id]

                bounding_box = tuple(
                    int(value)
                    for value in box.xyxy[0].tolist()
                )

                detected_objects.append(
                    DetectedObject(
                        object_type=object_type,
                        confidence=confidence,
                        bounding_box=bounding_box
                    )
                )

        return detected_objects
