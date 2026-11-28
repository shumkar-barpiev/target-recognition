import numpy as np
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
