import cv2
import numpy as np

from src.hardware.camera_controller import CameraController


class OpenCVCameraController(CameraController):

    def __init__(
            self,
            camera_index: int = 0,
            width: int = 640,
            height: int = 480
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height

        self.capture = None

    def start(self) -> None:

        self.capture = cv2.VideoCapture(
            self.camera_index
        )

        if not self.capture.isOpened():
            self.close()
            raise RuntimeError("Could not open camera")

        self.capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

    def read(self) -> np.ndarray | None:

        if self.capture is None:
            raise RuntimeError("Camera is not initialized")

        success, frame = self.capture.read()

        if not success:
            return None

        return frame

    def close(self) -> None:

        if self.capture is not None:
            self.capture.release()
            self.capture = None
