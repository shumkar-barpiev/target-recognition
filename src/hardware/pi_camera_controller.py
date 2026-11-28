import numpy as np

from src.hardware.camera_controller import CameraController


class PiCameraController(CameraController):

    def __init__(
            self,
            width: int = 640,
            height: int = 480
    ):
        self.width = width
        self.height = height

        self.camera = None

    def start(self) -> None:

        from picamera2 import Picamera2

        self.camera = Picamera2()

        try:
            configuration = (
                self.camera.create_video_configuration(
                    main={
                        "size": (self.width, self.height),
                        "format": "RGB888"
                    }
                )
            )

            self.camera.configure(configuration)
            self.camera.start()

        except Exception:
            self.close()
            raise

    def read(self) -> np.ndarray | None:

        if self.camera is None:
            raise RuntimeError("Camera is not initialized")

        return self.camera.capture_array()

    def close(self) -> None:

        if self.camera is not None:
            try:
                self.camera.close()
            finally:
                self.camera = None
