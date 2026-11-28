from src.config import (
    ENVIRONMENT,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from src.hardware.camera_controller import CameraController
from src.hardware.opencv_camera_controller import (
    OpenCVCameraController
)
from src.hardware.pi_camera_controller import (
    PiCameraController
)


def create_camera_controller() -> CameraController:
    if ENVIRONMENT == "local":
        return OpenCVCameraController(
            camera_index=CAMERA_INDEX,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT
        )

    if ENVIRONMENT == "raspberry_pi":
        return PiCameraController(
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT
        )

    raise ValueError(
        f"Unknown environment: {ENVIRONMENT}"
    )
