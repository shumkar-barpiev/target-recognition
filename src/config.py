import os
from pathlib import Path

from src.models import Target

BASE_DIR = Path(__file__).resolve().parent.parent
TARGETS_DIR = BASE_DIR / "src" / "data" / "targets"

ENVIRONMENT = os.getenv("APP_ENV", "local")

# Target configuration
TARGET = Target(
    object_type="cup",
    reference_directory=TARGETS_DIR / "cup"
)

# Recognition model
MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.70
SIMILARITY_THRESHOLD = 0.85

# GPIO configuration
GREEN_LED_PIN = 17
YELLOW_LED_PIN = 27
RED_LED_PIN = 22

# Camera configuration
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
