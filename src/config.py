import os
from pathlib import Path

from src.models import Target

BASE_DIR = Path(__file__).resolve().parent.parent
TARGETS_DIR = BASE_DIR / "src" / "data" / "targets"

ENVIRONMENT = os.getenv("APP_ENV", "local")

# Target configuration
TARGET_NAME = os.getenv("TARGET", "bottle").strip().lower()
if not TARGET_NAME or TARGET_NAME in {".", ".."} or "/" in TARGET_NAME or "\\" in TARGET_NAME:
    raise ValueError("TARGET must be a nonempty category name, not a path")

TARGET = Target(
    object_type=TARGET_NAME,
    reference_directory=TARGETS_DIR / TARGET_NAME
)

# Recognition model
MODEL_PATH = os.getenv("MODEL_PATH", "yolo11n.pt")
INFERENCE_IMAGE_SIZE = int(os.getenv("INFERENCE_IMAGE_SIZE", "320"))
MAX_RECOGNITION_FPS = float(os.getenv("MAX_RECOGNITION_FPS", "2"))
STATE_CHANGE_DELAY = float(os.getenv("STATE_CHANGE_DELAY", "2"))
CPU_THREADS = int(os.getenv("CPU_THREADS", "2"))
LOG_PERFORMANCE = os.getenv("LOG_PERFORMANCE", "0") == "1"
REFERENCE_CACHE_DIR = BASE_DIR / "outputs" / "reference_features"

if INFERENCE_IMAGE_SIZE <= 0 or INFERENCE_IMAGE_SIZE % 32:
    raise ValueError("INFERENCE_IMAGE_SIZE must be a positive multiple of 32")
if not 0 < MAX_RECOGNITION_FPS < float("inf"):
    raise ValueError("MAX_RECOGNITION_FPS must be finite and positive")
if CPU_THREADS < 1:
    raise ValueError("CPU_THREADS must be positive")
if not 0 <= STATE_CHANGE_DELAY < float("inf"):
    raise ValueError("STATE_CHANGE_DELAY must be finite and nonnegative")

CONFIDENCE_THRESHOLD = 0.70
SIMILARITY_THRESHOLD = 0.40
PARTIAL_SIMILARITY_THRESHOLD = 0.20

# GPIO configuration
GREEN_LED_PIN = 17
YELLOW_LED_PIN = 22
RED_LED_PIN = 27

# Camera configuration
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
