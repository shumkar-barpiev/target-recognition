import os

from src.models import Target

# Application environment
ENVIRONMENT = os.getenv("APP_ENV", "local")

# Target configuration
TARGET = Target(
    object_type="pen",
    color="blue"
)

# Recognition configuration
CONFIDENCE_THRESHOLD = 0.70

# GPIO configuration
GREEN_LED_PIN = 17
YELLOW_LED_PIN = 27
RED_LED_PIN = 22

# Camera configuration
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
