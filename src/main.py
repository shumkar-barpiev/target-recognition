from time import sleep

from src.config import (
    ENVIRONMENT,
    TARGET,
    CONFIDENCE_THRESHOLD,
    GREEN_LED_PIN,
    YELLOW_LED_PIN,
    RED_LED_PIN
)

from src.models import DetectedObject
from src.recognition.target_matcher import TargetMatcher

from src.hardware.led_controller import LEDController
from src.hardware.mock_led_controller import MockLEDController
from src.hardware.gpio_led_controller import GPIOLEDController


def create_led_controller() -> LEDController:
    if ENVIRONMENT == "raspberry_pi":
        return GPIOLEDController(
            green_pin=GREEN_LED_PIN,
            yellow_pin=YELLOW_LED_PIN,
            red_pin=RED_LED_PIN
        )

    if ENVIRONMENT == "local":
        return MockLEDController()

    raise ValueError(f"Unknown environment: {ENVIRONMENT}")


def main():
    matcher = TargetMatcher(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )

    led_controller = create_led_controller()

    detected_objects = [
        DetectedObject("pen", "blue", 0.95),
        DetectedObject("pen", "yellow", 0.92),
        DetectedObject("shoe", "black", 0.90),
        DetectedObject("pen", "blue", 0.40),
        None
    ]

    print(f"Environment: {ENVIRONMENT}")
    print(f"Target: {TARGET.color} {TARGET.object_type}")

    try:
        for detected in detected_objects:
            result = matcher.evaluate(detected)

            print(f"\nDetected: {detected}")
            print(f"Result: {result.value}")

            led_controller.display(result)

            sleep(2)

    except KeyboardInterrupt:
        print("\nApplication stopped")

    finally:
        led_controller.close()


if __name__ == "__main__":
    main()
