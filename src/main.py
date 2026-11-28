import cv2

from src.config import (
    ENVIRONMENT,
    TARGET,
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    SIMILARITY_THRESHOLD,
    GREEN_LED_PIN,
    YELLOW_LED_PIN,
    RED_LED_PIN
)

from src.models import MatchResult

from src.hardware.camera_factory import create_camera_controller
from src.hardware.led_controller import LEDController
from src.hardware.mock_led_controller import MockLEDController
from src.hardware.gpio_led_controller import GPIOLEDController

from src.recognition.recognition_service import RecognitionService
from src.recognition.target_matcher import TargetMatcher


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
    recognition_service = RecognitionService(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        model_path=MODEL_PATH
    )

    matcher = TargetMatcher(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        similarity_threshold=SIMILARITY_THRESHOLD
    )

    camera = create_camera_controller()
    led_controller = create_led_controller()

    previous_result = None

    print(f"Environment: {ENVIRONMENT}")
    print(f"Target category: {TARGET.object_type}")
    print("Starting recognition system...")

    try:
        camera.start()

        while True:

            frame = camera.read()

            if frame is None:
                print("Failed to capture frame")
                break

            detected = recognition_service.recognize(frame)

            result = matcher.evaluate(detected)

            if result != previous_result:

                led_controller.display(result)

                if detected is not None:
                    print(f"Object: {detected.object_type}")
                    print(f"Confidence: {detected.confidence:.2f}")

                    if detected.similarity is not None:
                        print(f"Similarity: {detected.similarity:.2f}")

                print(f"Result: {result.value}")
                print("-" * 40)

                previous_result = result

            if ENVIRONMENT == "local":

                if detected is not None:
                    draw_detection(frame, detected, result)

                cv2.imshow("Target Recognition", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nApplication stopped")

    finally:
        camera.close()
        led_controller.close()

        if ENVIRONMENT == "local":
            cv2.destroyAllWindows()


def draw_detection(frame, detected, result):
    colors = {
        MatchResult.FULL_MATCH: (0, 255, 0),
        MatchResult.PARTIAL_MATCH: (0, 255, 255),
        MatchResult.NO_MATCH: (0, 0, 255),
        MatchResult.IDLE: (180, 180, 180)
    }

    color = colors[result]

    if detected.bounding_box is not None:

        x1, y1, x2, y2 = detected.bounding_box

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"{detected.object_type} "
            f"{detected.confidence:.2f}"
        )

        if detected.similarity is not None:
            label += f" | sim: {detected.similarity:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    cv2.putText(
        frame,
        result.value.upper(),
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )


if __name__ == "__main__":
    main()
