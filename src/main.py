from time import monotonic, sleep

import cv2
import torch

from src.config import (
    ENVIRONMENT,
    TARGET,
    MODEL_PATH,
    INFERENCE_IMAGE_SIZE,
    MAX_RECOGNITION_FPS,
    STATE_CHANGE_DELAY,
    CPU_THREADS,
    LOG_PERFORMANCE,
    REFERENCE_CACHE_DIR,
    CONFIDENCE_THRESHOLD,
    SIMILARITY_THRESHOLD,
    PARTIAL_SIMILARITY_THRESHOLD,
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
from src.recognition.result_stabilizer import ResultStabilizer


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
    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(CPU_THREADS)

    recognition_service = RecognitionService(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        model_path=MODEL_PATH,
        image_size=INFERENCE_IMAGE_SIZE,
        cache_directory=REFERENCE_CACHE_DIR
    )

    matcher = TargetMatcher(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        similarity_threshold=SIMILARITY_THRESHOLD,
        partial_similarity_threshold=PARTIAL_SIMILARITY_THRESHOLD
    )

    camera = create_camera_controller()
    led_controller = create_led_controller()

    stabilizer = ResultStabilizer(STATE_CHANGE_DELAY)
    previous_result = None
    detected = None
    next_recognition = 0.0
    next_performance_log = 0.0
    recognition_interval = 1.0 / MAX_RECOGNITION_FPS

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

            # Keep draining capture while waiting; never queue old frames.
            # Retain the latest measured overlay between recognition cycles.
            if monotonic() < next_recognition:
                if ENVIRONMENT == "local":
                    draw_detection(frame, detected, stabilizer.current_result)
                    cv2.imshow("Target Recognition", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                sleep(0.005)
                continue

            started = monotonic()
            next_recognition = started + recognition_interval
            detected = recognition_service.recognize(frame)

            result = stabilizer.update(matcher.evaluate(detected))

            if LOG_PERFORMANCE and monotonic() >= next_performance_log:
                timings = recognition_service.last_timings_ms
                print(
                    f"[PERF] detection={timings['detection']:.1f}ms "
                    f"features={timings['features']:.1f}ms "
                    f"recognition={(monotonic() - started) * 1000:.1f}ms"
                )
                next_performance_log = monotonic() + 5.0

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

                draw_detection(frame, detected, result)

                cv2.imshow("Target Recognition", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nApplication stopped")

    finally:
        try:
            camera.close()
        finally:
            try:
                led_controller.close()
            finally:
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

    if detected is not None and detected.bounding_box is not None:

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
