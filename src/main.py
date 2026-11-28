from src.config import TARGET, CONFIDENCE_THRESHOLD
from src.models import DetectedObject
from src.recognition.target_matcher import TargetMatcher


def main():
    matcher = TargetMatcher(
        target=TARGET,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )

    detected_objects = [
        DetectedObject("pen", "blue", 0.95),
        DetectedObject("pen", "yellow", 0.92),
        DetectedObject("shoe", "black", 0.90),
        DetectedObject("pen", "blue", 0.40),
        None
    ]

    print(f"Target: {TARGET.color} {TARGET.object_type}")

    for detected in detected_objects:
        result = matcher.evaluate(detected)

        print(f"Detected: {detected}")
        print(f"Result: {result.value}")
        print("-" * 40)


if __name__ == "__main__":
    main()
