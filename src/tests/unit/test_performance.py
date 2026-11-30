import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src import main as application
from src.models import Target, DetectedObject, MatchResult
from src.recognition.object_detector import ObjectDetector
from src.recognition.recognition_service import RecognitionService
from src.recognition.target_registry import TargetRegistry


class PerformanceTests(unittest.TestCase):
    def test_detector_uses_configured_size_and_ncnn_path(self):
        with patch("src.recognition.object_detector.YOLO") as loader:
            loader.return_value.predict.return_value = []
            detector = ObjectDetector("model_ncnn_model", image_size=320)
            detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
            loader.assert_called_once_with("model_ncnn_model", task="detect")
            self.assertEqual(loader.return_value.predict.call_args.kwargs["imgsz"], 320)

    def test_reference_cache_reuse_invalidation_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            photos = directory / "cup"
            photos.mkdir()
            photo = photos / "reference.png"
            cv2.imwrite(str(photo), np.zeros((8, 8, 3), dtype=np.uint8))
            extractor = Mock(CACHE_VERSION="v1")
            extractor.extract.return_value = np.array([1., 0.], dtype=np.float32)
            detector = Mock()
            detector.cache_signature.return_value = "detector-v1"
            detector.detect.return_value = [DetectedObject("cup", .9, (0, 0, 8, 8))]
            registry = TargetRegistry(extractor, detector, directory / "cache")
            target = Target("cup", photos)
            registry.register(target)
            registry.register(target)
            self.assertEqual(extractor.extract.call_count, 1)
            self.assertEqual(detector.detect.call_count, 1)
            next((directory / "cache").glob("*.npy")).write_bytes(b"broken")
            registry.register(target)
            self.assertEqual(extractor.extract.call_count, 2)
            cv2.imwrite(str(photo), np.ones((8, 8, 3), dtype=np.uint8))
            registry.register(target)
            self.assertEqual(extractor.extract.call_count, 3)
            extractor.CACHE_VERSION = "v2"
            registry.register(target)
            self.assertEqual(extractor.extract.call_count, 4)
            detector.cache_signature.return_value = "detector-v2"
            registry.register(target)
            self.assertEqual(extractor.extract.call_count, 5)

    def test_empty_references_still_fail_with_cache_enabled(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            detector = Mock()
            detector.cache_signature.return_value = "detector-v1"
            with self.assertRaisesRegex(ValueError, "No valid target images"):
                TargetRegistry(Mock(CACHE_VERSION="v1"), detector, directory / "cache").register(
                    Target("cup", directory)
                )

    def test_timings_reset_when_feature_extraction_is_skipped(self):
        service = RecognitionService.__new__(RecognitionService)
        service.target = Target("cup", Path("unused"))
        service.object_detector = Mock()
        service.object_detector.detect.return_value = [DetectedObject("cup", .9, (0, 0, 8, 8))]
        service.feature_extractor = Mock()
        service.feature_extractor.extract.return_value = np.array([1., 0.])
        service.similarity_matcher = Mock()
        service.similarity_matcher.compare.return_value = .9
        service.reference_features = [np.array([1., 0.])]
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.assertEqual(service.recognize(frame).similarity, .9)
        service.object_detector.detect.return_value = []
        self.assertIsNone(service.recognize(frame))
        self.assertEqual(service.last_timings_ms["features"], 0.)
        self.assertEqual(service.feature_extractor.extract.call_count, 1)

    def test_rate_limit_reads_fresh_frames_and_cleans_up(self):
        clock = [0.]
        processed = []
        camera = Mock()

        def read():
            clock[0] += .1
            if clock[0] > 1.25:
                return None
            return np.full((8, 8, 3), round(clock[0] * 100), dtype=np.uint8)

        def recognize(frame):
            processed.append((clock[0], int(frame[0, 0, 0])))
            return None

        camera.read.side_effect = read
        service = Mock()
        service.recognize.side_effect = recognize
        leds = Mock()
        with (patch.object(application, "RecognitionService", return_value=service),
              patch.object(application, "create_camera_controller", return_value=camera),
              patch.object(application, "create_led_controller", return_value=leds),
              patch.object(application, "ENVIRONMENT", "raspberry_pi"),
              patch.object(application, "MAX_RECOGNITION_FPS", 2),
              patch.object(application, "LOG_PERFORMANCE", False),
              patch.object(application, "monotonic", side_effect=lambda: clock[0]),
              patch.object(application, "sleep"),
              patch.object(application.torch, "set_num_threads"),
              patch.object(application.cv2, "setNumThreads")):
            application.main()
        self.assertEqual(len(processed), 3)
        for first, second in zip(processed, processed[1:]):
            self.assertGreaterEqual(second[0] - first[0], .5)
        for timestamp, pixel in processed:
            self.assertEqual(pixel, round(timestamp * 100))
        self.assertGreater(camera.read.call_count, len(processed))
        leds.display.assert_called_once_with(MatchResult.IDLE)
        camera.close.assert_called_once()
        leds.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
