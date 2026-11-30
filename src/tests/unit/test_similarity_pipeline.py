import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.models import DetectedObject, Target
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.object_crop import crop_object, select_target_object
from src.recognition.object_detector import ObjectDetector
from src.recognition.recognition_service import RecognitionService
from src.recognition.similarity_matcher import SimilarityMatcher
from src.recognition.target_registry import TargetRegistry


class SimilarityPipelineTests(unittest.TestCase):
    def test_reference_and_live_use_identical_target_crop(self):
        # A larger unrelated object must not override the target category.
        image = np.arange(12 * 20 * 3, dtype=np.uint8).reshape(12, 20, 3)
        detector = Mock()
        detector.detect.return_value = [
            DetectedObject("person", .95, (0, 0, 20, 12)),
            DetectedObject("bottle", .9, (5, 2, 9, 10)),
        ]
        extractor = Mock()
        extractor.extract.return_value = np.array([1., 0.])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cv2.imwrite(str(directory / "reference.png"), image)
            target = Target("bottle", directory)
            references = TargetRegistry(extractor, detector).register(target)
            reference_crop = extractor.extract.call_args.args[0].copy()
            service = RecognitionService.__new__(RecognitionService)
            service.target = target
            service.object_detector = detector
            service.feature_extractor = extractor
            service.reference_features = references
            service.similarity_matcher = SimilarityMatcher()
            detected = service.recognize(image)
            live_crop = extractor.extract.call_args.args[0]
            np.testing.assert_array_equal(reference_crop, image[2:10, 5:9])
            np.testing.assert_array_equal(reference_crop, live_crop)
            self.assertEqual(detected.object_type, "bottle")
            self.assertAlmostEqual(detected.similarity, 1.)

    def test_registration_never_falls_back_to_whole_image(self):
        for objects in [[], [DetectedObject("cup", .9, (0, 0, 8, 8))],
                        [DetectedObject("bottle", .9, (30, 30, 40, 40))]]:
            with self.subTest(objects=objects), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                cv2.imwrite(str(directory / "reference.png"), np.zeros((8, 8, 3), np.uint8))
                extractor, detector = Mock(), Mock()
                detector.detect.return_value = objects
                with self.assertRaisesRegex(ValueError, "No valid target images"):
                    TargetRegistry(extractor, detector).register(Target("bottle", directory))
                extractor.extract.assert_not_called()

    def test_skips_bad_reference_but_keeps_valid_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ["bad.png", "good.png"]:
                cv2.imwrite(str(directory / name), np.zeros((8, 8, 3), np.uint8))
            detector, extractor = Mock(), Mock()
            detector.detect.side_effect = [[], [DetectedObject("bottle", .9, (1, 1, 7, 7))]]
            extractor.extract.return_value = np.array([1., 0.])
            references = TargetRegistry(extractor, detector).register(Target("bottle", directory))
            self.assertEqual(len(references), 1)
            self.assertEqual(extractor.extract.call_count, 1)

    def test_crop_clips_bounds_and_rejects_empty_or_inverted_boxes(self):
        image = np.ones((8, 10, 3), np.uint8)
        np.testing.assert_array_equal(
            crop_object(image, DetectedObject("bottle", .9, (-5, -2, 20, 9))), image
        )
        for box in [None, (5, 0, 2, 3), (0, 4, 3, 4), (20, 0, 30, 8)]:
            with self.subTest(box=box):
                self.assertIsNone(crop_object(image, DetectedObject("bottle", .9, box)))

    def test_selection_uses_largest_valid_target(self):
        small = DetectedObject("bottle", .9, (0, 0, 1, 2))
        large = DetectedObject("BOTTLE", .8, (0, 0, 2, 4))
        objects = [small, large, DetectedObject("person", .9, (0, 0, 50, 50))]
        self.assertIs(select_target_object(objects, "bottle"), large)
        self.assertIsNone(select_target_object(objects, "cup"))

    def test_padding_preserves_full_tall_object_and_color_order(self):
        image = np.zeros((100, 20, 3), np.uint8)
        image[:10] = (0, 0, 255)  # BGR red at the top
        image[-10:] = (255, 0, 0)  # BGR blue at the bottom
        prepared = np.asarray(FeatureExtractor.prepare_image(image))
        self.assertEqual(prepared.shape, (224, 224, 3))
        np.testing.assert_array_equal(prepared[0, 112], [255, 0, 0])
        np.testing.assert_array_equal(prepared[-1, 112], [0, 0, 255])
        np.testing.assert_array_equal(prepared[112, 0], [124, 116, 104])

    def test_padding_preserves_full_wide_object(self):
        image = np.full((20, 100, 3), (0, 255, 0), np.uint8)
        prepared = np.asarray(FeatureExtractor.prepare_image(image))
        np.testing.assert_array_equal(prepared[112, 0], [0, 255, 0])
        np.testing.assert_array_equal(prepared[112, -1], [0, 255, 0])
        np.testing.assert_array_equal(prepared[0, 112], [124, 116, 104])

    def test_invalid_images_are_rejected(self):
        for image in [None, np.zeros((0, 3, 3)), np.zeros((3, 3)), np.zeros((3, 3, 4))]:
            with self.subTest(image=image), self.assertRaises(ValueError):
                FeatureExtractor.prepare_image(image)

    def test_cache_is_separate_for_different_target_categories(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cv2.imwrite(str(directory / "reference.png"), np.zeros((8, 8, 3), np.uint8))
            detector = Mock()
            detector.cache_signature.return_value = "detector-v1"
            detector.detect.return_value = [DetectedObject("bottle", .9, (0, 0, 8, 8))]
            extractor = Mock(CACHE_VERSION="v1")
            extractor.extract.return_value = np.array([1., 0.])
            registry = TargetRegistry(extractor, detector, directory / "cache")
            registry.register(Target("bottle", directory))
            with self.assertRaisesRegex(ValueError, "No valid target images"):
                registry.register(Target("cup", directory))
            self.assertEqual(detector.detect.call_count, 2)

    def test_detector_cache_signature_tracks_weights_and_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.pt"
            path.write_bytes(b"first weights")
            with patch("src.recognition.object_detector.YOLO"):
                detector = ObjectDetector(str(path))
            original = detector.cache_signature()
            path.write_bytes(b"other weights")
            self.assertNotEqual(original, detector.cache_signature())
            original = detector.cache_signature()
            detector.image_size = 640
            self.assertNotEqual(original, detector.cache_signature())
            original = detector.cache_signature()
            detector.confidence_threshold = .5
            self.assertNotEqual(original, detector.cache_signature())


if __name__ == "__main__":
    unittest.main()
