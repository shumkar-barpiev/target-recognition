import unittest
from pathlib import Path

from src.models import Target, DetectedObject, MatchResult
from src.recognition.target_matcher import TargetMatcher


class TargetMatcherTests(unittest.TestCase):
    def setUp(self):
        self.target = Target("bottle", Path("unused"))
        self.matcher = TargetMatcher(self.target)

    def test_similarity_bands_and_boundaries(self):
        for score, expected in [
            (-.1, MatchResult.NO_MATCH),
            (0., MatchResult.NO_MATCH),
            (.1999, MatchResult.NO_MATCH),
            (.20, MatchResult.PARTIAL_MATCH),
            (.3999, MatchResult.PARTIAL_MATCH),
            (.40, MatchResult.FULL_MATCH),
            (.90, MatchResult.FULL_MATCH),
        ]:
            with self.subTest(score=score):
                detected = DetectedObject("bottle", .9, similarity=score)
                self.assertEqual(self.matcher.evaluate(detected), expected)

    def test_detection_guards_still_apply(self):
        for detected, expected in [
            (None, MatchResult.IDLE),
            (DetectedObject("bottle", .69, similarity=.9), MatchResult.IDLE),
            (DetectedObject("cup", .9, similarity=.9), MatchResult.NO_MATCH),
            (DetectedObject("bottle", .9), MatchResult.IDLE),
            (DetectedObject("BOTTLE", .70, similarity=.4), MatchResult.FULL_MATCH),
        ]:
            with self.subTest(detected=detected):
                self.assertEqual(self.matcher.evaluate(detected), expected)

    def test_invalid_threshold_order_is_rejected(self):
        with self.assertRaises(ValueError):
            TargetMatcher(self.target, similarity_threshold=.1,
                          partial_similarity_threshold=.2)


if __name__ == "__main__":
    unittest.main()
