import unittest

from src.models import MatchResult as Result
from src.recognition.result_stabilizer import ResultStabilizer


class ResultStabilizerTests(unittest.TestCase):
    def test_waits_before_first_match(self):
        stabilizer = ResultStabilizer(2)
        self.assertEqual(stabilizer.update(Result.FULL_MATCH, 10), Result.IDLE)
        self.assertEqual(stabilizer.update(Result.FULL_MATCH, 11.9), Result.IDLE)
        self.assertEqual(stabilizer.update(Result.FULL_MATCH, 12), Result.FULL_MATCH)

    def test_transient_changes_do_not_replace_current_state(self):
        stabilizer = ResultStabilizer(2)
        stabilizer.update(Result.FULL_MATCH, 0)
        stabilizer.update(Result.FULL_MATCH, 2)
        self.assertEqual(stabilizer.update(Result.PARTIAL_MATCH, 3), Result.FULL_MATCH)
        stabilizer.update(Result.FULL_MATCH, 3.5)
        stabilizer.update(Result.PARTIAL_MATCH, 4)
        self.assertEqual(stabilizer.update(Result.PARTIAL_MATCH, 5), Result.FULL_MATCH)
        self.assertEqual(stabilizer.update(Result.PARTIAL_MATCH, 6), Result.PARTIAL_MATCH)

    def test_removal_also_requires_confirmation(self):
        stabilizer = ResultStabilizer(2)
        stabilizer.update(Result.NO_MATCH, 0)
        stabilizer.update(Result.NO_MATCH, 2)
        self.assertEqual(stabilizer.update(Result.IDLE, 3), Result.NO_MATCH)
        self.assertEqual(stabilizer.update(Result.IDLE, 5), Result.IDLE)

    def test_zero_delay_changes_immediately(self):
        stabilizer = ResultStabilizer(0)
        self.assertEqual(stabilizer.update(Result.FULL_MATCH, 0), Result.FULL_MATCH)
        self.assertEqual(stabilizer.update(Result.NO_MATCH, .1), Result.NO_MATCH)

    def test_rejects_invalid_delays(self):
        for delay in [-1, float("nan"), float("inf")]:
            with self.subTest(delay=delay), self.assertRaises(ValueError):
                ResultStabilizer(delay)


if __name__ == "__main__":
    unittest.main()
