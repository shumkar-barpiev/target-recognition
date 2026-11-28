from math import isfinite
from time import monotonic

from src.models import MatchResult


class ResultStabilizer:
    """Accept a change only after consecutive observations persist long enough."""

    def __init__(self, delay_seconds: float = 2.0):
        if not isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError("delay_seconds must be finite and nonnegative")
        self.delay_seconds = delay_seconds
        self.current_result = MatchResult.IDLE
        self._candidate = MatchResult.IDLE
        self._candidate_since = 0.0

    def update(self, result: MatchResult, now: float | None = None) -> MatchResult:
        now = monotonic() if now is None else now

        if result != self._candidate:
            self._candidate = result
            self._candidate_since = now

        if now - self._candidate_since >= self.delay_seconds:
            self.current_result = self._candidate

        return self.current_result
