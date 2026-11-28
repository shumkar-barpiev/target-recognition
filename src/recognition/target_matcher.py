from src.models import Target, DetectedObject, MatchResult


class TargetMatcher:

    def __init__(
            self,
            target: Target,
            confidence_threshold: float = 0.70
    ):
        self.target = target
        self.confidence_threshold = confidence_threshold

    def evaluate(
            self,
            detected: DetectedObject | None
    ) -> MatchResult:

        if detected is None:
            return MatchResult.IDLE

        if detected.confidence < self.confidence_threshold:
            return MatchResult.IDLE

        if detected.object_type.lower() != self.target.object_type.lower():
            return MatchResult.NO_MATCH

        if detected.color is None:
            return MatchResult.IDLE

        if detected.color.lower() != self.target.color.lower():
            return MatchResult.PARTIAL_MATCH

        return MatchResult.FULL_MATCH
