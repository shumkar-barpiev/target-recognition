from src.models import Target, DetectedObject, MatchResult


class TargetMatcher:

    def __init__(
            self,
            target: Target,
            confidence_threshold: float = 0.70,
            similarity_threshold: float = 0.85
    ):
        self.target = target
        self.confidence_threshold = confidence_threshold
        self.similarity_threshold = similarity_threshold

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

        if detected.similarity is None:
            return MatchResult.IDLE

        if detected.similarity >= self.similarity_threshold:
            return MatchResult.FULL_MATCH

        return MatchResult.PARTIAL_MATCH
