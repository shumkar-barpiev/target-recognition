from dataclasses import dataclass
from enum import Enum


class MatchResult(Enum):
    FULL_MATCH = "full_match"
    PARTIAL_MATCH = "partial_match"
    NO_MATCH = "no_match"
    IDLE = "idle"


@dataclass(frozen=True)
class Target:
    object_type: str
    color: str


@dataclass(frozen=True)
class DetectedObject:
    object_type: str
    color: str | None
    confidence: float
