from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class MatchResult(Enum):
    FULL_MATCH = "full_match"
    PARTIAL_MATCH = "partial_match"
    NO_MATCH = "no_match"
    IDLE = "idle"


@dataclass(frozen=True)
class Target:
    object_type: str
    reference_directory: Path


@dataclass(frozen=True)
class DetectedObject:
    object_type: str
    confidence: float
    bounding_box: tuple[int, int, int, int] | None = None
    similarity: float | None = None
