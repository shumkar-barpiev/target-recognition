from abc import ABC, abstractmethod

from src.models import MatchResult


class LEDController(ABC):

    @abstractmethod
    def display(self, result: MatchResult) -> None:
        pass

    @abstractmethod
    def turn_off(self) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass
