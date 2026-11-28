from src.hardware.led_controller import LEDController
from src.models import MatchResult


class MockLEDController(LEDController):

    def __init__(self):
        self.current_result = MatchResult.IDLE

    def display(self, result: MatchResult) -> None:

        self.current_result = result

        match result:
            case MatchResult.FULL_MATCH:
                print("[LED] GREEN: ON")

            case MatchResult.PARTIAL_MATCH:
                print("[LED] YELLOW: ON")

            case MatchResult.NO_MATCH:
                print("[LED] RED: ON")

            case MatchResult.IDLE:
                print("[LED] All LEDs OFF")

    def turn_off(self) -> None:
        self.display(MatchResult.IDLE)

    def close(self) -> None:
        self.turn_off()
