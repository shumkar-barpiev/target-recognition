from src.hardware.led_controller import LEDController
from src.models import MatchResult


class GPIOLEDController(LEDController):

    def __init__(
            self,
            green_pin: int,
            yellow_pin: int,
            red_pin: int
    ):
        from gpiozero import LED

        self.green = LED(green_pin, initial_value=False)
        self.yellow = LED(yellow_pin, initial_value=False)
        self.red = LED(red_pin, initial_value=False)

    def display(self, result: MatchResult) -> None:

        self.turn_off()

        match result:
            case MatchResult.FULL_MATCH:
                self.green.on()

            case MatchResult.PARTIAL_MATCH:
                self.yellow.on()

            case MatchResult.NO_MATCH:
                self.red.on()

            case MatchResult.IDLE:
                pass

    def turn_off(self) -> None:
        self.green.off()
        self.yellow.off()
        self.red.off()

    def close(self) -> None:
        self.turn_off()

        self.green.close()
        self.yellow.close()
        self.red.close()
