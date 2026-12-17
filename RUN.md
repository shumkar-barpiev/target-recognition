# Target Recognition — Live Demonstration

## 1. Connect to Raspberry Pi (Mac terminal)

```bash
ssh target-pi@target-pi.local
```

## 2. Open the project and activate the environment (Pi terminal)

```bash
cd ~/Documents/ES/project/target-recognition
source .venv/bin/activate
```

## 3. Check camera and GPIO (optional, before the demonstration)

```bash
rpicam-hello --list-cameras
python -c "import lgpio; print('GPIO library OK')"
```

Test all three GPIO outputs sequentially (with the LEDs already wired):

```bash
GPIOZERO_PIN_FACTORY=lgpio python -c "from gpiozero import LED; exec('for pin in (17, 22, 27):\n    led = LED(pin)\n    led.blink(on_time=0.5, off_time=0.5, n=2, background=False)\n    led.close()')"
```

## 4. Run on Raspberry Pi

```bash
GPIOZERO_PIN_FACTORY=lgpio APP_ENV=raspberry_pi TARGET=bottle STATE_CHANGE_DELAY=2 python -m src.main
```

| Demonstration | Expected output |
|---|---|
| Empty scene / no reliable detection | All LEDs off |
| Object from another category | Red |
| Another bottle | Yellow |
| Registered target bottle | Green |
| Rapid changes between objects | LED changes only after the new state remains stable for 2 seconds |

## 5. Stop the application

Press `Ctrl+C`.

## 6. Run locally on Mac (backup demonstration)

Open a local terminal in the project root (not the SSH session).

```bash
source .venv/bin/activate
APP_ENV=local TARGET=bottle STATE_CHANGE_DELAY=2 python -m src.main
```

## 7. Raspberry Pi fallback — simulated GPIO only

If physical GPIO fails, stop the application and run:

```bash
GPIOZERO_PIN_FACTORY=mock APP_ENV=raspberry_pi TARGET=bottle STATE_CHANGE_DELAY=2 python -m src.main
```

This still requires a working Pi camera. Physical LEDs will not respond in mock mode.

## 8. Disconnect from Raspberry Pi

After stopping the application:

```bash
deactivate
exit
```
