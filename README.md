# target-recognition

Camera-based target recognition with green, yellow, red, and idle outputs.
For a confident detection in the configured category, similarity determines
the result:

| Similarity score | Output |
| --- | --- |
| Below `0.20` | Red |
| `0.20` to below `0.40` | Yellow |
| `0.40` or higher | Green |

Different-category objects are red. Missing or low-confidence detections, or
target-category detections without a similarity score, are idle. Similarity is
a cosine score, not a calibrated probability. Thresholds are configured through
`PARTIAL_SIMILARITY_THRESHOLD` and `SIMILARITY_THRESHOLD` in `src/config.py`.

## Local setup

Use Python 3.10 or newer in a virtual environment:

```sh
pip install -r requirements.txt
python -m src.main
```

Add tightly cropped reference photos of the specific target to
`src/data/targets/cup/` first (`.jpg`, `.jpeg`, or `.png`). The configured category
is `cup`; change `TARGET` in `src/config.py` to select another target. It must
match a category supported by the detection model. Empty reference folders
cannot be used. Initial model loading may download YOLO and MobileNet weights;
prepare these before running offline. Press Q to exit the local preview.

## Performance settings

Settings can be supplied as environment variables:

| Setting | Default | Purpose |
| --- | --- | --- |
| `APP_ENV` | `local` | Use `raspberry_pi` for Pi camera and GPIO LEDs |
| `MODEL_PATH` | `yolo11n.pt` | PyTorch model or exported NCNN directory |
| `INFERENCE_IMAGE_SIZE` | `320` | YOLO input size; positive multiple of 32 |
| `MAX_RECOGNITION_FPS` | `2` | Maximum recognition cycles per second |
| `STATE_CHANGE_DELAY` | `2` | Seconds of consistent results required before changing LED state; `0` disables the delay |
| `CPU_THREADS` | `2` | PyTorch and OpenCV CPU thread setting; benchmark on your board |
| `LOG_PERFORMANCE` | `0` | Set to `1` to log stage timings every five seconds |

Camera capture remains 640 by 480 so feature extraction uses the original crop.
Smaller YOLO inputs can reduce detection accuracy, especially for small objects.
The processing rate is a ceiling, not a guaranteed speed. Inference slower than
500 ms will deliver fewer than two cycles per second. The loop reads and discards
frames between recognition cycles, with no application frame queue. Camera
driver buffering can still affect latency. Preview frames retain the latest
measured detection overlay between cycles. Its coordinates update at the
recognition rate, not the camera rate.

LEDs and the preview state change only after a new result persists across
consecutive recognition samples for `STATE_CHANGE_DELAY` seconds. Brief changes
reset the pending transition. This includes entering idle when an object is
removed, so the previous state may remain visible during that delay. Startup
begins in idle. Confirmation occurs on the first recognition sample at or after
the delay, so slow inference can add more latency. To require three seconds:

```sh
STATE_CHANGE_DELAY=3 python -m src.main
```

Reference feature vectors are cached in `outputs/reference_features/` (ignored
by Git). Image content and extractor version determine the cache key. Invalid
entries are recomputed; deleting this directory forces a rebuild. The cache
reduces startup extraction work, but MobileNet still loads for live recognition.
There is no reuse of old live similarity scores.

## Raspberry Pi and NCNN

On Raspberry Pi OS, install the system Picamera2 package and GPIO support.
For a virtual environment, make system packages visible when creating it:

```sh
sudo apt install python3-picamera2 python3-venv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-pi.txt
```

Export the existing YOLO11n model on your laptop:

```sh
yolo export model=yolo11n.pt format=ncnn imgsz=320
```

Copy the entire generated `yolo11n_ncnn_model` directory to the project directory
on the Pi, install the NCNN runtime, then run:

```sh
pip install ncnn
APP_ENV=raspberry_pi MODEL_PATH="$PWD/yolo11n_ncnn_model" \
  INFERENCE_IMAGE_SIZE=320 LOG_PERFORMANCE=1 python -m src.main
```

Use the same inference size for export and prediction. NCNN accelerates the
detector; MobileNet still uses PyTorch. No model export is included in this
repository. Compare measured detection and feature times with the PyTorch
baseline, then test accuracy on your target and other cups. Stage timings exclude
capture and display and are not a full end-to-end latency measurement. Thread
settings apply to PyTorch and OpenCV, not necessarily the NCNN runtime.

## Checks

```sh
python -m unittest discover -s src/tests/unit -p 'test_*.py'
```

These tests use synthetic images and mocked hardware/models. They do not
establish real recognition accuracy or Raspberry Pi performance.
