# Target Recognition

A camera-based object recognition project for a computer or Raspberry Pi.
YOLO detects an object category, and MobileNet features compare the detected
object with reference photos of a specific target. The result controls three
LEDs on Raspberry Pi; on a computer, the app shows a camera preview and prints
simulated LED outputs.

| Detection result                                                       | Output |
|------------------------------------------------------------------------| --- |
| Target category, similarity `0.80` or higher                           | Green |
| Target category, similarity `0.50` to below `0.80`                     | Yellow |
| Target category, similarity below `0.50`, or a different category      | Red |
| No detection, low confidence, or no similarity for the target category | Idle: all LEDs off |

Similarity is a cosine score, not a probability. The default detection confidence
threshold is `0.75`. Thresholds are configurable in `src/config.py` and need to
be tested with the actual target and other objects.

## 1. Configure TARGET and reference photos

After cloning the repository, run all commands from the project root (the folder
containing this README and `requirements.txt`). Use Python 3.10 or newer with
compatible PyTorch and torchvision packages.

Select **`TARGET` as an environment variable** when launching the app on either
platform. It defaults to `bottle`:

```sh
TARGET=bottle APP_ENV=local STATE_CHANGE_DELAY=2 python -m src.main
```

This selects the `bottle` category and loads reference photos from
`src/data/targets/bottle/`. To select a cup, put that target's photos in
`src/data/targets/cup/`, then run:

```sh
TARGET=cup APP_ENV=local STATE_CHANGE_DELAY=2 python -m src.main
```

Target names are trimmed and converted to lowercase. Use a category name rather
than a directory path. Category names containing spaces must be quoted, for
example `TARGET="cell phone"`, with photos in `src/data/targets/cell phone/`.
> **Warning: the object category and reference-folder name must match.**
> `TARGET=bottle` sets `object_type="bottle"` and reads photos from
> `src/data/targets/bottle/`. The folder must use the same lowercase name.
> The target must also be an exact category label supported by the YOLO model.
> For example, use `bottle`, not a custom name such as `my_bottle` or
> `power_adapter` unless your model actually supports that label.
> Creating a folder with an arbitrary name does not teach YOLO a new category.
> If the expected folder is missing or has no valid photos, startup fails.
> If the folder exists but the category is unsupported, objects may still be
> detected under other labels, but they will not match the configured target.

| Launch parameter | Required reference folder | Meaning |
| --- | --- | --- |
| `TARGET=bottle` | `src/data/targets/bottle/` | Compare detected bottles with the reference photos |
| `TARGET=cup` | `src/data/targets/cup/` | Compare detected cups with the reference photos |
| `TARGET=my_bottle` | `src/data/targets/my_bottle/` | Will not match unless the detection model supports the exact label `my_bottle` |

Add several clear, tightly cropped photos of the **specific target object**, from
different angles, as `.jpg`, `.jpeg`, or `.png` files. An empty folder prevents
startup. Include the photos in the repository or copy them separately to the Pi.

### How reference matching works

Both reference photos and camera frames now use the same preparation:

1. Detect the configured category with the same YOLO model and settings.
2. Select the largest detection in that category and crop its bounding box,
   clipping coordinates to the image boundaries.
3. Resize the full crop while preserving its aspect ratio, adding padding to
   make a 224 by 224 image. This keeps the top and bottom of tall objects instead
   of cutting them off with a center crop.
4. Convert BGR to RGB, apply ImageNet normalization, extract MobileNet features,
   and compare normalized vectors using cosine similarity.

Reference photos without a detectable target are skipped with a message. The
startup summary reports how many photos were usable. If none are usable, startup
fails with an explanation instead of silently extracting background features.
Use clear photos where the whole object is visible and large enough to detect.
When a photo contains multiple objects in the target category, the largest one
is used; ideally include only the intended target in each reference photo.

Live recognition also prefers the target category over larger unrelated objects.
If multiple target-category objects are visible, only the largest is evaluated
to keep Raspberry Pi computation bounded. Cropping reduces background content
but does not segment the object or remove background inside its bounding box.

After changing preprocessing, test the actual target and other objects again:
higher similarity alone does not establish better identification accuracy.
The configured similarity thresholds are unchanged and may need recalibration.

The `TARGET` environment variable supplies both the category and reference-folder
name for the Python `Target` object. Switching targets requires restarting the
app. `STATE_CHANGE_DELAY` and `APP_ENV` are also environment variables. The
application does not automatically load a `.env` file.

## 2. Run on a computer

Use a webcam accessible through OpenCV. In a macOS or Linux terminal:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run with the bottle target and a two-second state confirmation delay:

```sh
TARGET=bottle APP_ENV=local STATE_CHANGE_DELAY=2 python -m src.main
```

Allow camera access if the operating system prompts for permission. The app
opens a preview and prints LED state changes; it does not access real GPIO pins
in `local` mode. Press **Q** in the preview window or **Ctrl+C** in the terminal
to stop. If necessary, change `CAMERA_INDEX` in `src/config.py` to select your
webcam.

For an existing virtual environment, activate it instead of creating it again.
The first run may download YOLO and MobileNet weights, so internet access is
needed until those weights are available locally.

## 3. Run on Raspberry Pi

Use Raspberry Pi OS with a supported camera connected to the camera ribbon
connector. The current Pi backend uses Picamera2; a USB webcam is not selected
by `APP_ENV=raspberry_pi`.

Clone or update the repository on the Pi, including the latest code and target
photos. From the project root, install the camera dependencies and create a
virtual environment using the system Python:

```sh
sudo apt update
sudo apt install python3-picamera2 python3-venv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-pi.txt
```

`--system-site-packages` lets the virtual environment access the system-installed
Picamera2 and libcamera bindings. If the environment already exists without this
option, create a new environment with system packages enabled.

Connect the LEDs with individual series resistors and a common GND, matching
these settings in `src/config.py`. Power off the Pi before changing wiring.

| LED | BCM GPIO number | Physical header pin |
| --- | --- | --- |
| Green | 17 | 11 |
| Yellow | 22 | 15 |
| Red | 27 | 13 |

The controller uses active-high outputs: GPIO high turns the connected LED on.
Each LED circuit must have a series resistor and the correct LED polarity.
GPIO access also requires a working GPIO Zero pin backend for your Pi model
and appropriate device permissions.

Select **`TARGET` in the launch command** and check that its reference photos are
present on the Pi. For example:

```sh
TARGET=bottle APP_ENV=raspberry_pi STATE_CHANGE_DELAY=2 python -m src.main
```

`APP_ENV=raspberry_pi` selects **both the Picamera2 camera and real GPIO LEDs**.
Without this setting, the default is `local`, which uses simulated LEDs.
Pi mode runs without a preview window, so no monitor is needed. Stop with
**Ctrl+C**; normal shutdown releases the camera and turns off the LEDs.
Prepare the model weights while online before attempting an offline run.

## State stability and performance

A new state must persist across consecutive recognition samples for
`STATE_CHANGE_DELAY` seconds before replacing the current state. The app starts
idle. Brief changes reset the pending transition, including when an object
disappears. The previous state remains visible during confirmation, and slow
inference can add further delay.

For a three-second delay and periodic performance measurements on the Pi:

```sh
TARGET=bottle APP_ENV=raspberry_pi STATE_CHANGE_DELAY=3 LOG_PERFORMANCE=1 python -m src.main
```

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `APP_ENV` | `local` | `local` for webcam/simulated LEDs; `raspberry_pi` for Picamera2/GPIO |
| `TARGET` | `bottle` | Category and reference folder under `src/data/targets/` |
| `STATE_CHANGE_DELAY` | `2` | Confirmation delay in seconds; `0` disables it |
| `MODEL_PATH` | `yolo11n.pt` | Detector weights or an exported NCNN model directory |
| `INFERENCE_IMAGE_SIZE` | `320` | YOLO input size; a positive multiple of 32 |
| `MAX_RECOGNITION_FPS` | `2` | Maximum recognition cycles per second, not a guaranteed rate |
| `CPU_THREADS` | `2` | PyTorch and OpenCV CPU thread setting |
| `LOG_PERFORMANCE` | `0` | Set to `1` for stage timing logs every five seconds |

Camera capture remains at 640 by 480. Lower inference resolution can reduce
small-object detection accuracy. Frames are read and discarded between
recognition cycles without building an application frame queue; driver buffering
can still add latency. The local preview retains the latest measured detection
overlay between cycles. Reference features are cached in
`outputs/reference_features/`; changed images, target categories, detector
weights/settings, crop versions, or extractor versions cause a rebuild. The old
whole-image cache entries are not reused. Delete this directory to force
regeneration. Reference detection is startup work; cached valid features skip
detection and extraction on subsequent starts. Rejected photos are checked again.
Live similarity scores
are always recomputed for evaluated target-category detections.

### Optional: NCNN detector on Raspberry Pi

First establish that the standard run works. To try an ARM-oriented detector
runtime, export the existing model on your laptop:

```sh
yolo export model=yolo11n.pt format=ncnn imgsz=320
```

Copy the entire generated `yolo11n_ncnn_model` directory into the project root
on the Pi. In the Pi virtual environment:

```sh
python -m pip install ncnn
TARGET=bottle APP_ENV=raspberry_pi STATE_CHANGE_DELAY=2 \
  MODEL_PATH="$PWD/yolo11n_ncnn_model" INFERENCE_IMAGE_SIZE=320 \
  LOG_PERFORMANCE=1 python -m src.main
```

Keep export and prediction image sizes consistent. NCNN changes the detector
runtime; MobileNet still uses PyTorch. Compare speed and accuracy on your own Pi.
Timing logs exclude camera capture and display. PyTorch/OpenCV thread settings
do not necessarily control NCNN threads.

