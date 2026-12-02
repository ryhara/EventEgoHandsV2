# Real-time demo

`realtime.py` runs EventEgoHandsV2 live on a DAVIS346 event camera and shows the
detected hand masks and the reconstructed MANO meshes in an OpenCV window.

```
events (last 33.3ms) -> LNES -> YOLO hand masks -> EventEgoHandsV2 -> MANO mesh -> overlay
```

The preprocessing mirrors `src/v2/test.py`, one frame at a time. Only the most
recent window of events is processed, so the view never falls behind the camera.

## Setup

Do the [main setup](../../README.md#setup) first (`uv sync`, hot3d, MANO), then:

**1. Checkpoints** — put them in `data/checkpoints/` (git-ignored):

| File | Used by |
|---|---|
| `real_eventegohands2_mask_filter.pth` | `--preset real` (default), hand mesh |
| `yolo_real.pt` | `--preset real` (default), hand segmentation |
| `eventegohands2_mask_filter.pth` | `--preset synth`, hand mesh |
| `yolo_synth.pt` | `--preset synth`, hand segmentation |

Other locations work with `--checkpoint` / `--yolo`.

**2. Camera permission** — libusb needs write access to the USB device. Either
run the demo with `sudo`, or install a udev rule once (then replug the camera):

```bash
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="152a", MODE="0666"' | sudo tee /etc/udev/rules.d/65-inivation.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

`dv-processing` (camera driver) is installed by `uv sync`.

## Usage

Run from the project root.

```bash
python src/demo/realtime.py                                  # live camera
python src/demo/realtime.py --replay /path/to/EEH-R/data/P06_00   # replay a recorded sequence
python src/demo/realtime.py --record out.mp4                 # also save the view
python src/demo/realtime.py --preset synth                   # N-HOT3D (synthetic) weights
```

`--replay` feeds the `events/events_*.h5` chunks of an EEH-R sequence at their
recorded speed, so the demo can be checked without a camera.

### Keys

| Key | Action |
|---|---|
| `q` / `ESC` | quit |
| `+` / `-` | enlarge / shrink the window |
| `m` | toggle hand masks |
| `b` | toggle bounding boxes |
| `s` | save a screenshot (`demo_<time>.png`) |

### View

- **Left**: events (green = positive, red = negative), YOLO masks, boxes with
  class and confidence.
- **Right**: events and the predicted meshes (blue = left, orange = right).
- Top right: overall FPS, inference time, drawing time.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--preset` | `real` | `real` = EEH-R weights, `synth` = N-HOT3D weights |
| `--conf` | `0.5` | YOLO confidence threshold |
| `--iou` | `0.45` | YOLO NMS IoU threshold |
| `--window-ms` | `33.3` | LNES integration window (training value) |
| `--fps` | `0` | Cap on the processing rate (`0` = as fast as possible) |
| `--smooth-cutoff` | `1.0` | Wrist smoothing strength in Hz; lower = smoother, `0` = off |
| `--smooth-beta` | `5.0` | How quickly smoothing relaxes on fast motion |
| `--mask-tau-ms` | `50` | Mask / box smoothing time constant, `0` = off |
| `--hold-ms` | `100` | Keep a hand this long after its detection drops, `0` = off |
| `--calibration` | EEH-R | OpenCV calibration xml of the camera |
| `--cam-offset` | fitted | Head-frame to camera translation in meters |
| `--scale` / `--zoom` | `2` / `1.5` | Render resolution / window magnification |
| `--serial` | first found | Camera serial number |
| `--half` | off | Run the hand network in fp16 |
| `--no-display`, `--max-frames` | | Headless runs |

`python src/demo/realtime.py -h` lists everything.

## What is shown is not the raw network output

Three things sit between the network and the screen. All can be switched off.

**Smoothing.** Every frame is predicted independently, so the hand position
jitters, mostly in depth. A One-Euro filter is applied to the **wrist position
only**; the mesh is moved rigidly with it, so finger articulation and hand
orientation are the raw per-frame prediction. Masks and boxes are averaged over
`--mask-tau-ms`, and a hand stays visible for `--hold-ms` after its detection
drops. For the raw output:

```bash
python src/demo/realtime.py --smooth-cutoff 0 --mask-tau-ms 0 --hold-ms 0
```

**Coordinate frame (`--preset real`).** EEH-R annotations, and therefore the
predictions, are in the frame of the mocap rigid body on the headset, not of the
event camera. To draw the mesh on the image the demo applies a fixed transform:

```
camera = prediction * (-1, -1, 1) + (-0.033, -0.068, -0.122)   # meters
```

The 180 degree rotation about the optical axis is certain. The translation is
**an estimate**: EEH-R ships no extrinsics, so it was fitted by aligning the
projected predictions with the YOLO masks on P06 (about 11px mean residual on the
box edges). Replace it with `--cam-offset X Y Z` if the real extrinsics are known.

**Intrinsics.** The mesh is projected with the DAVIS346 intrinsics and distortion
from EEH-R `calibration/calibration_20250817.xml`. They are only used for
drawing; the network input is not undistorted. Calibration is needed once per
camera and lens setting, not per run. Pass your own with `--calibration file.xml`
(the OpenCV format used by EEH-R).

## Notes

- **Speed**: about 20ms inference and 8ms drawing with both hands visible on an
  RTX 3060, i.e. 35 FPS or more; faster with one or no hand.
- **`--preset synth`** exists for comparison. The synthetic YOLO detects almost
  nothing on real events at the default threshold. The synthetic hand network can
  still be tried with the real detector:
  `--preset synth --yolo data/checkpoints/yolo_real.pt --roi 260`.
  The mesh overlay of this preset is unverified (no fitted camera transform).
- The camera must be a 346x260 sensor.
