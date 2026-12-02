# Real-time demo

Runs EventEgoHandsV2 live on a DAVIS346 event camera and shows the hand masks
and the reconstructed MANO meshes.

## Usage

Run from the project root. Checkpoints are read from `data/checkpoints/`.

```bash
sudo .venv/bin/python src/demo/realtime.py                                # live camera
sudo .venv/bin/python src/demo/realtime.py --record out.mp4               # also save the view
sudo .venv/bin/python src/demo/realtime.py --replay /path/to/EEH-R/data/P06_00   # replay a recorded sequence
sudo .venv/bin/python src/demo/realtime.py --preset synth                 # N-HOT3D (synthetic) weights
```

Keys: `q` / `ESC` quit, `+` / `-` resize the window, `m` masks, `b` boxes,
`s` screenshot.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--preset` | `real` | `real` = EEH-R weights, `synth` = N-HOT3D weights |
| `--checkpoint` / `--yolo` | from preset | Hand network / YOLO weights |
| `--conf` | `0.7` | YOLO confidence threshold |
| `--iou` | `0.45` | YOLO NMS IoU threshold |
| `--window-ms` | `33.3` | LNES integration window |
| `--fps` | `0` | Cap on the processing rate (`0` = as fast as possible) |
| `--smooth-cutoff` | `1.0` | Wrist smoothing in Hz; lower = smoother, `0` = off |
| `--smooth-beta` | `5.0` | How quickly smoothing relaxes on fast motion |
| `--mask-tau-ms` | `50` | Mask / box smoothing time constant, `0` = off |
| `--hold-ms` | `100` | Keep a hand this long after its detection drops, `0` = off |
| `--calibration` | EEH-R | OpenCV calibration xml of the camera |
| `--cam-offset` | fitted | Head-frame to camera translation in meters |
| `--scale` / `--zoom` | `2` / `1.5` | Render resolution / window magnification |
| `--serial` | first found | Camera serial number |
| `--half` | off | Run the hand network in fp16 |
| `--no-display`, `--max-frames` | | Headless runs |

`-h` lists everything.
