#!/usr/bin/env python3
"""Real-time EventEgoHandsV2 demo for a DAVIS346 event camera.

Pipeline (identical to src/v2/test.py, one frame at a time):
    events (last 33ms) -> LNES 260x260 -> resize 224 -> YOLO hand masks
    -> EventEgoHandsV2 -> MANO meshes -> OpenCV overlay

Usage (from the project root):
    python src/demo/realtime.py                      # live camera
    python src/demo/realtime.py --replay /path/to/EEH-R/data/P06_00
    python src/demo/realtime.py --record out.mp4     # also save the view

    python src/demo/realtime.py --preset synth       # N-HOT3D (synthetic) weights

Keys: q / ESC = quit, + / - = window size, m = toggle masks, b = toggle boxes,
      s = save a screenshot.
"""

import argparse
import glob
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision.transforms.v2 import functional as TF

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SRC_DIR)
sys.path.append(SRC_DIR)
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "hot3d", "hot3d"))

SENSOR_W, SENSOR_H = 346, 260
# Square region of the sensor that is fed to the networks (set by set_roi()).
# real : 260x260 center crop, resized to 224 (EEHRDataset)
# synth: 224x224 center crop, no resize (N-HOT3D uses use_center_crop)
CROP = 260
CROP_X0 = (SENSOR_W - CROP) // 2
CROP_Y0 = (SENSOR_H - CROP) // 2


def set_roi(side: int):
    global CROP, CROP_X0, CROP_Y0
    CROP, CROP_X0, CROP_Y0 = side, (SENSOR_W - side) // 2, (SENSOR_H - side) // 2


# Per-training-set defaults.
# real: the network predicts in the EEH-R "head camera" frame, i.e. the mocap rigid
# body on the headset: rotated 180 deg about the optical axis (`flip`) and shifted
# from the event camera's optical center (`offset` [m]). The dataset ships no
# extrinsics, so the offset was fitted by aligning projected predictions with the
# YOLO masks on EEH-R (P06). Both only affect the overlay, not the 3D output.
# synth: N-HOT3D predictions are in the Aria camera frame.
PRESETS = {
    "real": dict(config="config_eehr.yaml", checkpoint="real_eventegohands2_mask_filter.pth",
                 yolo="yolo_real.pt", roi=260, flip=(-1.0, -1.0, 1.0), offset=(-0.033, -0.068, -0.122)),
    "synth": dict(config="config_nhot3d.yaml", checkpoint="eventegohands2_mask_filter.pth",
                  yolo="yolo_synth.pt", roi=224, flip=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0)),
}

# DAVIS346 intrinsics from EEH-R calibration_20250817.xml (346x260 sensor).
# Only used to draw the mesh; override with --calibration for another camera.
DEFAULT_K = np.array(
    [[355.8356, 0.0, 164.4341], [0.0, 358.2828, 136.3712], [0.0, 0.0, 1.0]]
)
DEFAULT_DIST = np.array([-0.326543, 0.094134, -0.002388, 0.000540, 0.036151])


WINDOW = "EventEgoHands++"
WRIST_JOINT = 5  # hot3d landmark order: 0-4 fingertips, 5 wrist
# BGR
HAND_COLOR = {"left": (255, 170, 60), "right": (60, 150, 255)}
CLASS_TO_HAND = {0: "left", 1: "right"}


# --------------------------------------------------------------------------- #
# Event sources: a background thread pushes (t_us, x, y, p) batches.
# --------------------------------------------------------------------------- #
class EventBuffer:
    """Keeps only the most recent events; the main loop never falls behind."""

    def __init__(self, keep_us: int):
        self.keep_us = keep_us
        self.batches = deque()
        self.lock = threading.Lock()
        self.latest_us = None
        self.version = 0
        self.total = 0

    def push(self, t, x, y, p):
        if len(t) == 0:
            return
        with self.lock:
            self.batches.append((t, x, y, p))
            self.latest_us = int(t[-1])
            self.version += 1
            self.total += len(t)
            limit = self.latest_us - self.keep_us
            while self.batches and self.batches[0][0][-1] < limit:
                self.batches.popleft()

    def window(self, window_us: int):
        """Events of the last `window_us`, plus the window bounds."""
        with self.lock:
            if not self.batches:
                return None
            batches = list(self.batches)
            t_end = self.latest_us
            version = self.version
        t, x, y, p = (np.concatenate(c) for c in zip(*batches))
        t_start = t_end - window_us
        keep = t > t_start
        return t[keep], x[keep], y[keep], p[keep], t_start, t_end, version


class CameraSource(threading.Thread):
    def __init__(self, buffer: EventBuffer, serial: str = ""):
        super().__init__(daemon=True)
        import dv_processing as dv

        self.buffer = buffer
        self.camera = dv.io.camera.open(serial) if serial else dv.io.camera.open()
        res = self.camera.getEventResolution()
        self.name = f"{self.camera.getCameraName()} {res[0]}x{res[1]}"
        if tuple(res) != (SENSOR_W, SENSOR_H):
            raise RuntimeError(f"Expected a {SENSOR_W}x{SENSOR_H} sensor, got {res}")
        # Only events are needed; APS frames and IMU just cost USB bandwidth.
        for setter in ("setFramesRunning", "setImuRunningAccelerometer",
                       "setImuRunningGyroscope", "setImuRunningTemperature"):
            if hasattr(self.camera, setter):
                try:
                    getattr(self.camera, setter)(False)
                except Exception:
                    pass
        self.running = True

    def run(self):
        while self.running and self.camera.isRunning():
            events = self.camera.getNextEventBatch()
            if events is None:
                time.sleep(0.0005)
                continue
            ev = events.numpy()
            self.buffer.push(
                ev["timestamp"].astype(np.int64),
                ev["x"].astype(np.int32),
                ev["y"].astype(np.int32),
                ev["polarity"].astype(np.int32),
            )
        self.running = False


class ReplaySource(threading.Thread):
    """Replays an EEH-R sequence (events/events_*.h5, rows = t[s], x, y, p) in real time."""

    def __init__(self, buffer: EventBuffer, sequence_dir: str, start: int = 0, loop: bool = True):
        super().__init__(daemon=True)
        self.buffer = buffer
        self.files = sorted(glob.glob(os.path.join(sequence_dir, "events", "events_*.h5")))[start:]
        if not self.files:
            raise FileNotFoundError(f"No events/events_*.h5 under {sequence_dir}")
        self.name = f"replay {os.path.basename(os.path.normpath(sequence_dir))}"
        self.loop = loop
        self.running = True

    def run(self):
        import h5py

        offset_us = 0  # keeps timestamps monotonic across loops
        while self.running:
            wall0, t0, last = time.perf_counter(), None, 0
            for path in self.files:
                if not self.running:
                    break
                with h5py.File(path, "r") as f:
                    raw = np.asarray(f["events"], dtype=np.float64)
                if raw.ndim != 2 or len(raw) == 0:
                    continue
                t = np.round(raw[:, 0] * 1e6).astype(np.int64)
                if t0 is None:
                    t0 = int(t[0])
                last = int(t[-1]) - t0
                x, y, p = (raw[:, i].astype(np.int32) for i in (1, 2, 3))
                # hand the chunk over in ~5ms slices, like a camera would
                edges = np.searchsorted(t, np.arange(t[0], t[-1], 5000)[1:])
                for sl in np.split(np.arange(len(t)), edges):
                    if len(sl) == 0:
                        continue
                    wait = (int(t[sl[-1]]) - t0) * 1e-6 - (time.perf_counter() - wall0)
                    if wait > 0:
                        time.sleep(wait)
                    self.buffer.push(t[sl] - t0 + offset_us, x[sl], y[sl], p[sl])
            if not self.loop:
                break
            offset_us += last + 1
        self.running = False


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def load_models(args, device):
    from ultralytics import YOLO

    from factory import get_hand_model_v2

    cfg = OmegaConf.load(args.config)
    cfg.mano_hand_model_path = os.path.join(REPO_ROOT, cfg.mano_hand_model_path)
    cfg.is_weights = False  # the checkpoint overwrites the ImageNet weights anyway

    yolo = YOLO(args.yolo)
    yolo.to(device)

    hand_net = get_hand_model_v2(cfg, device)
    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = hand_net.load_state_dict(
        {k.replace("module.", ""): v for k, v in state_dict.items()}, strict=False
    )
    if missing or unexpected:
        print(f"[warn] checkpoint mismatch: missing={missing} unexpected={unexpected}")
    hand_net.eval()
    return yolo, hand_net, (cfg.output_height, cfg.output_width)


def build_lnes(t, x, y, p, t_start, t_end):
    """Same rasterization as EEHRDataset._build_lnes_from_events: (260, 260, 2) uint8."""
    lnes = np.zeros((CROP, CROP, 2), dtype=np.uint8)
    x, y = x - CROP_X0, y - CROP_Y0
    keep = (x >= 0) & (x < CROP) & (y >= 0) & (y < CROP)
    x, y, t, p = x[keep], y[keep], t[keep], p[keep]
    values = np.clip(np.round((t - t_start) / (t_end - t_start) * 255.0), 0, 255).astype(np.uint8)
    # events are time-sorted, so the most recent event per pixel/polarity wins
    lnes[y, x, np.where(p == 1, 0, 1)] = values
    return lnes


def preprocess(lnes_np, size, device):
    """Mirror get_v2_transform(normalize=False): uint8 resize, then divide by the max."""
    lnes = torch.from_numpy(lnes_np).permute(2, 0, 1)
    lnes = TF.resize(lnes, list(size), antialias=True).to(device, torch.float32)
    lnes = lnes / (lnes.max() + 1e-6)
    # YOLO was trained on the 3-channel event frame (0, positive, negative)
    frame = torch.cat([torch.zeros_like(lnes[:1]), lnes], dim=0)
    yolo_input = (frame.permute(1, 2, 0) * 255).byte().cpu().numpy()
    return lnes.unsqueeze(0), yolo_input


# --------------------------------------------------------------------------- #
# Temporal smoothing: every frame is predicted independently, so raw output jitters.
# --------------------------------------------------------------------------- #
class OneEuroFilter:
    """One-Euro filter (Casiez et al. 2012): heavy smoothing when still, little lag when moving."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None or t <= self.t:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        speed = float(np.linalg.norm(self.dx, axis=-1).mean())
        self.x = self.x + self._alpha(self.min_cutoff + self.beta * speed, dt) * (x - self.x)
        self.t = t
        return self.x


class HandTrack:
    """Mesh (wrist position smoothed) and mask of one hand; bridges short detection drop-outs."""

    def __init__(self, args):
        self.args = args
        self.reset()

    def reset(self):
        self.filter = OneEuroFilter(self.args.smooth_cutoff, self.args.smooth_beta)
        self.vertices = self.faces = self.mask = self.box = None
        self.conf, self.last_seen = 0.0, -1e9

    def update(self, det, t):
        """det: dict(vertices, wrist, faces, mask, box, conf) or None. t: event time in seconds."""
        a = self.args
        if det is not None:
            v = det["vertices"]
            if self.vertices is not None and np.linalg.norm(v.mean(0) - self.vertices.mean(0)) > a.jump_m:
                self.reset()  # a different hand / a re-detection far away: do not glide there
            dt = max(t - self.last_seen, 1e-3)
            # Only the wrist position is smoothed; the mesh is carried along rigidly,
            # so finger articulation and hand orientation stay the raw prediction.
            wrist = det["wrist"]
            self.vertices = v - wrist + self.filter(wrist, t) if a.smooth_cutoff > 0 else v
            if self.mask is None or self.mask.shape != det["mask"].shape or a.mask_tau_ms <= 0:
                self.mask = det["mask"]
            else:
                self.mask = self.mask + (1 - np.exp(-dt * 1000 / a.mask_tau_ms)) * (det["mask"] - self.mask)
            # the box follows the same time constant as the mask it belongs to
            if self.box is None or a.mask_tau_ms <= 0:
                self.box = det["box"]
            else:
                self.box = self.box + (1 - np.exp(-dt * 1000 / a.mask_tau_ms)) * (det["box"] - self.box)
            self.faces, self.conf, self.last_seen = det["faces"], det["conf"], t
        elif (t - self.last_seen) * 1000 > a.hold_ms:
            self.reset()

    @property
    def visible(self):
        return self.vertices is not None


# --------------------------------------------------------------------------- #
# Drawing (OpenCV only; no OpenGL renderer needed)
# --------------------------------------------------------------------------- #
def load_calibration(path):
    if not path:
        return DEFAULT_K, DEFAULT_DIST
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    root = fs.getFirstTopLevelNode()
    K = root.getNode("camera_matrix").mat()
    dist = root.getNode("distortion_coefficients").mat().ravel()
    fs.release()
    return K, dist


def lnes_to_bgr(lnes_np, scale):
    """Positive = green, negative = red, like the dataset's event frames."""
    img = np.zeros((CROP, CROP, 3), dtype=np.uint8)
    img[..., 1] = np.where(lnes_np[..., 0] > 0, 255, 0)
    img[..., 2] = np.where(lnes_np[..., 1] > 0, 255, 0)
    return cv2.resize(img, (CROP * scale, CROP * scale), interpolation=cv2.INTER_NEAREST)


def draw_masks(img, tracks):
    for hand, track in tracks.items():
        if not track.visible:
            continue
        mask = cv2.resize(track.mask, img.shape[1::-1]) > 0.5
        if not mask.any():
            continue
        color = np.array(HAND_COLOR[hand], dtype=np.float32)
        img[mask] = (img[mask] * 0.55 + color * 0.45).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, HAND_COLOR[hand], 2)


def draw_boxes(img, tracks, scale, label=False):
    for hand, track in tracks.items():
        if not track.visible:
            continue
        x1, y1, x2, y2 = np.round((track.box - [CROP_X0, CROP_Y0, CROP_X0, CROP_Y0]) * scale).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), HAND_COLOR[hand], 1, cv2.LINE_AA)
        if label:
            cv2.putText(img, f"{hand} {track.conf:.2f}", (max(x1, 2), max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, HAND_COLOR[hand], 1, cv2.LINE_AA)


def draw_meshes(img, meshes, K, dist, scale, alpha=0.85):
    """Flat-shaded painter's-algorithm mesh overlay. meshes: [(vertices[m], faces, bgr)]."""
    polys, depths, colors = [], [], []
    for vertices, faces, color in meshes:
        if not np.isfinite(vertices).all() or vertices[:, 2].min() <= 0.05:
            continue
        uv, _ = cv2.projectPoints(vertices.astype(np.float64), np.zeros(3), np.zeros(3), K, dist)
        uv = uv.reshape(-1, 2)
        uv -= (CROP_X0, CROP_Y0)
        uv *= scale
        tri = vertices[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
        centroid = tri.mean(axis=1)
        view = centroid / np.linalg.norm(centroid, axis=1, keepdims=True)
        shade = 0.35 + 0.65 * np.abs((normal * view).sum(axis=1))
        polys.append(uv[faces])
        depths.append(centroid[:, 2])
        colors.append(shade[:, None] * np.array(color, dtype=np.float64)[None])
    if not polys:
        return
    polys = np.round(np.concatenate(polys) * 16).astype(np.int32)  # 4 bits sub-pixel
    colors = np.concatenate(colors)
    layer = img.copy()
    for i in np.argsort(-np.concatenate(depths)):
        cv2.fillConvexPoly(layer, polys[i], colors[i].tolist(), cv2.LINE_AA, 4)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def put_label(img, text, org=(8, 20)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    preset = PRESETS[args.preset]
    set_roi(args.roi or preset["roi"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    window_us = int(args.window_ms * 1000)
    buffer = EventBuffer(keep_us=window_us * 2)
    if args.replay:
        source = ReplaySource(buffer, args.replay, start=args.replay_start, loop=args.max_frames <= 0)
    else:
        source = CameraSource(buffer, args.serial)
    print(f"Source: {source.name}")

    yolo, hand_net, size = load_models(args, device)
    K, dist = load_calibration(args.calibration)
    cam_flip, cam_offset = np.array(preset["flip"]), np.array(args.cam_offset)

    def infer(lnes_np):
        lnes, yolo_input = preprocess(lnes_np, size, device)
        result = yolo.predict(
            source=[yolo_input], task="segment", save=False, verbose=False,
            conf=args.conf, iou=args.iou, device=device,
        )[0]
        dets = {}
        if result.boxes is not None and len(result.boxes) > 0 and result.masks is not None:
            with torch.autocast(device.type, enabled=args.half):
                out = hand_net(lnes, [result])
            classes = result.boxes.cls.int().tolist()
            for cls, hand in CLASS_TO_HAND.items():
                if cls not in classes or out[f"{hand}_valid"][0] <= 0:
                    continue
                i = classes.index(cls)  # the network also uses the first detection per class
                # YOLO box: 224x224 network input -> 346x260 sensor pixels
                box = result.boxes.xyxy[i].float().cpu().numpy() * (CROP / np.array([size[1], size[0]] * 2))
                box += (CROP_X0, CROP_Y0, CROP_X0, CROP_Y0)
                vertices = out[hand]["vertices"][0].float().cpu().numpy() * cam_flip + cam_offset
                wrist = out[hand]["j3d"][0, WRIST_JOINT].float().cpu().numpy() * cam_flip + cam_offset
                dets[hand] = {
                    "vertices": vertices,
                    "wrist": wrist[None],
                    "box": box,
                    "faces": out[hand]["faces"].cpu().numpy(),
                    "mask": result.masks.data[i].float().cpu().numpy(),
                    "conf": float(result.boxes.conf[i]),
                }
        return dets

    with torch.inference_mode():
        for _ in range(3):  # warm up cuDNN / YOLO before the stream starts
            infer(np.zeros((CROP, CROP, 2), dtype=np.uint8))
        source.start()

        tracks = {hand: HandTrack(args) for hand in CLASS_TO_HAND.values()}
        min_period = 1.0 / args.fps if args.fps > 0 else 0.0
        writer, show_masks, show_boxes, last_version = None, True, True, -1
        fps, frame_idx, t_prev = 0.0, 0, time.perf_counter()
        timing = np.zeros(3)
        while source.running or buffer.version != last_version:
            win = buffer.window(window_us)
            if win is None or win[-1] == last_version or time.perf_counter() - t_prev < min_period:
                # no new events: nothing moved, keep the last view
                if not args.no_display and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                time.sleep(0.001)
                continue
            t, x, y, p, t_start, t_end, last_version = win

            tic = time.perf_counter()
            lnes_np = build_lnes(t, x, y, p, t_start, t_end)
            dets = infer(lnes_np)
            for hand, track in tracks.items():
                track.update(dets.get(hand), t_end * 1e-6)
            meshes = [(tr.vertices, tr.faces, HAND_COLOR[h]) for h, tr in tracks.items() if tr.visible]
            if device.type == "cuda":
                torch.cuda.synchronize()
            toc = time.perf_counter()

            left = lnes_to_bgr(lnes_np, args.scale)
            right = (left * 0.5).astype(np.uint8)
            if show_masks:
                draw_masks(left, tracks)
            draw_meshes(right, meshes, K, dist, args.scale)
            if show_boxes:
                draw_boxes(left, tracks, args.scale, label=True)
                draw_boxes(right, tracks, args.scale)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
            timing = 0.9 * timing + 0.1 * np.array([toc - tic, now - toc, now - t_prev])
            t_prev = now
            put_label(left, f"events {len(t) / 1000:.1f}k / {args.window_ms:.0f}ms  conf>{args.conf:.2f}", (8, left.shape[0] - 10))
            put_label(right, f"{fps:.0f} FPS  infer {timing[0] * 1000:.0f}ms  draw {timing[1] * 1000:.0f}ms")
            view = np.hstack([left, right])

            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, view.shape[1::-1])
                writer.write(view)
            if not args.no_display:
                # The Qt backend of opencv-python does not rescale the image when the
                # window is resized, so the view is enlarged here and the window follows it.
                shown = view if args.zoom == 1 else cv2.resize(
                    view, None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_LINEAR)
                cv2.imshow(WINDOW, shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    show_masks = not show_masks
                if key in (ord("+"), ord("="), ord("-")):
                    args.zoom = float(np.clip(args.zoom + (-0.25 if key == ord("-") else 0.25), 0.5, 4.0))
                if key == ord("b"):
                    show_boxes = not show_boxes
                if key == ord("s"):
                    cv2.imwrite(f"demo_{int(time.time())}.png", view)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"frame {frame_idx}: {fps:.1f} FPS, infer {timing[0] * 1000:.1f}ms, draw {timing[1] * 1000:.1f}ms")
            if 0 < args.max_frames <= frame_idx:
                break

    source.running = False
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def parse_args():
    ckpt = os.path.join(REPO_ROOT, "data", "checkpoints")
    parser = argparse.ArgumentParser(description="Real-time EventEgoHandsV2 demo")
    parser.add_argument("--preset", choices=list(PRESETS), default="real",
                        help="Which training set the weights come from: real = EEH-R, synth = N-HOT3D. "
                             "Sets the defaults of --config / --checkpoint / --yolo and the input crop")
    parser.add_argument("--roi", type=int, default=0,
                        help="Side of the square center crop of the sensor fed to the networks (default: from preset)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--yolo", default=None)
    parser.add_argument("--conf", type=float, default=0.7, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold")
    parser.add_argument("--window-ms", type=float, default=1000.0 / 30.0, help="LNES window (training: 33.3ms)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--half", action="store_true", help="Run the hand network with autocast (fp16)")
    parser.add_argument("--serial", default="", help="Camera serial number (default: first camera found)")
    parser.add_argument("--calibration", default="", help="OpenCV calibration xml (default: EEH-R DAVIS346)")
    parser.add_argument("--cam-offset", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Head-frame to event-camera translation in meters (overlay alignment only)")
    parser.add_argument("--fps", type=float, default=0, help="Cap the processing rate (0 = as fast as possible)")
    parser.add_argument("--smooth-cutoff", type=float, default=1.0,
                        help="One-Euro min cutoff [Hz] of the wrist position (fingers are never smoothed); "
                             "lower = smoother but laggier, 0 = off")
    parser.add_argument("--smooth-beta", type=float, default=5.0,
                        help="One-Euro speed coefficient [Hz per m/s]; higher = less lag on fast motion")
    parser.add_argument("--mask-tau-ms", type=float, default=50.0, help="Mask smoothing time constant (0 = off)")
    parser.add_argument("--hold-ms", type=float, default=100.0, help="Keep a hand this long after its detection drops")
    parser.add_argument("--jump-m", type=float, default=0.15, help="Reset smoothing when a hand jumps farther than this")
    parser.add_argument("--scale", type=int, default=2,
                        help="Render upscale factor of the input crop (higher = sharper but slower drawing)")
    parser.add_argument("--zoom", type=float, default=1.5,
                        help="Window magnification of the rendered view (change at run time with + / -)")
    parser.add_argument("--replay", default="", help="EEH-R sequence directory to replay instead of the camera")
    parser.add_argument("--replay-start", type=int, default=0, help="First event chunk of the replay")
    parser.add_argument("--record", default="", help="Save the view to this mp4")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until quit)")
    args = parser.parse_args()
    preset = PRESETS[args.preset]
    args.config = args.config or os.path.join(SRC_DIR, "v2", "config", preset["config"])
    args.checkpoint = args.checkpoint or os.path.join(ckpt, preset["checkpoint"])
    args.yolo = args.yolo or os.path.join(ckpt, preset["yolo"])
    args.cam_offset = args.cam_offset or preset["offset"]
    for path in (args.config, args.checkpoint, args.yolo):
        if not os.path.exists(path):
            parser.error(f"file not found: {path}")
    return args


if __name__ == "__main__":
    main()
