"""RGB clip augmentation for training.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import hashlib
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

SCALES = (1, 0.8)
SHORT_SIDE = 128
INPUT_SIZE = 112
NUM_POSITIONS = 5
BRIGHTNESS = (0.6, 1.4)
CONTRAST = (0.6, 1.4)
SATURATION = (0.6, 1.4)
HUE = (-0.1, 0.1)


def rescale_short_side(h: int, w: int, short: int = SHORT_SIDE) -> Tuple[int, int]:
    """New (height, width) with the short side equal to ``short`` (mmcv.rescale_size)."""
    sf = short / min(h, w)
    return int(h * float(sf) + 0.5), int(w * float(sf) + 0.5)


def resize_frames(frames: Sequence[np.ndarray], new_h: int, new_w: int) -> List[np.ndarray]:
    """Bilinear resize without antialiasing (mmcv.imresize with the cv2 backend)."""
    return [cv2.resize(f, (new_w, new_h), dst=None, interpolation=cv2.INTER_LINEAR) for f in frames]


def multiscale_box(
    img_h: int, img_w: int, size_index: int, position_index: int,
    scales: Sequence[float], input_size: int = INPUT_SIZE,
) -> Tuple[int, int, int, int]:
    """Crop box (x1, y1, x2, y2) of MultiScaleCrop for the given choices."""
    base = min(img_h, img_w)
    crop_sizes = [int(base * s) for s in scales]
    # max_wh_scale_gap = 0 keeps only the square candidates, in the order of ``scales``
    crop_w = crop_h = crop_sizes[size_index]
    if abs(crop_w - input_size) < 3:
        crop_w = input_size
    if abs(crop_h - input_size) < 3:
        crop_h = input_size
    w_step = (img_w - crop_w) // 4
    h_step = (img_h - crop_h) // 4
    offsets = [
        (0, 0),                    # upper left
        (4 * w_step, 0),           # upper right
        (0, 4 * h_step),           # lower left
        (4 * w_step, 4 * h_step),  # lower right
        (2 * w_step, 2 * h_step),  # center
    ]
    x, y = offsets[position_index]
    return x, y, x + crop_w, y + crop_h


def center_crop_box(img_h: int, img_w: int, crop: int = INPUT_SIZE) -> Tuple[int, int, int, int]:
    """Crop box (left, top, right, bottom) of CenterCrop."""
    left = (img_w - crop) // 2
    top = (img_h - crop) // 2
    return left, top, left + crop, top + crop


def train_geometry(
    frames: Sequence[np.ndarray], size_index: int, position_index: int, *, low_resolution: bool = False,
) -> List[np.ndarray]:
    """Resize and crop one RGB clip."""
    if not 0 <= size_index < len(SCALES):
        raise ValueError("size_index %d is not valid" % size_index)
    if low_resolution and size_index != 1:
        raise ValueError("low-resolution resampling requires the smaller crop")
    h, w = frames[0].shape[:2]
    nh, nw = rescale_short_side(h, w, SHORT_SIDE)
    imgs = resize_frames(frames, nh, nw)
    x1, y1, x2, y2 = multiscale_box(nh, nw, size_index, position_index, SCALES)
    if not (0 <= x1 < x2 <= nw and 0 <= y1 < y2 <= nh):
        raise ValueError("MultiScaleCrop box (%d, %d, %d, %d) leaves the %d x %d image" % (x1, y1, x2, y2, nh, nw))
    imgs = [im[y1:y2, x1:x2] for im in imgs]
    ch, cw = y2 - y1, x2 - x1
    left, top, right, bottom = center_crop_box(ch, cw, min(INPUT_SIZE, ch, cw))
    imgs = [im[top:bottom, left:right] for im in imgs]
    if low_resolution:
        imgs = [cv2.resize(im, (5, 5), interpolation=cv2.INTER_AREA) for im in imgs]
    return resize_frames(imgs, INPUT_SIZE, INPUT_SIZE)


def _gray(img: np.ndarray) -> np.ndarray:
    return 0.2989 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def color_jitter(
    frames: Sequence[np.ndarray], order: Sequence[int], b: float, c: float, s: float, h: float,
) -> List[np.ndarray]:
    """ColorJitter of the research code with explicit parameters.

    ``order`` is the fixed order of the four operations for the whole training run
    (0 brightness, 1 contrast, 2 saturation, 3 hue); ``b``, ``c``, ``s``, ``h`` are the
    factors of this clip. Quirks kept on purpose: the hue shift is ``int(h * 255)`` on
    OpenCV's 0-179 hue scale (up to 25 units = 50 degrees for h = 0.1); the hue step
    quantises to uint8 in the middle of the chain; the final conversion truncates.
    """
    out = []
    for frame in frames:
        img = frame.astype(np.float32)
        for fn_id in order:
            if fn_id == 0 and b != 1:
                img *= b
            if fn_id == 1 and c != 1:
                val = np.mean(_gray(img))
                # Research environment (NumPy 1.24): Python float times a float32 scalar is float64 and is
                # rounded to float32 once, when it is added to the float32 image. Written out explicitly so
                # that NumPy 2 gives the same value.
                off = np.float32((1 - c) * float(val))
                img = c * img + off
            if fn_id == 2 and s != 1:
                gray = np.stack([_gray(img)] * 3, axis=-1)
                img = s * img + (1 - s) * gray
            if fn_id == 3 and h != 0:
                u8 = np.clip(img, 0, 255).astype(np.uint8)
                hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
                offset = int(h * 255)
                # int16 before adding: NumPy 2 refuses uint8 + negative Python int, NumPy 1.24 promotes.
                hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + offset) % 180).astype(np.uint8)
                img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def to_cthw(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Stack T frames (H, W, 3) into a contiguous uint8 array (3, T, H, W); channels stay RGB."""
    return np.ascontiguousarray(np.stack(frames, axis=0).transpose(3, 0, 1, 2))


def _unit(u: int) -> float:
    """53-bit uniform number in [0, 1) from a 64-bit integer."""
    return (u >> 11) / float(1 << 53)


def draw_params(seed: int, epoch: int, sample_index: int) -> Dict[str, float]:
    """Random choices of one training clip, derived from (seed, epoch, sample index)."""
    key = ("persist-train-aug|%d|%d|%d" % (int(seed), int(epoch), int(sample_index))).encode("ascii")
    d = hashlib.blake2b(key, digest_size=48).digest()
    u = [int.from_bytes(d[8 * i: 8 * i + 8], "little") for i in range(6)]
    return {
        "size_index": int(u[0] % len(SCALES)),
        "low_resolution": (u[0] & 3) == 3,
        "position_index": int(u[1] % NUM_POSITIONS),
        "b": BRIGHTNESS[0] + (BRIGHTNESS[1] - BRIGHTNESS[0]) * _unit(u[2]),
        "c": CONTRAST[0] + (CONTRAST[1] - CONTRAST[0]) * _unit(u[3]),
        "s": SATURATION[0] + (SATURATION[1] - SATURATION[0]) * _unit(u[4]),
        "h": HUE[0] + (HUE[1] - HUE[0]) * _unit(u[5]),
    }


def train_clip(frames: Sequence[np.ndarray], order: Sequence[int], params: Dict[str, float]) -> np.ndarray:
    """Apply geometry and colour jitter, returning a contiguous uint8 clip."""
    imgs = train_geometry(frames, int(params["size_index"]), int(params["position_index"]),
                          low_resolution=bool(params["low_resolution"]))
    imgs = color_jitter(imgs, order, params["b"], params["c"], params["s"], params["h"])
    return to_cthw(imgs)
