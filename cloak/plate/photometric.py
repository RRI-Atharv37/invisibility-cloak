"""Follows the camera's exposure and white-balance drift, so the plate does not show up as a
window of a different brightness."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import downscale


@dataclass(frozen=True, slots=True)
class ColorTransform:
    """frame = gain * plate + offset, per channel."""

    gain: NDArray[np.float32]  # (3,) BGR
    offset: NDArray[np.float32]  # (3,) BGR, 0..255 units


IDENTITY = ColorTransform(np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
FIT_SIZE = (160, 90)
MIN_SAMPLES = 500
FULL_WEIGHT = 0.99  # a downscaled pixel counts only if all it covers is visible background
OUTLIER_SIGMAS = 2.5
MIN_VARIANCE = 4.0  # squared levels; a flatter background cannot tell gain from offset
GAIN_RANGE = (0.5, 2.0)
OFFSET_RANGE = (-60.0, 60.0)
SMOOTHING = 0.8  # share of the previous transform kept each frame


def fit_color_transform(
    plate_small: NDArray[np.float32],
    frame_small: NDArray[np.float32],
    weight_small: NDArray[np.float32],
    prev: ColorTransform,
) -> ColorTransform:
    """Least-squares fit from plate to frame on visible background, smoothed over time.

    Images are (H, W, 3) BGR in 0..255. Returns `prev` when too little background shows.
    """
    visible = weight_small > FULL_WEIGHT
    if np.count_nonzero(visible) < MIN_SAMPLES:
        return prev
    x_all, y_all = plate_small[visible], frame_small[visible]
    gain = np.empty(3, dtype=np.float32)
    offset = np.empty(3, dtype=np.float32)
    for c in range(3):
        x, y = x_all[:, c], y_all[:, c]
        g, o = _fit_line(x, y)
        # One refit without outliers: things that moved since the plate was taken.
        residual = y - (g * x + o)
        inlier = np.abs(residual) <= OUTLIER_SIGMAS * residual.std() + 1e-3
        gain[c], offset[c] = _fit_line(x[inlier], y[inlier])
    gain = np.clip(gain, *GAIN_RANGE)
    offset = np.clip(offset, *OFFSET_RANGE)
    new = np.float32(1.0 - SMOOTHING)
    return ColorTransform(
        (prev.gain + new * (gain - prev.gain)).astype(np.float32),
        (prev.offset + new * (offset - prev.offset)).astype(np.float32),
    )


def fit_to_visible(
    plate_proc: NDArray[np.float32],
    frame_proc: NDArray[np.uint8],
    visible_proc: NDArray[np.bool_],
    prev: ColorTransform,
) -> tuple[ColorTransform, int]:
    """fit_color_transform on processing-size images, using the pixels marked visible.

    Also returns how many downscaled pixels the fit could use.
    """
    weight = downscale(visible_proc.astype(np.float32), FIT_SIZE)
    transform = fit_color_transform(
        downscale(plate_proc, FIT_SIZE),
        downscale(frame_proc, FIT_SIZE).astype(np.float32),
        weight,
        prev,
    )
    return transform, int(np.count_nonzero(weight > FULL_WEIGHT))


def _fit_line(x: NDArray[np.float32], y: NDArray[np.float32]) -> tuple[float, float]:
    x_mean, y_mean = float(x.mean()), float(y.mean())
    dx = x - np.float32(x_mean)
    variance = float(np.mean(dx * dx))
    if variance < MIN_VARIANCE:
        return 1.0, y_mean - x_mean
    gain = float(np.mean(dx * (y - np.float32(y_mean)))) / variance
    return gain, y_mean - gain * x_mean


def apply_color_transform(img: NDArray[np.float32], t: ColorTransform) -> NDArray[np.float32]:
    """Take an (H, W, 3) image from the plate's colours to the current frame's."""
    out = cv2.multiply(img, _scalar(t.gain))
    # In place after the first step: a new capture-size array each time costs several times more
    # than the arithmetic.
    cv2.add(out, _scalar(t.offset), dst=out)
    cv2.max(out, (0.0, 0.0, 0.0, 0.0), dst=out)
    cv2.min(out, (255.0, 255.0, 255.0, 0.0), dst=out)
    return np.asarray(out, dtype=np.float32)


def invert_color_transform(img: NDArray[np.float32], t: ColorTransform) -> NDArray[np.float32]:
    """Take an (H, W, 3) image from the current frame's colours back to the plate's."""
    inverse = ColorTransform(
        (1.0 / t.gain).astype(np.float32), (-t.offset / t.gain).astype(np.float32)
    )
    return apply_color_transform(img, inverse)


def _scalar(per_channel: NDArray[np.float32]) -> tuple[float, float, float, float]:
    b, g, r = (float(v) for v in per_channel)
    return b, g, r, 0.0
