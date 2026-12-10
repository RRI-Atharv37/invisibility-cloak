from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

CAP_SIZE: tuple[int, int] = (1280, 720)  # (w, h), capture and output
PROC_SIZE: tuple[int, int] = (640, 360)  # (w, h), mask processing


def downscale(img: NDArray[Any], size: tuple[int, int]) -> NDArray[Any]:
    return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA))


def upscale(img: NDArray[Any], size: tuple[int, int]) -> NDArray[Any]:
    return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_LINEAR))


def to_gray_f32(bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Luma in [0, 1]."""
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), dtype=np.float32) / 255.0


def to_lab(bgr: NDArray[np.uint8]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """CIELAB in true units: L in 0..100 with shape (H, W), ab with shape (H, W, 2)."""
    # OpenCV packs 8-bit Lab as L*255/100, a+128, b+128.
    lab = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab), dtype=np.float32)
    return lab[..., 0] * (100.0 / 255.0), lab[..., 1:] - 128.0
