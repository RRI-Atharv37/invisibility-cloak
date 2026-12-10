from collections.abc import Sequence
from pathlib import Path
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


def write_image(path: Path, img: NDArray[Any], params: Sequence[int] = ()) -> None:
    """Save in the format of the path's suffix."""
    ok, encoded = cv2.imencode(path.suffix, img, list(params))
    assert ok  # encoding an 8-bit image as PNG or JPEG cannot fail
    # Not cv2.imwrite: on Windows it silently fails for paths with non-ASCII characters.
    path.write_bytes(encoded.tobytes())


def read_image(path: Path, flags: int) -> NDArray[np.uint8]:
    """cv2.imread that works with any path and raises OSError instead of returning None."""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None:
        raise OSError(f"{path} is not an image")
    return np.asarray(image, dtype=np.uint8)


def to_u8(img: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Round and clip a non-negative float image to 8 bits."""
    # Saturating conversion in OpenCV, about ten times faster than clip + astype.
    return np.asarray(cv2.convertScaleAbs(img), dtype=np.uint8)


def to_gray_f32(bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Luma in [0, 1]."""
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), dtype=np.float32) / 255.0


def to_lab(bgr: NDArray[np.uint8]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """CIELAB in true units: L in 0..100 with shape (H, W), ab with shape (H, W, 2)."""
    # OpenCV packs 8-bit Lab as L*255/100, a+128, b+128.
    lab = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab), dtype=np.float32)
    return lab[..., 0] * (100.0 / 255.0), lab[..., 1:] - 128.0
