import numpy as np
from numpy.typing import NDArray

from cloak.plate.model import Plate


class MedianPlateBuilder:
    """Per-pixel temporal median, which drops sensor noise and anything that only passes through."""

    def __init__(self, n_frames: int = 30) -> None:
        self._n_frames = n_frames
        self._frames: list[NDArray[np.uint8]] = []

    def add(self, frame_bgr: NDArray[np.uint8]) -> None:
        if not self.done:
            self._frames.append(frame_bgr.copy())

    @property
    def done(self) -> bool:
        return len(self._frames) >= self._n_frames

    @property
    def progress(self) -> float:
        return len(self._frames) / self._n_frames

    def build(self) -> Plate:
        stack = np.stack(self._frames)
        image = np.median(stack, axis=0, overwrite_input=True).astype(np.float32)
        observed = np.full(image.shape[:2], 255, dtype=np.uint8)
        return Plate(image, observed)
