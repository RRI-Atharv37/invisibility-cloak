from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cloak.color.chroma_model import MIN_CHROMA, ChromaModel, fit_chroma_model
from cloak.masksource import FrameContext

L_PERCENTILES = (5.0, 95.0)  # trims deep shadow and specular highlights
MIN_USABLE_PER_FRAME = 2000  # about 9% of the default box


class CalibrationError(Exception):
    """The box did not hold enough coloured cloth to fit a model."""


@dataclass(frozen=True, slots=True)
class Rect:
    x: int  # processing coordinates, unmirrored
    y: int
    w: int
    h: int


CALIBRATION_BOX = Rect(240, 110, 160, 140)


class CalibrationSession:
    def __init__(self, box: Rect = CALIBRATION_BOX, duration_s: float = 2.0) -> None:
        self._box = box
        self._duration_s = duration_s
        self._lightness: list[NDArray[np.float32]] = []
        self._ab: list[NDArray[np.float32]] = []
        self._first_t: float | None = None
        self._elapsed_s = 0.0

    def add(self, ctx: FrameContext, t: float) -> None:
        if self._first_t is None:
            self._first_t = t
        self._elapsed_s = t - self._first_t
        box = self._box
        rows, cols = slice(box.y, box.y + box.h), slice(box.x, box.x + box.w)
        self._lightness.append(ctx.lab_L[rows, cols].ravel())
        self._ab.append(ctx.lab_ab[rows, cols].reshape(-1, 2))

    @property
    def progress(self) -> float:
        return min(self._elapsed_s / self._duration_s, 1.0)

    @property
    def done(self) -> bool:
        return self.progress >= 1.0

    def finish(self) -> ChromaModel:
        if not self._ab:
            raise CalibrationError("no frames were collected")
        lightness = np.concatenate(self._lightness)
        ab = np.concatenate(self._ab)
        low, high = np.percentile(lightness, L_PERCENTILES)
        coloured = np.hypot(ab[:, 0], ab[:, 1]) >= MIN_CHROMA
        usable = ab[(lightness >= low) & (lightness <= high) & coloured]
        # Counted per frame: summed over two seconds, even a thumb-sized scrap would pass.
        per_frame = len(usable) // len(self._ab)
        if per_frame < MIN_USABLE_PER_FRAME:
            raise CalibrationError(f"{per_frame} usable pixels per frame")
        return fit_chroma_model(usable)
