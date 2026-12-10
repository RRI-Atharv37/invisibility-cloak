"""The widely copied fixed-threshold cloak, kept unimproved as the comparison baseline."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.masksource import FrameContext


@dataclass(frozen=True, slots=True)
class HsvRange:
    lo: tuple[int, int, int]  # OpenCV 8-bit HSV: H 0..179, S and V 0..255
    hi: tuple[int, int, int]


HSV_PRESETS: dict[str, list[HsvRange]] = {
    "green": [HsvRange((35, 60, 40), (85, 255, 255))],
    "blue": [HsvRange((95, 80, 40), (130, 255, 255))],
    # Red straddles the hue wrap-around, so it needs a range at each end.
    "red": [
        HsvRange((0, 120, 70), (10, 255, 255)),
        HsvRange((170, 120, 70), (179, 255, 255)),
    ],
    "yellow": [HsvRange((20, 100, 100), (34, 255, 255))],
}

KERNEL = np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), dtype=np.uint8)
OPEN_ITERATIONS = 2
DILATE_ITERATIONS = 1


class HsvMaskSource:
    def __init__(self, preset: str) -> None:
        self._ranges = HSV_PRESETS[preset]

    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        hsv = cv2.cvtColor(ctx.proc_bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(ctx.proc_bgr.shape[:2], dtype=np.uint8)
        for hsv_range in self._ranges:
            in_range = cv2.inRange(hsv, np.array(hsv_range.lo), np.array(hsv_range.hi))
            mask |= np.asarray(in_range, dtype=np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=OPEN_ITERATIONS)
        dilated = cv2.dilate(opened, KERNEL, iterations=DILATE_ITERATIONS)
        return (np.asarray(dilated) > 0).astype(np.float32)
