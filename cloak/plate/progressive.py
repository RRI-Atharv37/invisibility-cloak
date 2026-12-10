"""Builds the plate while the user stays in the frame, from whatever background they uncover."""

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import CAP_SIZE
from cloak.plate.model import Plate

PERSON_THRESHOLD = 0.3
PERSON_MARGIN_PX = 31  # ellipse diameter at processing size, to cover hair and motion blur
MIN_VALID_SAMPLES = 3  # a median of fewer cannot reject a sample the segmenter got wrong
INVALID = np.uint16(65535)  # sorts after every real value
BUILD_BAND_ROWS = 90
FILL_SIZE = (320, 180)
FILL_RADIUS_PX = 5


class ProgressivePlateBuilder:
    """Ring of recent frames, each with the pixels where no person was in the way."""

    def __init__(self, slots: int = 24, interval_s: float = 0.33) -> None:
        width, height = CAP_SIZE
        self._frames = np.zeros((slots, height, width, 3), dtype=np.uint8)
        self._valid = np.zeros((slots, height, width), dtype=np.bool_)
        self._count = np.zeros((height, width), dtype=np.uint8)
        self._interval_s = interval_s
        self._next_slot = 0
        self._last_t = -np.inf

    def add(self, frame_bgr: NDArray[np.uint8], person_proc: NDArray[np.float32], t: float) -> None:
        """Keep this frame if `interval_s` has passed since the last one kept."""
        if t - self._last_t < self._interval_s:
            return
        self._last_t = t
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PERSON_MARGIN_PX, PERSON_MARGIN_PX))
        person: NDArray[np.bool_] = person_proc > PERSON_THRESHOLD
        near_person = cv2.dilate(person.view(np.uint8), kernel)
        free: NDArray[np.bool_] = np.asarray(near_person) == 0
        valid = (
            np.asarray(cv2.resize(free.view(np.uint8), CAP_SIZE, interpolation=cv2.INTER_NEAREST))
            > 0
        )

        slot = self._next_slot
        self._count -= self._valid[slot].view(np.uint8)
        self._count += valid.view(np.uint8)
        self._frames[slot] = frame_bgr
        self._valid[slot] = valid
        self._next_slot = (slot + 1) % len(self._frames)

    def coverage(self) -> float:
        """Fraction of pixels seen without a person at least MIN_VALID_SAMPLES times."""
        return float(np.count_nonzero(self._count >= MIN_VALID_SAMPLES)) / self._count.size

    def build(self) -> Plate:
        """Per-pixel median of the person-free samples; `observed` is how many there were."""
        height, width = self._count.shape
        image = np.empty((height, width, 3), dtype=np.float32)
        # In bands, so the 16-bit working copy stays small.
        for top in range(0, height, BUILD_BAND_ROWS):
            rows = slice(top, top + BUILD_BAND_ROWS)
            stack = self._frames[:, rows].astype(np.uint16)
            stack[~self._valid[:, rows]] = INVALID
            stack.sort(axis=0)
            middle = (self._count[rows] // 2).astype(np.intp)[None, :, :, None]
            image[rows] = np.take_along_axis(stack, middle, axis=0)[0]
        unseen = self._count == 0
        image[unseen] = 0
        if unseen.any():
            _fill_unseen(image, unseen)
        return Plate(image, self._count.copy())


def _fill_unseen(image: NDArray[np.float32], unseen: NDArray[np.bool_]) -> None:
    """Give never-seen pixels the colours around them, so they do not show as black holes."""
    small = np.asarray(
        cv2.resize(image, FILL_SIZE, interpolation=cv2.INTER_AREA).round(), dtype=np.uint8
    )
    hole = cv2.resize(unseen.astype(np.float32), FILL_SIZE, interpolation=cv2.INTER_AREA)
    filled = cv2.inpaint(
        small, (np.asarray(hole) > 0).view(np.uint8), FILL_RADIUS_PX, cv2.INPAINT_TELEA
    )
    full = cv2.resize(filled, CAP_SIZE, interpolation=cv2.INTER_LINEAR)
    image[unseen] = np.asarray(full, dtype=np.float32)[unseen]
