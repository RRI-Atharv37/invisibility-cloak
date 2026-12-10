import cv2
import numpy as np
from numpy.typing import NDArray

EMA_BASE = 0.35  # weight of the new mask on static pixels
EMA_MOTION_GAIN = 0.65
MOTION_FULL_SCALE = 24.0  # gray levels (0..255) at which the new mask fully wins
MOTION_BLUR_PX = 5  # spreads the motion estimate past single noisy pixels


class TemporalFilter:
    """Exponential average of the mask that backs off where the image is changing.

    Still regions are smoothed, which stops the edge from flickering; moving regions take the
    new mask almost unchanged, so a fast cloak leaves no trail.
    """

    def __init__(self) -> None:
        self._alpha: NDArray[np.float32] | None = None
        self._gray: NDArray[np.uint8] | None = None
        # Blurred change since the previous frame in gray levels; None on the first frame.
        self.motion: NDArray[np.uint8] | None = None

    def apply(self, mask: NDArray[np.float32], gray_u8: NDArray[np.uint8]) -> NDArray[np.float32]:
        if self._alpha is None or self._gray is None:
            alpha = mask
        else:
            change = cv2.blur(cv2.absdiff(gray_u8, self._gray), (MOTION_BLUR_PX, MOTION_BLUR_PX))
            self.motion = np.asarray(change, dtype=np.uint8)
            motion = np.minimum(self.motion.astype(np.float32) / MOTION_FULL_SCALE, 1.0)
            weight = EMA_BASE + EMA_MOTION_GAIN * motion
            alpha = (self._alpha + weight * (mask - self._alpha)).astype(np.float32)
        self._alpha, self._gray = alpha, gray_u8
        return alpha

    def reset(self) -> None:
        self._alpha = None
        self._gray = None
        self.motion = None
