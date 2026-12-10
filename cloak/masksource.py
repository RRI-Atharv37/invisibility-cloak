from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cloak.camera import Frame


@dataclass(frozen=True, slots=True)
class FrameContext:
    frame: Frame  # capture size, BGR uint8
    proc_bgr: NDArray[np.uint8]  # processing size, as are all arrays below
    lab_L: NDArray[np.float32]
    lab_ab: NDArray[np.float32]  # (H, W, 2)
    person: NDArray[np.float32] | None  # person probability, when a segmenter provides it


class MaskSource(Protocol):
    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        """Per-pixel cloak probability in [0, 1] at processing size."""
        ...
