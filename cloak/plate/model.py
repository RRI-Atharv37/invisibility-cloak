from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class Plate:
    """The background as seen without the subject."""

    image: NDArray[np.float32]  # (720, 1280, 3) BGR, 0..255
    observed: NDArray[np.uint8]  # (720, 1280) observation count, capped at 255
