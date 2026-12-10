from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.plate.photometric import ColorTransform, invert_color_transform

PLATE_UPDATE_RATE = 0.1  # share of the new frame blended in per update


@dataclass(slots=True)
class Plate:
    """The background as seen without the subject."""

    image: NDArray[np.float32]  # (720, 1280, 3) BGR, 0..255
    observed: NDArray[np.uint8]  # (720, 1280) observation count, capped at 255


def update_plate(
    plate: Plate,
    frame_bgr: NDArray[np.uint8],
    eligible_cap: NDArray[np.bool_],
    t: ColorTransform,
) -> None:
    """Blend the frame into the plate, in place, where `eligible_cap` says background shows.

    The frame is first mapped back through `t`, so the plate stays in one set of colours however
    the camera's exposure has drifted.
    """
    seen = invert_color_transform(frame_bgr.astype(np.float32), t)
    mask = eligible_cap.view(np.uint8)
    # A pixel seen for the first time has nothing worth blending with.
    first_look = cv2.bitwise_and(mask, (plate.observed == 0).view(np.uint8))
    cv2.copyTo(seen, first_look, plate.image)
    cv2.accumulateWeighted(seen, plate.image, PLATE_UPDATE_RATE, mask=mask)
    cv2.add(plate.observed, 1.0, dst=plate.observed, mask=mask)
