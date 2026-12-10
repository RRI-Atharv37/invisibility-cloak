import cv2
import numpy as np
from numpy.typing import NDArray

# blendLinear divides by (w1 + w2 + 1e-5), so values come out up to 0.0026 low and a later
# truncation to uint8 would darken untouched pixels by one level.
BLEND_BIAS = 0.01


def composite(
    frame_bgr: NDArray[np.uint8],
    plate_f32: NDArray[np.float32],
    alpha_cap: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Show the plate where alpha is 1 and the frame where it is 0. BGR, 0..255."""
    frame_f32 = frame_bgr.astype(np.float32)
    # OpenCV's blend is far faster than broadcasting the alpha over three channels in numpy.
    out = np.asarray(
        cv2.blendLinear(plate_f32, frame_f32, alpha_cap, 1.0 - alpha_cap), dtype=np.float32
    )
    out += BLEND_BIAS
    return out
