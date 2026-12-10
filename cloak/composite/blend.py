import cv2
import numpy as np
from numpy.typing import NDArray

# blendLinear divides by (w1 + w2 + 1e-5), so values come out up to 0.0026 low and a later
# truncation to uint8 would darken untouched pixels by one level.
BLEND_BIAS = 0.01
SOLID_ALPHA = 0.95  # above this the pixel is all plate, so there is no cloak light to remove
EDGE_ALPHA = 0.05
SPILL_REACH_PX = 9  # ellipse diameter: how far outside the cloak its bounced light is treated
SPILL_FEATHER_SIGMA_PX = 2.5
MIN_CHROMA_SHIFT = 0.25  # a*b* units; smaller corrections are not worth writing back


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


def despill(
    img_f32: NDArray[np.float32],
    alpha_cap: NDArray[np.float32],
    cloak_ab_dir: NDArray[np.float64],
    strength: float = 0.7,
) -> NDArray[np.float32]:
    """Remove the cloak's colour cast from skin and hair along its edge. Modifies img_f32.

    Within a feathered band around the cloak, the part of each pixel's a*b* that points along
    the unit vector `cloak_ab_dir` is reduced by `strength`. Opposite hues are left alone.
    """
    solid = (alpha_cap > SOLID_ALPHA).view(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SPILL_REACH_PX, SPILL_REACH_PX))
    reach = cv2.dilate((alpha_cap > EDGE_ALPHA).view(np.uint8), kernel)
    edge = np.asarray(reach, dtype=np.uint8) & (solid ^ 1)
    x, y, width, height = cv2.boundingRect(edge)
    if width == 0:
        return img_f32

    pad = int(3 * SPILL_FEATHER_SIGMA_PX)
    rows = slice(max(y - pad, 0), y + height + pad)
    cols = slice(max(x - pad, 0), x + width + pad)
    band = cv2.GaussianBlur(edge[rows, cols].astype(np.float32), (0, 0), SPILL_FEATHER_SIGMA_PX)
    region = img_f32[rows, cols]
    # OpenCV arithmetic throughout: the box can span the frame, where numpy is several times
    # slower. Float input in 0..1 makes cvtColor return Lab in true units.
    lab = cv2.cvtColor(cv2.multiply(region, (1 / 255,) * 4), cv2.COLOR_BGR2Lab)
    lightness, a, b = cv2.split(lab)
    toward_a, toward_b = (float(v) for v in cloak_ab_dir)
    along = cv2.max(cv2.addWeighted(a, toward_a, b, toward_b, 0.0), 0.0)
    shift = cv2.multiply(along, band, scale=strength)
    shifted = cv2.merge(
        [lightness, cv2.scaleAdd(shift, -toward_a, a), cv2.scaleAdd(shift, -toward_b, b)]
    )
    corrected = cv2.multiply(cv2.cvtColor(shifted, cv2.COLOR_Lab2BGR), (255.0,) * 4)
    # Writing only the shifted pixels keeps conversion rounding out of everything else.
    _, changed = cv2.threshold(shift, MIN_CHROMA_SHIFT, 1.0, cv2.THRESH_BINARY)
    cv2.copyTo(corrected, changed.astype(np.uint8), region)
    return img_f32
