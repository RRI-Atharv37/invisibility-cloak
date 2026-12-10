import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import upscale


def refine_alpha(
    alpha_proc: NDArray[np.float32],
    guide_gray_cap: NDArray[np.float32],
    radius: int = 12,
    eps: float = 1e-3,
    scale: float = 0.25,
) -> NDArray[np.float32]:
    """Upsample the alpha to the guide's size and snap its edge to edges in the guide.

    Fast guided filter (He and Sun, 2015): coefficients are computed at `scale` of full size.
    `radius` is in full-size pixels; `guide_gray_cap` is luma in [0, 1].
    """
    height, width = guide_gray_cap.shape
    coarse = upscale(alpha_proc, (width, height))
    # OpenCV 5.1 applies the radius to the subsampled image, so unscaled it would reach
    # 1/scale times too far and leave a wide halo around the cloak.
    refined = cv2.ximgproc.guidedFilter(
        guide_gray_cap, coarse, max(round(radius * scale), 1), eps, scale=scale
    )
    return np.asarray(np.clip(refined, 0.0, 1.0), dtype=np.float32)
