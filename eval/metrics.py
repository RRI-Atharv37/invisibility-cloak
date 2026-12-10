"""Segmentation quality against a labelled mask, and flicker, which needs no label."""

import cv2
import numpy as np
from numpy.typing import NDArray

BOUNDARY_TOLERANCE = 0.008  # share of the image diagonal, as in DAVIS; 6 px at 640x360
STILL_LEVELS = 6  # gray levels of change below which a pixel counts as not having moved
STILL_BLUR_PX = 5


def iou(pred: NDArray[np.bool_], truth: NDArray[np.bool_]) -> float:
    """Intersection over union; 1 when both masks are empty."""
    union = np.count_nonzero(pred | truth)
    if union == 0:
        return 1.0
    return np.count_nonzero(pred & truth) / union


def boundary_f(pred: NDArray[np.bool_], truth: NDArray[np.bool_]) -> float:
    """F-measure of the two outlines, matching pixels within the tolerance of each other."""
    pred_edge, truth_edge = _outline(pred), _outline(truth)
    if not pred_edge.any() or not truth_edge.any():
        return float(pred_edge.any() == truth_edge.any())
    tolerance = round(BOUNDARY_TOLERANCE * float(np.hypot(*pred.shape)))
    precision = float(np.mean(_distance_to(truth_edge)[pred_edge] <= tolerance))
    recall = float(np.mean(_distance_to(pred_edge)[truth_edge] <= tolerance))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


class FlickerMeter:
    """How much the alpha changes where the picture does not, in percent per frame."""

    def __init__(self) -> None:
        self._gray: NDArray[np.uint8] | None = None
        self._alpha: NDArray[np.float32] | None = None
        self._changes: list[float] = []

    def add(self, gray: NDArray[np.uint8], alpha: NDArray[np.float32]) -> None:
        if self._gray is not None and self._alpha is not None:
            moved = cv2.blur(cv2.absdiff(gray, self._gray), (STILL_BLUR_PX, STILL_BLUR_PX))
            still = np.asarray(moved) < STILL_LEVELS
            if still.any():
                self._changes.append(float(np.abs(alpha - self._alpha)[still].mean()))
        self._gray, self._alpha = gray, alpha

    @property
    def flicker(self) -> float:
        return 100.0 * float(np.mean(self._changes)) if self._changes else 0.0


def _outline(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    inner = cv2.erode(mask.view(np.uint8), np.ones((3, 3), np.uint8))
    return mask & (np.asarray(inner) == 0)


def _distance_to(edge: NDArray[np.bool_]) -> NDArray[np.float32]:
    away = (~edge).view(np.uint8)
    distance = cv2.distanceTransform(away, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.asarray(distance, dtype=np.float32)
