from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class CleanupParams:
    strong: float = 0.50
    weak: float = 0.20
    close_kernel: int = 5  # ellipse diameter, px
    min_area_px: int = 400  # at processing size, as are all sizes here
    guard_dilate_px: int = 25
    guard_min_overlap: float = 0.10  # fraction of a component that must lie near the person
    max_hole_px: int = 8000


def clean_mask(
    prob: NDArray[np.float32],
    person: NDArray[np.float32] | None,
    params: CleanupParams = CleanupParams(),
) -> NDArray[np.uint8]:
    """Turn a cloak probability map into a {0, 1} mask without speckle or fold holes.

    With a person map, components that are not on or next to the person are dropped.
    """
    mask = _hysteresis(prob, params.weak, params.strong)
    kernel = _ellipse(params.close_kernel)
    mask = np.asarray(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), dtype=np.uint8)
    mask = _keep_components(mask, person, params)
    return _fill_holes(mask, params.max_hole_px)


def _hysteresis(prob: NDArray[np.float32], weak: float, strong: float) -> NDArray[np.uint8]:
    """Keep weak pixels only where their region also contains a strong one."""
    count, raw_labels = cv2.connectedComponents((prob >= weak).view(np.uint8), connectivity=8)
    labels = np.asarray(raw_labels, dtype=np.int32)
    keep = np.zeros(count, dtype=np.uint8)
    keep[labels[prob >= strong]] = 1
    return _select(keep, labels)


def _keep_components(
    mask: NDArray[np.uint8], person: NDArray[np.float32] | None, params: CleanupParams
) -> NDArray[np.uint8]:
    count, raw_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    labels = np.asarray(raw_labels, dtype=np.int32)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = area >= params.min_area_px
    if person is not None:
        near = _grow(person > 0.5, params.guard_dilate_px)
        overlap = np.bincount(labels[near > 0], minlength=count)
        keep &= overlap >= params.guard_min_overlap * area
    keep[0] = False  # label 0 is the background
    return _select(keep.view(np.uint8), labels)


def _grow(region: NDArray[np.bool_], radius_px: int) -> NDArray[np.uint8]:
    """Dilate at half size: over ten times faster, and the guard's reach need not be exact."""
    height, width = region.shape
    half = (width // 2, height // 2)
    small = cv2.resize(region.view(np.uint8), half, interpolation=cv2.INTER_NEAREST)
    grown = cv2.dilate(small, _ellipse(radius_px | 1))
    return np.asarray(
        cv2.resize(grown, (width, height), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
    )


def _fill_holes(mask: NDArray[np.uint8], max_hole_px: int) -> NDArray[np.uint8]:
    """Fill small gaps fully enclosed by the mask, such as the shadow inside a deep fold."""
    # 4-connectivity, the complement of the mask's 8, so a hole cannot leak out diagonally.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask ^ 1, connectivity=4)
    left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    height, width = mask.shape
    on_border = (
        (left == 0)
        | (top == 0)
        | (left + stats[:, cv2.CC_STAT_WIDTH] == width)
        | (top + stats[:, cv2.CC_STAT_HEIGHT] == height)
    )
    hole = ~on_border & (stats[:, cv2.CC_STAT_AREA] <= max_hole_px)
    hole[0] = False  # label 0 is the mask itself
    return mask | _select(hole.view(np.uint8), labels)


def _select(per_label: NDArray[np.uint8], labels: NDArray[Any]) -> NDArray[np.uint8]:
    return np.take(per_label, labels)


def _ellipse(diameter: int) -> NDArray[np.uint8]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return np.asarray(kernel, dtype=np.uint8)
