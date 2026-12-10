"""Notices that the camera has moved since the plate was taken, and moves the plate to match."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import CAP_SIZE, PROC_SIZE
from cloak.plate.model import Plate

ALIGN_EVERY_N_FRAMES = 15
FEATURES = 1000
PYRAMID_LEVELS = 3  # a bumped camera shifts and tilts but barely changes scale
FAST_THRESHOLD = 7  # OpenCV's 20 finds too few corners in a dim room to reach MIN_MATCHES
MATCH_RATIO = 0.75  # Lowe's ratio test
MIN_MATCHES = 40
RANSAC_THRESHOLD_PX = 3.0
SHIFT_THRESHOLD_PX = 1.5  # at processing size; below this the warp's blur costs more than it gains
MAX_SHIFT_PX = 40.0  # beyond this too much of the new view was never in the plate
MISSES_BEFORE_LOST = 3
GRID_POINTS = 5


@dataclass(frozen=True, slots=True)
class AlignResult:
    homography_cap: NDArray[np.float64] | None  # plate to frame; None when no warp is needed
    inliers: int
    shift_px: float  # at processing size
    lost: bool


class PlateAligner:
    """ORB feature matching between the plate and the background still visible in the frame."""

    def __init__(self) -> None:
        self._orb = cv2.ORB.create(
            nfeatures=FEATURES, nlevels=PYRAMID_LEVELS, fastThreshold=FAST_THRESHOLD
        )
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._misses = 0

    def check(
        self,
        plate_gray_proc: NDArray[np.uint8],
        frame_gray_proc: NDArray[np.uint8],
        background_proc: NDArray[np.bool_],
    ) -> AlignResult:
        mask = background_proc.view(np.uint8) * np.uint8(255)
        plate_points, plate_desc = self._orb.detectAndCompute(plate_gray_proc, mask)
        frame_points, frame_desc = self._orb.detectAndCompute(frame_gray_proc, mask)
        # A background this plain cannot show whether the camera moved.
        if len(plate_points) < MIN_MATCHES:
            return AlignResult(None, 0, 0.0, lost=False)
        # The ratio test needs two candidates per feature.
        if len(frame_points) < 2:
            return self._miss(0)
        pairs = self._matcher.knnMatch(plate_desc, frame_desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < MATCH_RATIO * p[1].distance]
        if len(good) < MIN_MATCHES:
            return self._miss(0)

        src = np.array([plate_points[m.queryIdx].pt for m in good], dtype=np.float32)
        dst = np.array([frame_points[m.trainIdx].pt for m in good], dtype=np.float32)
        found, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESHOLD_PX)
        # findHomography returns an empty result when it cannot estimate one.
        if np.size(found) != 9:
            return self._miss(0)
        inliers = int(np.count_nonzero(inlier_mask))
        if inliers < MIN_MATCHES:
            return self._miss(inliers)
        homography = np.asarray(found, dtype=np.float64)
        shift = _median_shift(homography)
        if shift > MAX_SHIFT_PX:
            return self._miss(inliers, shift)

        self._misses = 0
        warp = _to_cap(homography) if shift > SHIFT_THRESHOLD_PX else None
        return AlignResult(warp, inliers, shift, lost=False)

    def _miss(self, inliers: int, shift: float = 0.0) -> AlignResult:
        self._misses += 1
        return AlignResult(None, inliers, shift, lost=self._misses >= MISSES_BEFORE_LOST)


def warp_plate(plate: Plate, h_cap: NDArray[np.float64]) -> Plate:
    """The plate as the moved camera sees it. Newly exposed borders count as never observed."""
    image = cv2.warpPerspective(plate.image, h_cap, CAP_SIZE, borderMode=cv2.BORDER_REPLICATE)
    observed = cv2.warpPerspective(
        plate.observed,
        h_cap,
        CAP_SIZE,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return Plate(np.asarray(image, dtype=np.float32), np.asarray(observed, dtype=np.uint8))


def _median_shift(homography: NDArray[np.float64]) -> float:
    """How far a grid of points over the processing frame moves under the homography."""
    width, height = PROC_SIZE
    x, y = np.meshgrid(np.linspace(0, width, GRID_POINTS), np.linspace(0, height, GRID_POINTS))
    points = np.stack([x.ravel(), y.ravel()], axis=1).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(points, homography)
    return float(np.median(np.linalg.norm(moved - points, axis=2)))


def _to_cap(homography_proc: NDArray[np.float64]) -> NDArray[np.float64]:
    scale = CAP_SIZE[0] / PROC_SIZE[0]
    s = np.diag([scale, scale, 1.0])
    return s @ homography_proc @ np.linalg.inv(s)
