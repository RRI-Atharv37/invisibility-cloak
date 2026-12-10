"""Heat-haze look: the hidden cloak bends the background behind it, with a faint colour fringe."""

import cv2
import numpy as np
from numpy.typing import NDArray

FIELD_SHAPE = (18, 32, 2)  # coarse random displacement, (rows, cols, xy)
FIELD_PERIOD_S = 1.5
OFFSET_PX_AT_720 = 6.0
CHANNEL_DISPERSION = (0.85, 1.0, 1.15)  # B, G, R: red bends furthest
EDGE_GAIN = 8.0
EDGE_BLUR_SIGMA_PX = 3.0
INTERIOR_WEIGHT = 0.35
HIGHLIGHT = 0.04 * 255.0
MIN_ALPHA = 0.001
PAD_PX = 16  # more than the largest offset, so samples stay inside the cropped region


class Cinematic:
    def __init__(self, size_cap: tuple[int, int], rng: np.random.Generator | None = None) -> None:
        self._size = size_cap
        self._rng = rng if rng is not None else np.random.default_rng()
        self._from = self._random_field()
        self._to = self._random_field()
        self._started: float | None = None
        width, height = size_cap
        x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self._grid = np.dstack([x, y])

    def render(
        self,
        composite: NDArray[np.float32],
        plate_matched: NDArray[np.float32],
        alpha_cap: NDArray[np.float32],
        unknown_cap: NDArray[np.float32],
        t: float,
    ) -> NDArray[np.float32]:
        """Refract the plate through the cloak. Modifies `composite`.

        `unknown_cap` is 1 where the plate was never observed; extra distortion there hides
        that its content is made up. `t` is in seconds.
        """
        displacement = self._displacement(t)
        x, y, width, height = cv2.boundingRect((alpha_cap > MIN_ALPHA).view(np.uint8))
        if width == 0:
            return composite
        # Even bounds, so the region lines up with the half-size field.
        top, left = max(y - PAD_PX, 0) & ~1, max(x - PAD_PX, 0) & ~1
        bottom = min(y + height + PAD_PX + 1, self._size[1]) & ~1
        right = min(x + width + PAD_PX + 1, self._size[0]) & ~1
        rows, cols = slice(top, bottom), slice(left, right)

        alpha = alpha_cap[rows, cols]
        full = (alpha.shape[1], alpha.shape[0])
        # The edge glow and the offsets are smooth, so half size is enough and far cheaper.
        half = (full[0] // 2, full[1] // 2)
        alpha_half = cv2.resize(alpha, half, interpolation=cv2.INTER_AREA)
        gradient = cv2.magnitude(
            cv2.Sobel(alpha_half, cv2.CV_32F, 1, 0), cv2.Sobel(alpha_half, cv2.CV_32F, 0, 1)
        )
        # A gradient measured at half size is twice as steep per pixel.
        steep = cv2.min(cv2.multiply(gradient, EDGE_GAIN / 2), 1.0)
        edge_half = cv2.GaussianBlur(steep, (0, 0), EDGE_BLUR_SIGMA_PX / 2)
        unknown_half = np.ascontiguousarray(unknown_cap[rows, cols][::2, ::2])
        weight = cv2.add(
            cv2.addWeighted(edge_half, 1.0, alpha_half, INTERIOR_WEIGHT, 0), unknown_half
        )
        weight = cv2.min(weight, 1.0)
        strength = OFFSET_PX_AT_720 * self._size[1] / 720
        field_half = np.ascontiguousarray(
            displacement[top // 2 : bottom // 2, left // 2 : right // 2]
        )
        offset_half = cv2.multiply(field_half, cv2.merge([weight, weight]), scale=strength)
        offset = cv2.resize(offset_half, full, interpolation=cv2.INTER_LINEAR)
        edge = cv2.resize(edge_half, full, interpolation=cv2.INTER_LINEAR)

        # remap reads coordinates relative to the cropped plate it is given.
        grid = self._grid[: full[1], : full[0]]
        source = plate_matched[rows, cols]
        channels = [
            cv2.remap(
                cv2.extractChannel(source, c),
                cv2.scaleAdd(offset, dispersion, grid),
                None,  # type: ignore[arg-type]  # a two-channel first map needs no second
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            for c, dispersion in enumerate(CHANNEL_DISPERSION)
        ]
        refracted = cv2.merge(channels)

        region = composite[rows, cols]
        k = cv2.min(cv2.add(alpha, edge), 1.0)
        blended = cv2.blendLinear(refracted, region, k, 1.0 - np.asarray(k, dtype=np.float32))
        highlight = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
        cv2.scaleAdd(highlight, HIGHLIGHT, blended, dst=region)
        return composite

    def _displacement(self, t: float) -> NDArray[np.float32]:
        """The current random vector field, at half the capture size."""
        if self._started is None:
            self._started = t
        phase = (t - self._started) / FIELD_PERIOD_S
        if phase >= 1.0:
            self._from, self._to = self._to, self._random_field()
            self._started = t
            phase = 0.0
        eased = phase * phase * (3.0 - 2.0 * phase)
        field = cv2.addWeighted(self._from, 1.0 - eased, self._to, eased, 0.0)
        # Cubic to a quarter size, then linear: the same smooth field at a fraction of the cost.
        width, height = self._size
        smooth = cv2.resize(field, (width // 4, height // 4), interpolation=cv2.INTER_CUBIC)
        half = cv2.resize(smooth, (width // 2, height // 2), interpolation=cv2.INTER_LINEAR)
        return np.asarray(half, dtype=np.float32)

    def _random_field(self) -> NDArray[np.float32]:
        return self._rng.uniform(-1.0, 1.0, FIELD_SHAPE).astype(np.float32)
