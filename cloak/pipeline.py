from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.camera import Frame
from cloak.composite.blend import composite, despill
from cloak.imaging import PROC_SIZE, downscale, to_gray_f32, to_lab, upscale
from cloak.mask.cleanup import clean_mask
from cloak.mask.refine import refine_alpha
from cloak.mask.temporal import TemporalFilter
from cloak.masksource import FrameContext, MaskSource
from cloak.plate.model import Plate
from cloak.timing import StageTimer

PRESENT_AREA = 0.005  # fraction of the frame the cloak must cover to count as being there
FADE_IN_FRAMES = 12
FADE_OUT_FRAMES = 8


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    cleanup: bool = True
    temporal: bool = True
    refine: bool = True
    despill: bool = True


class PresenceFade:
    """Ramps the effect in when a cloak appears and out when it goes, so it never pops."""

    def __init__(self) -> None:
        self._presence = 0.0

    def update(self, alpha_proc: NDArray[np.float32]) -> float:
        present = np.count_nonzero(alpha_proc > 0.5) > PRESENT_AREA * alpha_proc.size
        step = 1 / FADE_IN_FRAMES if present else -1 / FADE_OUT_FRAMES
        self._presence = min(max(self._presence + step, 0.0), 1.0)
        return self._presence


@dataclass(slots=True)
class FrameResult:
    output_bgr: NDArray[np.uint8]  # capture size, unmirrored
    # Processing size: "frame", "plate", "prob", "clean", "alpha", "alpha_refined".
    layers: dict[str, NDArray[Any]]
    stats: dict[str, float]


class Pipeline:
    def __init__(self, timer: StageTimer, cfg: PipelineConfig = PipelineConfig()) -> None:
        self._timer = timer
        self._cfg = cfg
        self._temporal = TemporalFilter()
        self._fade = PresenceFade()
        self._despill_dir: NDArray[np.float64] | None = None
        self._plate: Plate | None = None
        self._plate_proc: NDArray[np.uint8] | None = None
        self._source: MaskSource | None = None

    def set_plate(self, plate: Plate) -> None:
        self._plate = plate
        self._plate_proc = downscale(plate.image, PROC_SIZE).astype(np.uint8)

    @property
    def plate_proc(self) -> NDArray[np.uint8]:
        assert self._plate_proc is not None
        return self._plate_proc

    def set_mask_source(self, source: MaskSource) -> None:
        self._source = source

    @property
    def config(self) -> PipelineConfig:
        return self._cfg

    def set_config(self, cfg: PipelineConfig) -> None:
        if cfg.temporal and not self._cfg.temporal:
            self._temporal.reset()
        self._cfg = cfg

    def set_despill_direction(self, ab_dir: NDArray[np.float64] | None) -> None:
        """Unit a*b* vector of the cloak's hue, or None when it is not known."""
        self._despill_dir = ab_dir

    def reset(self) -> None:
        """Forget earlier frames, so the next cloak fades in from nothing."""
        self._temporal.reset()
        self._fade = PresenceFade()

    def prepare(self, frame: Frame) -> FrameContext:
        """The processing-size views of a frame that mask sources read."""
        proc_bgr = downscale(frame.image, PROC_SIZE)
        lab_L, lab_ab = to_lab(proc_bgr)
        return FrameContext(frame, proc_bgr, lab_L, lab_ab, person=None)

    def process(self, frame: Frame) -> FrameResult:
        """Hide the cloak in one frame. Needs a plate and a mask source to be set."""
        assert self._plate is not None
        assert self._plate_proc is not None
        assert self._source is not None

        with self._timer.stage("prep"):
            ctx = self.prepare(frame)
        with self._timer.stage("mask"):
            prob = self._source.probability(ctx)
        # Disabled stages are still timed, so the HUD shows them drop to zero.
        with self._timer.stage("cleanup"):
            mask = prob
            if self._cfg.cleanup:
                mask = clean_mask(prob, ctx.person).astype(np.float32)
        with self._timer.stage("temporal"):
            alpha = mask
            if self._cfg.temporal:
                gray = cv2.cvtColor(ctx.proc_bgr, cv2.COLOR_BGR2GRAY)
                alpha = self._temporal.apply(mask, np.asarray(gray, dtype=np.uint8))
        with self._timer.stage("refine"):
            if self._cfg.refine:
                alpha_cap = refine_alpha(alpha, to_gray_f32(frame.image))
            else:
                height, width = frame.image.shape[:2]
                alpha_cap = upscale(alpha, (width, height))
        with self._timer.stage("composite"):
            alpha_cap = alpha_cap * np.float32(self._fade.update(alpha))
            blended = composite(frame.image, self._plate.image, alpha_cap)
        with self._timer.stage("despill"):
            if self._cfg.despill and self._despill_dir is not None:
                blended = despill(blended, alpha_cap, self._despill_dir)
        with self._timer.stage("output"):
            # Saturating conversion in OpenCV, about ten times faster than clip + astype.
            output = np.asarray(cv2.convertScaleAbs(blended), dtype=np.uint8)

        layers: dict[str, NDArray[Any]] = {
            "frame": ctx.proc_bgr,
            "plate": self._plate_proc,
            "prob": prob,
            "clean": (mask * 255).astype(np.uint8),
            "alpha": alpha,
            "alpha_refined": downscale(alpha_cap, PROC_SIZE),
        }
        return FrameResult(output, layers, {"cloak_fraction": float(alpha.mean())})
