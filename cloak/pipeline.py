from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cloak.camera import Frame
from cloak.composite.blend import composite
from cloak.imaging import PROC_SIZE, downscale, to_lab, upscale
from cloak.masksource import FrameContext, MaskSource
from cloak.plate.model import Plate
from cloak.timing import StageTimer


@dataclass(slots=True)
class FrameResult:
    output_bgr: NDArray[np.uint8]  # capture size, unmirrored
    layers: dict[str, NDArray[Any]]  # processing size: "frame", "plate", "prob", "alpha"
    stats: dict[str, float]


class Pipeline:
    def __init__(self, timer: StageTimer) -> None:
        self._timer = timer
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
        with self._timer.stage("upscale"):
            height, width = frame.image.shape[:2]
            alpha_cap = upscale(prob, (width, height))
        with self._timer.stage("composite"):
            blended = composite(frame.image, self._plate.image, alpha_cap)
            output = np.clip(blended, 0, 255).astype(np.uint8)

        layers: dict[str, NDArray[Any]] = {
            "frame": ctx.proc_bgr,
            "plate": self._plate_proc,
            "prob": prob,
            "alpha": prob,
        }
        return FrameResult(output, layers, {"cloak_fraction": float(prob.mean())})
