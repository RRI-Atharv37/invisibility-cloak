import logging
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.camera import Frame
from cloak.composite.blend import composite, despill
from cloak.composite.cinematic import Cinematic
from cloak.imaging import CAP_SIZE, PROC_SIZE, downscale, to_gray_f32, to_lab, to_u8, upscale
from cloak.mask.cleanup import clean_mask
from cloak.mask.refine import refine_alpha
from cloak.mask.temporal import TemporalFilter
from cloak.masksource import FrameContext, MaskSource
from cloak.person.segmenter import PersonSegmenter
from cloak.plate.align import ALIGN_EVERY_N_FRAMES, PlateAligner, warp_plate
from cloak.plate.model import Plate, update_plate
from cloak.plate.photometric import IDENTITY, apply_color_transform, fit_to_visible
from cloak.timing import StageTimer

log = logging.getLogger(__name__)

PRESENT_AREA = 0.005  # fraction of the frame the cloak must cover to count as being there
FADE_IN_FRAMES = 12
FADE_OUT_FRAMES = 8
SEGMENTER_FRAME_MS = 33  # timestamps only have to increase; real time could repeat a value
NO_CLOAK_ALPHA = 0.02  # below this a pixel shows the room, not the cloak
NO_PERSON_PROB = 0.2
NO_CLOTH_PROB = 0.2  # a pixel at or above this was taken for cloth, even if the guard rejected it
STILL_LEVELS = 10  # gray levels of change above which a pixel is not trusted for the plate
PLATE_UPDATE_EVERY_N_FRAMES = 4  # a changed background is 90 % absorbed after about 3 s
PLATE_PERSON_PROB = 0.5
UNKNOWN_BLUR_SIGMA_PX = 4.0


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    cleanup: bool = True
    temporal: bool = True
    refine: bool = True
    despill: bool = True
    guard: bool = True
    photometric: bool = True
    plate_update: bool = True
    align: bool = True
    cinematic: bool = False
    fade: bool = True  # off when the mask itself is being measured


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
    # Processing size: "frame", "plate", "plate_matched", "prob", "clean", "alpha",
    # "alpha_refined", and "person" when a segmenter is available.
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
        self._plate_proc: NDArray[np.float32] | None = None
        self._source: MaskSource | None = None
        self._object_level = False
        self._segmenter: PersonSegmenter | None = None
        self._segmenter_calls = 0
        self._transform = IDENTITY
        self._frame_count = 0
        self._aligner = PlateAligner()
        self._camera_lost = False
        self._cinematic = Cinematic(CAP_SIZE)
        self._unknown: NDArray[np.float32] | None = None  # cached from the plate

    def set_plate(self, plate: Plate) -> None:
        self._replace_plate(plate)
        self._transform = IDENTITY
        self._aligner = PlateAligner()
        self._camera_lost = False

    @property
    def plate_proc(self) -> NDArray[np.uint8]:
        assert self._plate_proc is not None
        return to_u8(self._plate_proc)

    def plate_snapshot(self) -> Plate:
        """A copy of the plate as it is now; the live one keeps changing in place."""
        assert self._plate is not None
        return Plate(self._plate.image.copy(), self._plate.observed.copy())

    def set_person_segmenter(self, segmenter: PersonSegmenter | None) -> None:
        self._segmenter = segmenter

    @property
    def has_person_segmenter(self) -> bool:
        return self._segmenter is not None

    def plate_person_free(self) -> NDArray[np.bool_] | None:
        """Where the plate shows no person, or None without a segmenter."""
        person = self.segment_person(self.plate_proc)
        return None if person is None else person < NO_PERSON_PROB

    def plate_person_fraction(self) -> float:
        """Share of the plate that shows a person; 0 without a segmenter."""
        person = self.segment_person(self.plate_proc)
        return 0.0 if person is None else float(np.mean(person > PLATE_PERSON_PROB))

    def set_mask_source(self, source: MaskSource, *, object_level: bool = False) -> None:
        """`object_level` marks a source that already outlines one object, as a tracker does,
        so its mask skips the speckle cleanup and the person guard.
        """
        self._source = source
        self._object_level = object_level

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
        self._transform = IDENTITY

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

        cfg = self._cfg
        self._frame_count += 1
        with self._timer.stage("prep"):
            ctx = self.prepare(frame)
        with self._timer.stage("person"):
            # The plate stages need it too, so switching the guard off does not stop it.
            if cfg.guard or cfg.photometric or cfg.plate_update or cfg.align:
                ctx = replace(ctx, person=self.segment_person(frame.image))
        with self._timer.stage("track" if self._object_level else "mask"):
            prob = self._source.probability(ctx)
        # Disabled stages are still timed, so the HUD shows them drop to zero.
        with self._timer.stage("cleanup"):
            mask = prob
            if cfg.cleanup and not self._object_level:
                mask = clean_mask(prob, ctx.person if cfg.guard else None).astype(np.float32)
        with self._timer.stage("temporal"):
            alpha = mask
            # The plate update reads the filter's motion estimate, even with smoothing off.
            if cfg.temporal or cfg.plate_update:
                gray = cv2.cvtColor(ctx.proc_bgr, cv2.COLOR_BGR2GRAY)
                smoothed = self._temporal.apply(mask, np.asarray(gray, dtype=np.uint8))
                if cfg.temporal:
                    alpha = smoothed
        with self._timer.stage("refine"):
            if cfg.refine:
                alpha_cap = refine_alpha(alpha, to_gray_f32(frame.image))
            else:
                height, width = frame.image.shape[:2]
                alpha_cap = upscale(alpha, (width, height))
        # Timed only on the frames it runs, so the HUD shows what one check costs.
        if self._frame_count % ALIGN_EVERY_N_FRAMES == 0:
            with self._timer.stage("align"):
                if cfg.align:
                    self._align_plate(ctx, alpha, prob)
                else:
                    self._camera_lost = False
        with self._timer.stage("photometric"):
            fit_samples = 0
            plate_cap, plate_proc = self._plate.image, self._plate_proc
            if cfg.photometric:
                fit_samples = self._fit_transform(ctx, alpha, prob)
                plate_cap = apply_color_transform(plate_cap, self._transform)
                plate_proc = apply_color_transform(plate_proc, self._transform)
            else:
                self._transform = IDENTITY
        with self._timer.stage("composite"):
            presence = self._fade.update(alpha) if cfg.fade else 1.0
            faded = alpha_cap * np.float32(presence)
            blended = composite(frame.image, plate_cap, faded)
        with self._timer.stage("despill"):
            if cfg.despill and self._despill_dir is not None:
                blended = despill(blended, faded, self._despill_dir)
        with self._timer.stage("cinematic"):
            if cfg.cinematic:
                blended = self._cinematic.render(
                    blended, plate_cap, faded, self._unknown_mask(), frame.t
                )
        with self._timer.stage("output"):
            output = to_u8(blended)
        layers: dict[str, NDArray[Any]] = {
            "frame": ctx.proc_bgr,
            "plate": self.plate_proc,
            "plate_matched": to_u8(plate_proc),
            "prob": prob,
            "clean": (mask * 255).astype(np.uint8),
            "alpha": alpha,
            "alpha_refined": downscale(faded, PROC_SIZE),
        }
        if ctx.person is not None:
            layers["person"] = ctx.person
        # After compositing, so this frame is blended with the plate its transform was fitted to.
        with self._timer.stage("plate_update"):
            if cfg.plate_update and self._frame_count % PLATE_UPDATE_EVERY_N_FRAMES == 0:
                # The unfaded alpha: a cloak that is still fading in must not enter the plate.
                self._update_plate(ctx, alpha_cap, prob)

        stats = {
            "cloak_fraction": float(alpha.mean()),
            "fit_samples": float(fit_samples),
            "camera_lost": float(self._camera_lost),
        }
        for i, channel in enumerate("bgr"):
            stats[f"gain_{channel}"] = float(self._transform.gain[i])
            stats[f"offset_{channel}"] = float(self._transform.offset[i])
        return FrameResult(output, layers, stats)

    def segment_person(self, bgr: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        """Person probability at processing size, or None without a segmenter."""
        if self._segmenter is None:
            return None
        self._segmenter_calls += 1
        return self._segmenter.segment(bgr, self._segmenter_calls * SEGMENTER_FRAME_MS)

    def _replace_plate(self, plate: Plate) -> None:
        self._plate = plate
        self._plate_proc = downscale(plate.image, PROC_SIZE)
        self._unknown = None

    def _unknown_mask(self) -> NDArray[np.float32]:
        """Soft mask of the capture-size pixels the plate has never observed."""
        assert self._plate is not None
        if self._unknown is None:
            self._unknown = unknown_mask(self._plate.observed)
        return self._unknown

    def _align_plate(
        self, ctx: FrameContext, alpha_proc: NDArray[np.float32], prob: NDArray[np.float32]
    ) -> None:
        assert self._plate is not None
        background = visible_background(alpha_proc, ctx.person, self._plate.observed, prob)
        result = self._aligner.check(
            np.asarray(cv2.cvtColor(self.plate_proc, cv2.COLOR_BGR2GRAY), dtype=np.uint8),
            np.asarray(cv2.cvtColor(ctx.proc_bgr, cv2.COLOR_BGR2GRAY), dtype=np.uint8),
            background,
        )
        self._camera_lost = result.lost
        if result.homography_cap is not None:
            log.debug("plate re-aligned, shift %.1f px", result.shift_px)
            self._replace_plate(warp_plate(self._plate, result.homography_cap))

    def _fit_transform(
        self, ctx: FrameContext, alpha_proc: NDArray[np.float32], prob: NDArray[np.float32]
    ) -> int:
        """Update the plate-to-frame colour transform; returns how many pixels it could use."""
        assert self._plate is not None
        assert self._plate_proc is not None
        visible = visible_background(alpha_proc, ctx.person, self._plate.observed, prob)
        self._transform, samples = fit_to_visible(
            self._plate_proc, ctx.proc_bgr, visible, self._transform
        )
        return samples

    def _update_plate(
        self, ctx: FrameContext, alpha_cap: NDArray[np.float32], prob: NDArray[np.float32]
    ) -> None:
        assert self._plate is not None
        motion = self._temporal.motion
        # Without a person map, someone standing still would be absorbed into the background.
        if motion is None or ctx.person is None:
            return
        quiet = (ctx.person < NO_PERSON_PROB) & (motion < STILL_LEVELS) & (prob < NO_CLOTH_PROB)
        height, width = alpha_cap.shape
        quiet_cap = cv2.resize(
            quiet.view(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        )
        eligible = (alpha_cap < NO_CLOAK_ALPHA) & (np.asarray(quiet_cap) > 0)
        update_plate(self._plate, ctx.frame.image, eligible, self._transform)
        self._replace_plate(self._plate)


def visible_background(
    alpha_proc: NDArray[np.float32],
    person: NDArray[np.float32] | None,
    plate_observed_cap: NDArray[np.uint8],
    cloth_prob: NDArray[np.float32],
) -> NDArray[np.bool_]:
    """Processing-size pixels where the frame shows background that the plate has seen.

    `cloth_prob` is the mask source's output before the person guard: a cloth the guard
    rejected has alpha 0 but is still cloth, so it must not count as background.
    """
    visible = (alpha_proc < NO_CLOAK_ALPHA) & (cloth_prob < NO_CLOTH_PROB)
    if person is not None:
        visible &= person < NO_PERSON_PROB
    visible &= downscale(plate_observed_cap, PROC_SIZE) > 0
    return visible


def unknown_mask(plate_observed_cap: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Soft mask of the capture-size pixels the plate has never observed."""
    unseen: NDArray[np.bool_] = plate_observed_cap == 0
    mask: NDArray[np.float32] = unseen.astype(np.float32)
    if unseen.any():
        blurred = cv2.GaussianBlur(mask, (0, 0), UNKNOWN_BLUR_SIGMA_PX)
        mask = np.asarray(blurred, dtype=np.float32)
    return mask
