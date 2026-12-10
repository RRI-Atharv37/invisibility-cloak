"""Renders a raw session at full quality: the whole clip is known, so nothing has to be causal.

Masks are tracked or matched at capture size, smoothed in both directions of time so that they
do not lag, and composited over a plate whose never-seen regions are inpainted first. Per-frame
images live in a temporary folder, so memory use does not grow with the length of the clip.
"""

import contextlib
import itertools
import logging
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.assets import model_path
from cloak.camera import Frame
from cloak.color.chroma_model import ChromaMaskSource, hue_direction
from cloak.composite.blend import composite, despill
from cloak.composite.cinematic import Cinematic
from cloak.gpu import TRACKER_BACKEND, TRACKER_DEVICE, probe_gpu
from cloak.imaging import (
    CAP_SIZE,
    PROC_SIZE,
    downscale,
    read_image,
    to_lab,
    to_u8,
    upscale,
    write_image,
)
from cloak.mask.cleanup import CleanupParams, clean_mask
from cloak.mask.refine import refine_alpha
from cloak.mask.temporal import TemporalFilter
from cloak.masksource import FrameContext
from cloak.offline.inpaint import InpaintMethod, inpaint_plate
from cloak.offline.propainter_bridge import ProPainterError, find_propainter, run_propainter
from cloak.offline.session import RawSession, load_session, read_frames
from cloak.person.segmenter import PersonModelError, PersonSegmenter
from cloak.pipeline import unknown_mask, visible_background
from cloak.plate.model import Plate
from cloak.plate.photometric import IDENTITY, apply_color_transform, fit_to_visible
from cloak.record import VideoWriter

log = logging.getLogger(__name__)

OUTPUT_NAME = "render.mp4"
OUTPUT_CRF = 18
JPEG_QUALITY = 95
REFINE_RADIUS_PX = 16
REFINE_EPS = 1e-4
INTERIOR_MARGIN_PX = 17  # ellipse diameter: this far inside the mask there is no edge to find
# Tracker probabilities outside this range count as certain. Just after the prompt it reports
# only about 0.85 inside the cloth, which would leave the cloth faintly visible.
TRACKER_SOFT_RANGE = (0.2, 0.8)
HOLE_GROW_PX = 9  # ellipse diameter; the rim of a seen region is built from few samples
HOLE_ALPHA = 0.05  # below this the plate does not show through
WARMUP_FITS = 20  # enough for the smoothed colour fit to settle on the first frame
# The live cleanup sizes are for processing size; here lengths double and areas quadruple.
CAP_CLEANUP = CleanupParams(close_kernel=9, min_area_px=1600, guard_dilate_px=50, max_hole_px=32000)

InpaintChoice = InpaintMethod | Literal["none"]
PersonMap = Callable[[NDArray[np.uint8]], NDArray[np.float32] | None]


class RenderError(Exception):
    """The session cannot be rendered as asked."""


@dataclass(frozen=True, slots=True)
class RenderOptions:
    inpaint: InpaintChoice = "lama"
    cinematic: bool = False
    side_by_side: bool = False
    propainter_root: Path | None = None


class _StageClock:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Generator[None]:
        log.info("%s...", name)
        start = time.perf_counter()
        yield
        self.seconds[name] = time.perf_counter() - start


@dataclass(frozen=True, slots=True)
class _Workspace:
    root: Path

    def folder(self, name: str) -> Path:
        path = self.root / name
        path.mkdir(exist_ok=True)
        return path

    def frame(self, index: int) -> Path:
        return self.folder("frames") / f"{index:05d}.jpg"

    def mask(self, stage: str, index: int) -> Path:
        return self.folder(stage) / f"{index:05d}.png"


def render_session(directory: Path, opts: RenderOptions) -> Path:
    """Write <directory>/render.mp4, mirrored like the live preview."""
    session = load_session(directory)
    if session.size != CAP_SIZE:
        raise RenderError(f"expected {CAP_SIZE} frames, the session has {session.size}")
    # Before the slow stages, so that a wrong path is reported at once.
    if opts.propainter_root is not None:
        find_propainter(opts.propainter_root)
    started = time.perf_counter()
    clock = _StageClock()
    output = directory / OUTPUT_NAME
    with (
        _person_map() as person_map,
        tempfile.TemporaryDirectory(prefix="render-", dir=directory) as temporary,
    ):
        work = _Workspace(Path(temporary))
        with clock.stage("extract"):
            count = _extract_frames(session, work)
        with clock.stage("masks"):
            _compute_masks(session, work, count, person_map)
        with clock.stage("smooth"):
            shows_through = _smooth_and_refine(work, count)
        plate = session.plate
        fills: Path | None = None
        if opts.propainter_root is not None:
            with clock.stage("propainter"):
                fills = _propainter_fills(work, count, opts.propainter_root)
        else:
            with clock.stage("inpaint"):
                plate = _fill_plate(plate, shows_through, opts.inpaint)
        unfinished = work.root / OUTPUT_NAME
        with clock.stage("compose"):
            _compose(session, work, plate, fills, person_map, opts, unfinished)
        unfinished.replace(output)
    total = time.perf_counter() - started
    per_frame = ", ".join(f"{name} {s * 1000 / count:.1f}" for name, s in clock.seconds.items())
    log.info("rendered %d frames in %.1f s", count, total)
    log.info("ms per frame: %s", per_frame)
    return output


def matte_session(session: RawSession) -> Generator[NDArray[np.float32]]:
    """Each frame's final alpha at capture size, exactly as render_session composites it."""
    with (
        _person_map() as person_map,
        tempfile.TemporaryDirectory(prefix="matte-") as temporary,
    ):
        work = _Workspace(Path(temporary))
        count = _extract_frames(session, work)
        _compute_masks(session, work, count, person_map)
        _smooth_and_refine(work, count)
        for index in range(count):
            yield _read_alpha(work.mask("alpha", index))


@contextlib.contextmanager
def _person_map() -> Generator[PersonMap]:
    try:
        segmenter = PersonSegmenter(model_path("selfie_landscape"))
    except (OSError, PersonModelError) as error:
        log.warning("rendering without the person map: %s", error)
        yield lambda _: None
        return
    timestamps = itertools.count(step=33)  # they only have to increase
    try:
        yield lambda frame: segmenter.segment(frame, next(timestamps))
    finally:
        segmenter.close()


def _extract_frames(session: RawSession, work: _Workspace) -> int:
    """JPEG copies for the tracker, and for reading the clip backward. Returns the count."""
    count = 0
    for frame, _ in read_frames(session.video):
        write_image(work.frame(count), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        count += 1
    if count == 0:
        raise RenderError(f"{session.video} has no frames")
    return count


def _compute_masks(
    session: RawSession, work: _Workspace, count: int, person_map: PersonMap
) -> None:
    """Write each frame's cloak probability, at capture size, to prob/."""
    if session.mode == "anycloth":
        _track_masks(session, work, count)
        return
    if session.chroma_model is None:
        raise RenderError("the session has no colour model")
    source = ChromaMaskSource(session.chroma_model)
    for index, (frame, stamp) in enumerate(read_frames(session.video)):
        lab_L, lab_ab = to_lab(frame)
        ctx = FrameContext(Frame(frame, index, stamp / 1000), frame, lab_L, lab_ab, person=None)
        person = person_map(frame)
        if person is not None:
            person = upscale(person, CAP_SIZE)
        prob = source.probability(ctx)
        # Before the guard: a cloth it rejects still must not count as background in _compose.
        write_image(work.mask("cloth", index), to_u8(prob * 255))
        mask = clean_mask(prob, person if session.guard else None, CAP_CLEANUP)
        write_image(work.mask("prob", index), mask * 255)


def _track_masks(session: RawSession, work: _Workspace, count: int) -> None:
    if session.prompt is None:
        raise RenderError("the cloak was never in view while recording, so there is no prompt")
    gpu = probe_gpu()
    if not gpu.available:
        raise RenderError(f"an any-cloth session needs the GPU tracker: {gpu.reason}")
    # Imported here because they need torch, from the gpu extra.
    from cloak.tracker.backends import load_backend
    from cloak.tracker.bidirectional import track_both_ways

    prompt_frame, point = session.prompt
    prompt_frame = min(prompt_frame, count - 1)
    frames = [work.frame(index) for index in range(count)]
    predictor = load_backend(TRACKER_BACKEND, TRACKER_DEVICE)
    low, high = TRACKER_SOFT_RANGE
    for index, prob in track_both_ways(predictor, frames, prompt_frame, point, TRACKER_DEVICE):
        sure = np.clip((prob - low) / (high - low), 0.0, 1.0).astype(np.float32)
        write_image(work.mask("prob", index), to_u8(sure * 255))


def _smooth_and_refine(work: _Workspace, count: int) -> NDArray[np.bool_]:
    """Write the final alphas to alpha/. Returns where the background ever shows through.

    The temporal filter runs once forward and once backward; the average of the two does not
    trail behind a moving edge, which a single pass cannot avoid. Neither the filter nor the
    edge refinement may thin the mask well inside it: averaging over time and the guided
    filter's habit of copying a patterned cloth into the alpha would both let the cloth show.
    """
    forward = TemporalFilter()
    for index in range(count):
        gray = read_image(work.frame(index), cv2.IMREAD_GRAYSCALE)
        smoothed = forward.apply(_read_alpha(work.mask("prob", index)), gray)
        write_image(work.mask("forward", index), to_u8(smoothed * 255))

    interior = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (INTERIOR_MARGIN_PX, INTERIOR_MARGIN_PX)
    )
    backward = TemporalFilter()
    shows_through = np.zeros((CAP_SIZE[1], CAP_SIZE[0]), dtype=np.bool_)
    for index in reversed(range(count)):
        gray = read_image(work.frame(index), cv2.IMREAD_GRAYSCALE)
        prob = _read_alpha(work.mask("prob", index))
        smoothed = backward.apply(prob, gray)
        alpha = (smoothed + _read_alpha(work.mask("forward", index))) * np.float32(0.5)
        refined = refine_alpha(
            alpha, gray.astype(np.float32) / 255.0, REFINE_RADIUS_PX, REFINE_EPS, scale=1.0
        )
        refined = np.maximum(refined, np.asarray(cv2.erode(prob, interior), dtype=np.float32))
        shows_through |= refined > HOLE_ALPHA
        write_image(work.mask("alpha", index), to_u8(refined * 255))
    return shows_through


def _fill_plate(plate: Plate, shows_through: NDArray[np.bool_], method: InpaintChoice) -> Plate:
    """Inpaint the never-seen parts of the plate that the cloak will reveal."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HOLE_GROW_PX, HOLE_GROW_PX))
    unseen = cv2.dilate((plate.observed == 0).view(np.uint8), kernel)
    hole: NDArray[np.bool_] = (np.asarray(unseen) > 0) & shows_through
    log.info("plate hole behind the cloak: %.1f%% of the frame", hole.mean() * 100)
    if method == "none" or not hole.any():
        return plate
    return inpaint_plate(plate, hole, method)


def _propainter_fills(work: _Workspace, count: int, propainter_root: Path) -> Path:
    for index in range(count):
        alpha = _read_alpha(work.mask("alpha", index))
        write_image(work.mask("holes", index), (alpha > HOLE_ALPHA).view(np.uint8) * 255)
    fills = run_propainter(
        work.folder("frames"), work.folder("holes"), work.folder("propainter"), propainter_root
    )
    written = sum(1 for _ in fills.glob("*.png"))
    if written < count:
        raise ProPainterError(f"ProPainter wrote {written} frames for a clip of {count}")
    return fills


def _compose(
    session: RawSession,
    work: _Workspace,
    plate: Plate,
    fills: Path | None,
    person_map: PersonMap,
    opts: RenderOptions,
    output: Path,
) -> None:
    """Put the background behind the cloak, frame by frame, and encode.

    The background is the plate, colour-matched as in the live view, or with `fills` the frames
    that ProPainter produced.
    """
    plate_proc = downscale(plate.image, PROC_SIZE)
    unknown = unknown_mask(plate.observed)
    cinematic = Cinematic(CAP_SIZE, np.random.default_rng(0))  # the same render every time
    model = session.chroma_model
    spill = None if model is None else hue_direction(model)
    fill_frames = [] if fills is None else sorted(fills.glob("*.png"), key=lambda p: int(p.stem))
    # A tracker has no guard, so its mask is already the whole cloth.
    cloth_stage = "prob" if session.mode == "anycloth" else "cloth"
    width, height = CAP_SIZE
    size = (width * 2, height) if opts.side_by_side else CAP_SIZE
    transform = IDENTITY
    with contextlib.closing(VideoWriter(output, session.fps, size, OUTPUT_CRF)) as writer:
        for index, (frame, stamp) in enumerate(read_frames(session.video)):
            alpha = _read_alpha(work.mask("alpha", index))
            if fills is None:
                cloth = downscale(_read_alpha(work.mask(cloth_stage, index)), PROC_SIZE)
                visible = visible_background(
                    downscale(alpha, PROC_SIZE), person_map(frame), plate.observed, cloth
                )
                frame_proc = downscale(frame, PROC_SIZE)
                # Live, the fit eases in over the first frames; here it can start settled.
                for _ in range(WARMUP_FITS if index == 0 else 1):
                    transform, _ = fit_to_visible(plate_proc, frame_proc, visible, transform)
                background = apply_color_transform(plate.image, transform)
            else:
                fill = read_image(fill_frames[index], cv2.IMREAD_COLOR)
                background = upscale(fill, CAP_SIZE).astype(np.float32)
            blended = composite(frame, background, alpha)
            if spill is not None:
                blended = despill(blended, alpha, spill)
            if opts.cinematic:
                blended = cinematic.render(blended, background, alpha, unknown, stamp / 1000)
            result = _mirrored(to_u8(blended))
            if opts.side_by_side:
                result = np.hstack([_mirrored(frame), result])
            writer.write(result, stamp)
        writer.finish()


def _read_alpha(path: Path) -> NDArray[np.float32]:
    return read_image(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


def _mirrored(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return np.asarray(cv2.flip(image, 1), dtype=np.uint8)
