"""The compared methods, from the fixed HSV threshold to the offline tracker.

Each takes a clip and yields one alpha per frame at processing size, using the stages the app
itself runs. Light matching, despill and plate upkeep are off: they change the picture, not
the mask.
"""

import functools
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cloak.assets import model_path
from cloak.camera import Frame
from cloak.color.chroma_model import ChromaMaskSource
from cloak.color.hsv_baseline import HsvMaskSource
from cloak.gpu import TRACKER_BACKEND, TRACKER_DEVICE
from cloak.imaging import PROC_SIZE, downscale
from cloak.masksource import FrameContext, MaskSource
from cloak.offline.render import matte_session
from cloak.person.segmenter import PersonSegmenter
from cloak.pipeline import Pipeline, PipelineConfig
from cloak.timing import StageTimer
from eval.clips import Clip, ClipError

Alphas = Generator[NDArray[np.float32]]

MASK_ONLY = PipelineConfig(
    cleanup=False,
    temporal=False,
    refine=False,
    despill=False,
    guard=False,
    photometric=False,
    plate_update=False,
    align=False,
    fade=False,
)
CLEAN = replace(MASK_ONLY, cleanup=True)
GUARDED = replace(CLEAN, guard=True)
SMOOTHED = replace(GUARDED, temporal=True)
FULL = replace(SMOOTHED, refine=True)
TRACKED = replace(MASK_ONLY, temporal=True, refine=True)


@dataclass(frozen=True, slots=True)
class Method:
    run: Callable[[Clip], Alphas]
    uses_colour: bool = False  # expected to fail on a patterned cloth
    uses_gpu: bool = False
    whole_clip: bool = False  # does all its work before the first frame comes out


class _KnownMask:
    """The mask the tracker returned for the prompt itself, fed through the pipeline."""

    def __init__(self, prob: NDArray[np.float32]) -> None:
        self._prob = prob

    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        return self._prob


def hsv_v0(clip: Clip) -> Alphas:
    return _colour(clip, HsvMaskSource(clip.cloth), MASK_ONLY)


def chroma(clip: Clip) -> Alphas:
    return _colour(clip, _chroma_source(clip), MASK_ONLY)


def chroma_clean(clip: Clip) -> Alphas:
    return _colour(clip, _chroma_source(clip), CLEAN)


def chroma_guard(clip: Clip) -> Alphas:
    return _colour(clip, _chroma_source(clip), GUARDED)


def chroma_temporal(clip: Clip) -> Alphas:
    return _colour(clip, _chroma_source(clip), SMOOTHED)


def classical_full(clip: Clip) -> Alphas:
    return _colour(clip, _chroma_source(clip), FULL)


def tracker(clip: Clip) -> Alphas:
    """The live any-cloth mode: one frame at a time, nothing before the prompt."""
    # Imported here because it needs torch, from the gpu extra.
    from cloak.tracker.streaming import StreamingTracker, TrackerMaskSource

    prompt_frame, point = _prompt(clip)
    streaming = StreamingTracker(_predictor(), TRACKER_DEVICE)
    pipeline = _pipeline(clip, TRACKED)
    for index, image in enumerate(clip.frames()):
        if index < prompt_frame:
            yield np.zeros((PROC_SIZE[1], PROC_SIZE[0]), np.float32)
            continue
        if index == prompt_frame:
            prompted = _KnownMask(streaming.prompt(image, point))
            pipeline.set_mask_source(prompted, object_level=True)
        elif index == prompt_frame + 1:
            pipeline.set_mask_source(TrackerMaskSource(streaming), object_level=True)
        yield _alpha(pipeline, image, index)


def tracker_offline(clip: Clip) -> Alphas:
    session = replace(clip.session(), mode="anycloth", prompt=_prompt(clip))
    for alpha in matte_session(session):
        yield downscale(alpha, PROC_SIZE)


METHODS: dict[str, Method] = {
    "hsv_v0": Method(hsv_v0, uses_colour=True),
    "chroma": Method(chroma, uses_colour=True),
    "chroma_clean": Method(chroma_clean, uses_colour=True),
    "chroma_guard": Method(chroma_guard, uses_colour=True),
    "chroma_temporal": Method(chroma_temporal, uses_colour=True),
    "classical_full": Method(classical_full, uses_colour=True),
    "tracker": Method(tracker, uses_gpu=True),
    "tracker_offline": Method(tracker_offline, uses_gpu=True, whole_clip=True),
}


def _colour(clip: Clip, source: MaskSource, cfg: PipelineConfig) -> Alphas:
    pipeline = _pipeline(clip, cfg)
    pipeline.set_mask_source(source)
    for index, image in enumerate(clip.frames()):
        yield _alpha(pipeline, image, index)


def _pipeline(clip: Clip, cfg: PipelineConfig) -> Pipeline:
    pipeline = Pipeline(StageTimer(), cfg)
    pipeline.set_plate(clip.session().plate)
    if cfg.guard:
        pipeline.set_person_segmenter(PersonSegmenter(model_path("selfie_landscape")))
    return pipeline


def _alpha(pipeline: Pipeline, image: NDArray[np.uint8], index: int) -> NDArray[np.float32]:
    layers = pipeline.process(Frame(image, index, index / 30)).layers
    return layers["alpha_refined" if pipeline.config.refine else "alpha"]


def _chroma_source(clip: Clip) -> ChromaMaskSource:
    model = clip.session().chroma_model
    if model is None:
        raise ClipError(f"{clip.id}: the session has no colour model; calibrate before recording")
    return ChromaMaskSource(model)


def _prompt(clip: Clip) -> tuple[int, tuple[int, int]]:
    if clip.prompt is None:
        raise ClipError(f"{clip.id}: no prompt in clips.json; run eval.label_tool on it first")
    return clip.prompt


@functools.cache
def _predictor() -> Any:
    from cloak.tracker.backends import load_backend

    return load_backend(TRACKER_BACKEND, TRACKER_DEVICE)
