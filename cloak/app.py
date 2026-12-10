import argparse
import enum
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.assets import model_path
from cloak.camera import Camera, CameraOpenError, CameraStatus, Frame
from cloak.color.advisor import ColorAdvice, model_background_leak, rank_cloth_colors
from cloak.color.calibration import CALIBRATION_BOX, CalibrationError, CalibrationSession, Rect
from cloak.color.chroma_model import (
    MIN_CHROMA,
    ChromaMaskSource,
    ChromaModel,
    load_model,
    save_model,
)
from cloak.color.hsv_baseline import HSV_PRESETS, HsvMaskSource
from cloak.imaging import CAP_SIZE, PROC_SIZE
from cloak.person.segmenter import PersonModelError, PersonSegmenter
from cloak.pipeline import FrameResult, Pipeline
from cloak.plate.median import MedianPlateBuilder
from cloak.plate.progressive import ProgressivePlateBuilder
from cloak.record import ClipRecorder, RecordingError, save_still
from cloak.timing import StageTimer
from cloak.ui.debug_grid import compose_debug_grid
from cloak.ui.overlay import (
    TOAST_DURATION_S,
    draw_advisor,
    draw_box,
    draw_countdown,
    draw_hud,
    draw_progress,
    draw_prompt,
    draw_recording,
    draw_toast,
)

log = logging.getLogger(__name__)

WINDOW = "Invisibility Cloak"
KEY_ESC = 27
KEY_SPACE = 32
NO_KEY = -1
COUNTDOWN_S = 3.0
DEFAULT_PRESET = "green"
MODEL_PATH = Path.home() / ".cache" / "invisibility-cloak" / "last_model.json"
K_SCALE_STEP = 0.25
K_SCALE_RANGE = (1.0, 4.0)
LEAK_WARNING_FRACTION = 0.005
RECORDINGS_DIR = Path("recordings")
RECORD_FPS = 30
PROGRESSIVE_DONE = 0.97
PROGRESSIVE_MIN = 0.80  # enough for Space to finish early
PLATE_PERSON_LIMIT = 0.05  # share of a stepped-out plate that may look like a person
LIVE_HINT = "1-8: stages  C: cinematic  D: debug  V: record  S: still  R: cloth  P: background"
STAGE_KEYS = {
    ord("1"): "cleanup",
    ord("2"): "temporal",
    ord("3"): "refine",
    ord("4"): "despill",
    ord("5"): "guard",
    ord("6"): "photometric",
    ord("7"): "plate_update",
    ord("8"): "align",
    ord("c"): "cinematic",
    ord("C"): "cinematic",
}
NO_GUARD_MESSAGE = "person guard unavailable"
ADVISOR_PROMPT = "Pick a cloth in a 'good' colour. Space: calibrate"
CALIBRATION_PROMPT = "Hold the cloth so it fills the box"
SETUP_PROMPT = ["Camera ready. Space: capture the background", "H: HUD   Q: quit"]
WAITING_PROMPT = ["Waiting for the camera. Is another app using it?", "Q: quit"]
CHOICE_PROMPT = ["1: step out (recommended)   2: stay in frame and move around"]
PROGRESSIVE_PROMPT = "Move slowly around the room. Space to finish early (needs 80%)"
CAMERA_MOVED_MESSAGE = "Camera moved — press P to recapture the background"


class AppState(enum.Enum):
    CAMERA_SETUP = enum.auto()
    PLATE_CHOICE = enum.auto()
    PLATE_STEP_OUT = enum.auto()
    PLATE_PROGRESSIVE = enum.auto()
    ADVISOR = enum.auto()
    CALIBRATING = enum.auto()
    LIVE = enum.auto()


@dataclass(slots=True)
class AppContext:
    status: CameraStatus
    timer: StageTimer
    pipeline: Pipeline
    frame: Frame
    view: NDArray[np.uint8]  # mirrored image the current state draws on
    preset: str = DEFAULT_PRESET
    builder: MedianPlateBuilder = field(default_factory=MedianPlateBuilder)
    progressive: ProgressivePlateBuilder | None = None  # only while capturing, it is large
    debug: bool = False  # LIVE shows the layer grid instead of the output
    recorder: ClipRecorder | None = None
    camera_lost: bool = False
    started: float = field(default_factory=time.perf_counter)
    countdown_started: float = 0.0
    advice: list[ColorAdvice] = field(default_factory=list[ColorAdvice])
    calibration: CalibrationSession = field(default_factory=CalibrationSession)
    model: ChromaModel | None = None  # set before LIVE is entered
    baseline: bool = False  # LIVE shows the HSV v0 mask instead of the calibrated one
    stats: dict[str, float] = field(default_factory=dict[str, float])  # of the last LIVE frame
    toast: str = ""
    toast_started: float = 0.0

    def show_toast(self, text: str) -> None:
        self.toast = text
        self.toast_started = time.perf_counter()


def run_live(args: argparse.Namespace) -> int:
    camera = Camera()
    try:
        status = camera.open(args.camera)
        log.debug("camera status: %s", status)
        _run_window(camera, status)
    except CameraOpenError as error:
        log.error("%s", error)
        return 2
    finally:
        camera.close()
        cv2.destroyAllWindows()
    return 0


def _run_window(camera: Camera, status: CameraStatus) -> None:
    width, height = CAP_SIZE
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, width, height)
    # A camera held by another app can open yet never deliver a frame; the window still needs
    # content so that it explains itself and can be closed.
    waiting = np.zeros((height, width, 3), dtype=np.uint8)
    draw_prompt(waiting, WAITING_PROMPT)
    cv2.imshow(WINDOW, waiting)
    timer = StageTimer()
    pipeline = Pipeline(timer)
    segmenter = _load_person_segmenter()
    pipeline.set_person_segmenter(segmenter)
    try:
        _run_loop(camera, status, timer, pipeline)
    finally:
        if segmenter is not None:
            segmenter.close()


def _load_person_segmenter() -> PersonSegmenter | None:
    try:
        return PersonSegmenter(model_path("selfie_landscape"))
    except (OSError, PersonModelError) as error:
        log.warning("%s: %s", NO_GUARD_MESSAGE, error)
        return None


def _run_loop(camera: Camera, status: CameraStatus, timer: StageTimer, pipeline: Pipeline) -> None:
    ctx: AppContext | None = None
    state = AppState.CAMERA_SETUP
    show_hud = True
    pending_key = NO_KEY

    try:
        while True:
            with timer.stage("capture"):
                frame = camera.read_latest()
            if frame is not None:
                if ctx is None:
                    ctx = AppContext(status, timer, pipeline, frame, frame.image)
                    if not pipeline.has_person_segmenter:
                        ctx.show_toast(NO_GUARD_MESSAGE)
                ctx.frame = frame
                ctx.stats = {}
                state = STATE_HANDLERS[state](ctx, pending_key)
                pending_key = NO_KEY
                with timer.stage("display"):
                    if ctx.recorder is not None:
                        draw_recording(ctx.view, ctx.recorder.elapsed_s)
                    if show_hud:
                        draw_hud(ctx.view, timer, status, ctx.stats)
                    if ctx.toast:
                        draw_toast(ctx.view, ctx.toast, time.perf_counter() - ctx.toast_started)
                    cv2.imshow(WINDOW, ctx.view)
                timer.frame_done()

            key = cv2.waitKey(1)
            if key != NO_KEY:
                key &= 0xFF
            if key in (ord("q"), ord("Q"), KEY_ESC):
                return
            if key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key != NO_KEY:
                # Held until a frame arrives, so a press between frames is not lost.
                pending_key = key
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        if ctx is not None:
            _stop_recording(ctx)


def _camera_setup(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    draw_prompt(ctx.view, SETUP_PROMPT)
    _draw_startup_notes(ctx.view, ctx.status.notes, time.perf_counter() - ctx.started)
    if key == KEY_SPACE:
        return _start_plate_choice(ctx)
    return AppState.CAMERA_SETUP


def _plate_choice(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    if key == ord("1"):
        return _start_plate_capture(ctx)
    if key == ord("2"):
        # Without a person map there is no telling the user from the room.
        if ctx.pipeline.has_person_segmenter:
            ctx.progressive = ProgressivePlateBuilder()
            ctx.toast = ""
            return AppState.PLATE_PROGRESSIVE
        ctx.show_toast(f"{NO_GUARD_MESSAGE} - step out instead")
    draw_prompt(ctx.view, CHOICE_PROMPT)
    return AppState.PLATE_CHOICE


def _plate_progressive(ctx: AppContext, key: int) -> AppState:
    assert ctx.progressive is not None
    ctx.view = _mirrored(ctx.frame.image)
    if key in (ord("p"), ord("P")):
        ctx.progressive = None
        return _start_plate_choice(ctx)
    person = ctx.pipeline.segment_person(ctx.frame.image)
    assert person is not None  # PLATE_CHOICE only leads here with a segmenter
    ctx.progressive.add(ctx.frame.image, person, ctx.frame.t)
    coverage = ctx.progressive.coverage()
    draw_progress(ctx.view, PROGRESSIVE_PROMPT, coverage)
    if coverage < PROGRESSIVE_DONE and not (key == KEY_SPACE and coverage >= PROGRESSIVE_MIN):
        return AppState.PLATE_PROGRESSIVE
    log.debug("progressive plate: coverage %.2f", coverage)
    ctx.pipeline.set_plate(ctx.progressive.build())
    ctx.progressive = None
    return _start_advisor(ctx)


def _plate_step_out(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    remaining = COUNTDOWN_S - (time.perf_counter() - ctx.countdown_started)
    if remaining > 0:
        draw_countdown(ctx.view, "Step out of frame", int(np.ceil(remaining)))
        return AppState.PLATE_STEP_OUT

    ctx.builder.add(ctx.frame.image)
    draw_progress(ctx.view, "Capturing background", ctx.builder.progress)
    if not ctx.builder.done:
        return AppState.PLATE_STEP_OUT
    ctx.pipeline.set_plate(ctx.builder.build())
    state = _start_advisor(ctx)
    if ctx.pipeline.plate_person_fraction() > PLATE_PERSON_LIMIT:
        ctx.show_toast("Someone was in frame — press P to retry")
    return state


def _advisor(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    if key == KEY_SPACE:
        return _start_calibration(ctx)
    if key in (ord("p"), ord("P")):
        return _start_plate_choice(ctx)
    saved = MODEL_PATH.is_file()
    if saved and key in (ord("l"), ord("L")):
        try:
            model = load_model(MODEL_PATH)
        except (ValueError, KeyError) as error:
            log.warning("could not read %s: %s", MODEL_PATH, error)
            ctx.show_toast("The saved cloth could not be read - calibrate again")
        else:
            ctx.show_toast(LIVE_HINT)
            return _start_live(ctx, model)
    draw_advisor(ctx.view, ctx.advice)
    draw_prompt(ctx.view, [ADVISOR_PROMPT, "L: load last cloth"] if saved else [ADVISOR_PROMPT])
    return AppState.ADVISOR


def _calibrating(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    # Sampling waits for the countdown: whoever pressed Space still has to get the cloth in place.
    remaining = COUNTDOWN_S - (time.perf_counter() - ctx.countdown_started)
    if remaining > 0:
        draw_box(ctx.view, _on_display(CALIBRATION_BOX), 0.0)
        draw_prompt(ctx.view, [CALIBRATION_PROMPT, f"Starting in {int(np.ceil(remaining))}"])
        return AppState.CALIBRATING

    ctx.calibration.add(ctx.pipeline.prepare(ctx.frame), ctx.frame.t)
    draw_box(ctx.view, _on_display(CALIBRATION_BOX), ctx.calibration.progress)
    draw_prompt(ctx.view, [CALIBRATION_PROMPT])
    if not ctx.calibration.done:
        return AppState.CALIBRATING
    try:
        model = ctx.calibration.finish()
    except CalibrationError as error:
        log.debug("calibration rejected: %s", error)
        ctx.show_toast("Not enough cloth in the box — try again")
        return _start_calibration(ctx)

    means = ", ".join(f"({a:.1f}, {b:.1f})" for a, b in model.means)
    log.info("fitted K=%d, a*b* means: %s", len(model.means), means)
    save_model(model, MODEL_PATH)
    leak = model_background_leak(model, ctx.pipeline.plate_proc, ctx.pipeline.plate_person_free())
    log.debug("background leak: %.4f", leak)
    if leak > LEAK_WARNING_FRACTION:
        ctx.show_toast("This colour also appears in your background — expect leaks")
    else:
        ctx.show_toast(LIVE_HINT)
    return _start_live(ctx, model)


def _live(ctx: AppContext, key: int) -> AppState:
    assert ctx.model is not None
    if key in (ord("p"), ord("P")):
        ctx.view = _mirrored(ctx.frame.image)
        state = _start_plate_choice(ctx)
        _stop_recording(ctx)  # after the transition, which clears the toast
        return state
    if key in (ord("r"), ord("R")):
        ctx.view = _mirrored(ctx.frame.image)
        state = _start_advisor(ctx)
        _stop_recording(ctx)
        return state
    if key in (ord("d"), ord("D")):
        ctx.debug = not ctx.debug
    if key in (ord("b"), ord("B")):
        ctx.baseline = not ctx.baseline
        _apply_mask_source(ctx)
        ctx.show_toast("Baseline: HSV v0" if ctx.baseline else "Calibrated colour model")
    if key in (ord("k"), ord("K")) and ctx.baseline:
        names = list(HSV_PRESETS)
        ctx.preset = names[(names.index(ctx.preset) + 1) % len(names)]
        _apply_mask_source(ctx)
        ctx.show_toast(f"Cloak colour: {ctx.preset}")
    if key in (ord("["), ord("]")):
        step = K_SCALE_STEP if key == ord("]") else -K_SCALE_STEP
        low, high = K_SCALE_RANGE
        k_scale = min(max(ctx.model.k_scale + step, low), high)
        ctx.model = replace(ctx.model, k_scale=k_scale)
        _apply_mask_source(ctx)
        ctx.show_toast(f"Colour tolerance: {k_scale:.2f}")
    if key in STAGE_KEYS:
        _toggle_stage(ctx, STAGE_KEYS[key])
    result = ctx.pipeline.process(ctx.frame)
    ctx.stats = result.stats
    clean = _mirrored(result.output_bgr)
    if key in (ord("s"), ord("S")):
        _save_still(ctx, clean)
    if key in (ord("v"), ord("V")):
        if ctx.recorder is None:
            _start_recording(ctx)
        else:
            _stop_recording(ctx)
    if ctx.recorder is not None:
        ctx.recorder.push(clean)
    lost = result.stats["camera_lost"] > 0
    if lost and not ctx.camera_lost:
        ctx.show_toast(CAMERA_MOVED_MESSAGE)
    ctx.camera_lost = lost
    # A copy, because the HUD is drawn onto the view while the recorder still holds `clean`.
    ctx.view = _debug_view(result) if ctx.debug else clean.copy()
    return AppState.LIVE


STATE_HANDLERS: dict[AppState, Callable[[AppContext, int], AppState]] = {
    AppState.CAMERA_SETUP: _camera_setup,
    AppState.PLATE_CHOICE: _plate_choice,
    AppState.PLATE_STEP_OUT: _plate_step_out,
    AppState.PLATE_PROGRESSIVE: _plate_progressive,
    AppState.ADVISOR: _advisor,
    AppState.CALIBRATING: _calibrating,
    AppState.LIVE: _live,
}


def _toggle_stage(ctx: AppContext, stage: str) -> None:
    if stage == "guard" and not ctx.pipeline.has_person_segmenter:
        ctx.show_toast(NO_GUARD_MESSAGE)
        return
    enabled = not getattr(ctx.pipeline.config, stage)
    ctx.pipeline.set_config(replace(ctx.pipeline.config, **{stage: enabled}))
    name = stage.replace("_", " ").capitalize()
    ctx.show_toast(f"{name}: {'on' if enabled else 'off'}")


def _save_still(ctx: AppContext, image: NDArray[np.uint8]) -> None:
    try:
        path = save_still(image, RECORDINGS_DIR)
    except OSError as error:
        log.warning("could not save the still: %s", error)
        ctx.show_toast("Could not save the still")
    else:
        ctx.show_toast(f"Saved {path}")


def _start_recording(ctx: AppContext) -> None:
    recorder = ClipRecorder()
    path = RECORDINGS_DIR / f"clip-{datetime.now():%Y%m%d-%H%M%S}.mp4"
    try:
        recorder.start(path, RECORD_FPS, CAP_SIZE)
    except (OSError, RecordingError) as error:
        log.warning("could not start recording: %s", error)
        ctx.show_toast("Could not start recording")
        return
    log.info("recording %s with %s", path, recorder.codec)
    ctx.recorder = recorder


def _stop_recording(ctx: AppContext) -> None:
    if ctx.recorder is None:
        return
    recorder, ctx.recorder = ctx.recorder, None
    try:
        path = recorder.stop()
    except RecordingError as error:
        log.warning("%s", error)
        ctx.show_toast("Recording failed")
        return
    log.info("saved %s, %d frames dropped", path, recorder.dropped)
    ctx.show_toast(f"Saved {path}")


def _debug_view(result: FrameResult) -> NDArray[np.uint8]:
    layers = {**result.layers, "output": result.output_bgr}
    mirrored = {name: np.asarray(cv2.flip(layer, 1)) for name, layer in layers.items()}
    return compose_debug_grid(mirrored, CAP_SIZE)


def _start_plate_choice(ctx: AppContext) -> AppState:
    ctx.toast = ""
    return AppState.PLATE_CHOICE


def _start_plate_capture(ctx: AppContext) -> AppState:
    ctx.builder = MedianPlateBuilder()
    ctx.countdown_started = time.perf_counter()
    ctx.toast = ""
    return AppState.PLATE_STEP_OUT


def _start_advisor(ctx: AppContext) -> AppState:
    ctx.advice = rank_cloth_colors(ctx.pipeline.plate_proc, ctx.pipeline.plate_person_free())
    log.debug("advisor: %s", ", ".join(f"{a.name} {a.score:.0%}" for a in ctx.advice))
    ctx.toast = ""
    return AppState.ADVISOR


def _start_calibration(ctx: AppContext) -> AppState:
    ctx.calibration = CalibrationSession()
    ctx.countdown_started = time.perf_counter()
    return AppState.CALIBRATING


def _start_live(ctx: AppContext, model: ChromaModel) -> AppState:
    ctx.model = model
    ctx.baseline = False
    ctx.pipeline.reset()
    _apply_mask_source(ctx)
    return AppState.LIVE


def _apply_mask_source(ctx: AppContext) -> None:
    assert ctx.model is not None
    source = HsvMaskSource(ctx.preset) if ctx.baseline else ChromaMaskSource(ctx.model)
    ctx.pipeline.set_mask_source(source)
    # The baseline has no fitted hue, so it runs without despill.
    ctx.pipeline.set_despill_direction(None if ctx.baseline else _hue_direction(ctx.model))


def _hue_direction(model: ChromaModel) -> NDArray[np.float64] | None:
    """Unit a*b* vector toward the cloth's dominant colour; None for a colourless cloth."""
    mean: NDArray[np.float64] = model.means[int(np.argmax(model.weights))]
    chroma = float(np.hypot(mean[0], mean[1]))
    return mean / chroma if chroma >= MIN_CHROMA else None


def _on_display(rect: Rect) -> Rect:
    """Map a processing-space rectangle onto the mirrored capture-size preview."""
    scale = CAP_SIZE[0] // PROC_SIZE[0]
    mirrored_x = PROC_SIZE[0] - rect.x - rect.w
    return Rect(mirrored_x * scale, rect.y * scale, rect.w * scale, rect.h * scale)


def _mirrored(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    # Processing stays in camera coordinates; only the preview is mirrored.
    return np.asarray(cv2.flip(image, 1), dtype=np.uint8)


def _draw_startup_notes(img: NDArray[np.uint8], notes: list[str], elapsed_s: float) -> None:
    current = int(elapsed_s // TOAST_DURATION_S)
    if current < len(notes):
        draw_toast(img, notes[current], elapsed_s - current * TOAST_DURATION_S)
