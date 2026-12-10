import argparse
import enum
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.assets import model_path
from cloak.camera import Camera, CameraOpenError, CameraStatus, Frame
from cloak.color.advisor import ColorAdvice, model_background_leak, rank_cloth_colors
from cloak.color.calibration import CALIBRATION_BOX, CalibrationError, CalibrationSession, Rect
from cloak.color.chroma_model import (
    ChromaMaskSource,
    ChromaModel,
    hue_direction,
    load_model,
    model_to_json,
    save_model,
)
from cloak.color.hsv_baseline import HSV_PRESETS, HsvMaskSource
from cloak.gpu import TRACKER_BACKEND, TRACKER_DEVICE, gpu_memory_mb, probe_gpu
from cloak.imaging import CAP_SIZE, PROC_SIZE
from cloak.masksource import MaskSource
from cloak.offline.session import RawSessionWriter
from cloak.person.segmenter import PersonModelError, PersonSegmenter
from cloak.pipeline import PRESENT_AREA, FrameResult, Pipeline
from cloak.plate.median import MedianPlateBuilder
from cloak.plate.progressive import ProgressivePlateBuilder
from cloak.power import disable_power_throttling
from cloak.record import ClipRecorder, RecordingError, save_still
from cloak.timing import StageTimer
from cloak.ui.debug_grid import compose_debug_grid
from cloak.ui.overlay import (
    TOAST_DURATION_S,
    draw_advisor,
    draw_box,
    draw_countdown,
    draw_hud,
    draw_mode_select,
    draw_progress,
    draw_prompt,
    draw_recording,
    draw_toast,
)

# At run time the tracker is imported only when picked: it needs torch, from the gpu extra.
if TYPE_CHECKING:
    from cloak.tracker.streaming import StreamingTracker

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
LIVE_HINT = "1-8: stages  C: cinema  D: debug  V: record  O: raw  S: still  R: cloth  M: mode"
TRACKING_HINT = "Click: re-pick  Y: colour assist  C: cinema  V: record  O: raw  S: still  M: mode"
UNUSED_WHEN_TRACKING = ("cleanup", "guard")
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
LOADING_PROMPT = ["Loading model..."]
LOAD_FAILED_MESSAGE = "Could not load the model - see the console"
SAVE_FAILED_MESSAGE = "Could not save the cloth colour - L will not work next time"
TRACKER_FAILED_MESSAGE = "GPU error - any-cloth stopped"
CLICK_PROMPT = ["Click the cloak", "M: change mode"]
CLOAK_LOST_MESSAGE = "Cloak lost — click it again"
NEEDS_CALIBRATION_MESSAGE = "Colour assist needs a calibrated cloth: M, then 1"


class AppState(enum.Enum):
    CAMERA_SETUP = enum.auto()
    PLATE_CHOICE = enum.auto()
    PLATE_STEP_OUT = enum.auto()
    PLATE_PROGRESSIVE = enum.auto()
    MODE_SELECT = enum.auto()
    ADVISOR = enum.auto()
    CALIBRATING = enum.auto()
    AWAIT_CLICK = enum.auto()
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
    raw: RawSessionWriter | None = None  # unprocessed frames, for `cloak render`
    camera_lost: bool = False
    started: float = field(default_factory=time.perf_counter)
    countdown_started: float = 0.0
    advice: list[ColorAdvice] = field(default_factory=list[ColorAdvice])
    calibration: CalibrationSession = field(default_factory=CalibrationSession)
    model: ChromaModel | None = None  # set once a cloth is calibrated or loaded
    baseline: bool = False  # LIVE shows the HSV v0 mask instead of the calibrated one
    tracker: "StreamingTracker | None" = None  # loaded the first time it is picked
    tracking: bool = False  # LIVE follows a clicked cloth instead of matching a colour
    hybrid: bool = False  # while tracking, the colour model trims the mask
    cloak_lost: bool = False
    click: tuple[int, int] | None = None  # left click since the last frame, in view pixels
    verbose: bool = False
    stats: dict[str, float] = field(default_factory=dict[str, float])  # of the last LIVE frame
    toast: str = ""
    toast_started: float = 0.0

    def show_toast(self, text: str) -> None:
        self.toast = text
        self.toast_started = time.perf_counter()


def run_live(args: argparse.Namespace) -> int:
    disable_power_throttling()
    camera = Camera()
    try:
        status = camera.open(args.camera)
        log.debug("camera status: %s", status)
        _run_window(camera, status, args.verbose)
    except CameraOpenError as error:
        log.error("%s", error)
        return 2
    finally:
        camera.close()
        cv2.destroyAllWindows()
    return 0


def _run_window(camera: Camera, status: CameraStatus, verbose: bool) -> None:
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
        _run_loop(camera, status, timer, pipeline, verbose)
    finally:
        if segmenter is not None:
            segmenter.close()


def _load_person_segmenter() -> PersonSegmenter | None:
    try:
        return PersonSegmenter(model_path("selfie_landscape"))
    except (OSError, PersonModelError) as error:
        log.warning("%s: %s", NO_GUARD_MESSAGE, error)
        return None


def _run_loop(
    camera: Camera, status: CameraStatus, timer: StageTimer, pipeline: Pipeline, verbose: bool
) -> None:
    ctx: AppContext | None = None
    state = AppState.CAMERA_SETUP
    show_hud = True
    pending_key = NO_KEY
    clicks: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.setMouseCallback(WINDOW, on_mouse)

    try:
        while True:
            with timer.stage("capture"):
                frame = camera.read_latest()
            if frame is not None:
                if ctx is None:
                    ctx = AppContext(status, timer, pipeline, frame, frame.image, verbose=verbose)
                    if not pipeline.has_person_segmenter:
                        ctx.show_toast(NO_GUARD_MESSAGE)
                ctx.frame = frame
                ctx.stats = {}
                ctx.click = clicks[-1] if clicks else None
                clicks.clear()
                state = STATE_HANDLERS[state](ctx, pending_key)
                pending_key = NO_KEY
                with timer.stage("display"):
                    if ctx.raw is not None:
                        draw_recording(ctx.view, ctx.raw.elapsed_s, "REC RAW")
                    elif ctx.recorder is not None:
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
            _stop_raw_session(ctx)
            if ctx.tracker is not None:
                ctx.tracker.reset()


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
    return _start_mode_select(ctx)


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
    state = _start_mode_select(ctx)
    if ctx.pipeline.plate_person_fraction() > PLATE_PERSON_LIMIT:
        ctx.show_toast("Someone was in frame — press P to retry")
    return state


def _mode_select(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    gpu = probe_gpu()
    if key == ord("1"):
        return _start_advisor(ctx)
    if key == ord("2"):
        if gpu.available:
            return _start_any_cloth(ctx)
        ctx.show_toast(gpu.reason)
    if key in (ord("p"), ord("P")):
        return _start_plate_choice(ctx)
    draw_mode_select(ctx.view, gpu.reason)
    return AppState.MODE_SELECT


def _await_click(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    if key in (ord("m"), ord("M")):
        return _start_mode_select(ctx)
    if key in (ord("p"), ord("P")):
        return _start_plate_choice(ctx)
    if ctx.click is not None:
        try:
            _prompt_tracker(ctx, ctx.click)
        except RuntimeError as error:
            return _tracker_failed(ctx, error)
        ctx.show_toast(TRACKING_HINT)
        return AppState.LIVE
    draw_prompt(ctx.view, CLICK_PROMPT)
    return AppState.AWAIT_CLICK


def _advisor(ctx: AppContext, key: int) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    if key == KEY_SPACE:
        return _start_calibration(ctx)
    if key in (ord("p"), ord("P")):
        return _start_plate_choice(ctx)
    if key in (ord("m"), ord("M")):
        return _start_mode_select(ctx)
    saved = MODEL_PATH.is_file()
    if saved and key in (ord("l"), ord("L")):
        try:
            model = load_model(MODEL_PATH)
        except (OSError, ValueError, KeyError) as error:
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
    try:
        save_model(model, MODEL_PATH)
    except OSError as error:
        log.warning("could not save %s: %s", MODEL_PATH, error)
        saved = False
    else:
        saved = True
    leak = model_background_leak(model, ctx.pipeline.plate_proc, ctx.pipeline.plate_person_free())
    log.debug("background leak: %.4f", leak)
    if leak > LEAK_WARNING_FRACTION:
        ctx.show_toast("This colour also appears in your background — expect leaks")
    elif not saved:
        ctx.show_toast(SAVE_FAILED_MESSAGE)
    else:
        ctx.show_toast(LIVE_HINT)
    return _start_live(ctx, model)


def _live(ctx: AppContext, key: int) -> AppState:
    if key in (ord("p"), ord("P")):
        return _leave_live(ctx, _start_plate_choice)
    if key in (ord("m"), ord("M")):
        return _leave_live(ctx, _start_mode_select)
    if key in (ord("r"), ord("R")):
        return _leave_live(ctx, _start_await_click if ctx.tracking else _start_advisor)
    if key in (ord("d"), ord("D")):
        ctx.debug = not ctx.debug
    if ctx.tracking:
        try:
            _tracking_input(ctx, key)
        except RuntimeError as error:
            return _tracker_failed(ctx, error)
    else:
        _colour_input(ctx, key)
    if key in STAGE_KEYS:
        _toggle_stage(ctx, STAGE_KEYS[key])
    try:
        result = ctx.pipeline.process(ctx.frame)
    except RuntimeError as error:
        if not ctx.tracking:
            raise
        return _tracker_failed(ctx, error)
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
    if key in (ord("o"), ord("O")):
        if ctx.raw is None:
            _start_raw_session(ctx)
        else:
            _stop_raw_session(ctx)
    if ctx.raw is not None:
        _push_raw_frame(ctx, ctx.raw, result)
    dropped = (0 if ctx.recorder is None else ctx.recorder.dropped) + (
        0 if ctx.raw is None else ctx.raw.dropped
    )
    if dropped > 0:
        ctx.stats["dropped"] = float(dropped)
    lost = result.stats["camera_lost"] > 0
    if lost and not ctx.camera_lost:
        ctx.show_toast(CAMERA_MOVED_MESSAGE)
    ctx.camera_lost = lost
    if ctx.tracking:
        assert ctx.tracker is not None
        if ctx.tracker.lost and not ctx.cloak_lost:
            ctx.show_toast(CLOAK_LOST_MESSAGE)
        ctx.cloak_lost = ctx.tracker.lost
        if ctx.verbose:
            ctx.stats["gpu_mb"] = gpu_memory_mb()
    # A copy, because the HUD is drawn onto the view while the recorder still holds `clean`.
    ctx.view = _debug_view(result) if ctx.debug else clean.copy()
    return AppState.LIVE


def _leave_live(ctx: AppContext, enter: Callable[[AppContext], AppState]) -> AppState:
    ctx.view = _mirrored(ctx.frame.image)
    if ctx.tracking:
        assert ctx.tracker is not None
        ctx.tracker.reset()
        ctx.tracking = False
    state = enter(ctx)
    # After the transition, which clears the toast.
    _stop_recording(ctx)
    _stop_raw_session(ctx)
    return state


def _tracker_failed(ctx: AppContext, error: RuntimeError) -> AppState:
    """The tracker ran out of GPU memory (torch.OutOfMemoryError is a RuntimeError) or similar."""
    log.warning("the tracker failed: %s", error)
    if ctx.tracker is not None:
        ctx.tracker.reset()
    state = _leave_live(ctx, _start_mode_select)
    ctx.show_toast(TRACKER_FAILED_MESSAGE)
    return state


def _tracking_input(ctx: AppContext, key: int) -> None:
    # The debug grid shows the frame several times over, so a click on it points nowhere.
    if ctx.click is not None and not ctx.debug:
        _prompt_tracker(ctx, ctx.click)
    if key in (ord("y"), ord("Y")):
        if ctx.model is None:
            ctx.show_toast(NEEDS_CALIBRATION_MESSAGE)
            return
        ctx.hybrid = not ctx.hybrid
        _apply_mask_source(ctx)
        ctx.show_toast(f"Colour assist: {'on' if ctx.hybrid else 'off'}")


def _colour_input(ctx: AppContext, key: int) -> None:
    assert ctx.model is not None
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


STATE_HANDLERS: dict[AppState, Callable[[AppContext, int], AppState]] = {
    AppState.CAMERA_SETUP: _camera_setup,
    AppState.PLATE_CHOICE: _plate_choice,
    AppState.PLATE_STEP_OUT: _plate_step_out,
    AppState.PLATE_PROGRESSIVE: _plate_progressive,
    AppState.MODE_SELECT: _mode_select,
    AppState.ADVISOR: _advisor,
    AppState.CALIBRATING: _calibrating,
    AppState.AWAIT_CLICK: _await_click,
    AppState.LIVE: _live,
}


def _toggle_stage(ctx: AppContext, stage: str) -> None:
    if ctx.tracking and stage in UNUSED_WHEN_TRACKING:
        ctx.show_toast(f"{stage.capitalize()} is not used in any-cloth mode")
        return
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


def _start_raw_session(ctx: AppContext) -> None:
    raw = RawSessionWriter()
    directory = RECORDINGS_DIR / f"session-{datetime.now():%Y%m%d-%H%M%S}"
    meta = {
        "mode": "anycloth" if ctx.tracking else "classic",
        "chroma_model": None if ctx.model is None else model_to_json(ctx.model),
        "camera": asdict(ctx.status),
        "guard": ctx.pipeline.config.guard,
    }
    try:
        raw.start(directory, ctx.pipeline.plate_snapshot(), meta)
    except (OSError, RecordingError) as error:
        log.warning("could not start the raw session: %s", error)
        ctx.show_toast("Could not start recording")
        return
    log.info("recording raw session %s", directory)
    ctx.raw = raw


def _push_raw_frame(ctx: AppContext, raw: RawSessionWriter, result: FrameResult) -> None:
    # The click that started the tracking is stale by now: the cloak has moved since. The
    # prompt is a point on it in the first recorded frame where it can be seen.
    if raw.needs_prompt and not ctx.cloak_lost:
        point = _point_on_cloak(result.layers["alpha"])
        if point is not None:
            raw.set_prompt(point)
    raw.push(ctx.frame.image)


def _stop_raw_session(ctx: AppContext) -> None:
    if ctx.raw is None:
        return
    raw, ctx.raw = ctx.raw, None
    try:
        directory = raw.stop()
    except (OSError, RecordingError) as error:
        log.warning("%s", error)
        ctx.show_toast("Recording failed")
        return
    log.info("saved %s, %d frames dropped", directory, raw.dropped)
    log.info("render it with: uv run cloak render %s", directory)
    ctx.show_toast(f"Saved {directory}")


def _point_on_cloak(alpha_proc: NDArray[np.float32]) -> tuple[int, int] | None:
    """The capture-size pixel deepest inside the mask, or None when there is hardly a mask."""
    inside = (alpha_proc > 0.5).astype(np.uint8)
    if np.count_nonzero(inside) < PRESENT_AREA * inside.size:
        return None
    depth = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    _, _, _, (x, y) = cv2.minMaxLoc(depth)
    scale = CAP_SIZE[0] // PROC_SIZE[0]
    return int(x) * scale, int(y) * scale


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


def _start_mode_select(ctx: AppContext) -> AppState:
    ctx.toast = ""
    return AppState.MODE_SELECT


def _start_any_cloth(ctx: AppContext) -> AppState:
    if ctx.tracker is None:
        # Loading blocks for several seconds, longer on the first run, which downloads the model.
        draw_prompt(ctx.view, LOADING_PROMPT)
        cv2.imshow(WINDOW, ctx.view)
        cv2.waitKey(1)
        try:
            ctx.tracker = _load_tracker()
        except (ImportError, OSError, RuntimeError) as error:
            log.warning("could not load the tracker: %s", error)
            ctx.show_toast(LOAD_FAILED_MESSAGE)
            return AppState.MODE_SELECT
    return _start_await_click(ctx)


def _load_tracker() -> "StreamingTracker":
    from cloak.tracker.backends import load_backend
    from cloak.tracker.streaming import StreamingTracker

    return StreamingTracker(load_backend(TRACKER_BACKEND, TRACKER_DEVICE), TRACKER_DEVICE)


def _start_await_click(ctx: AppContext) -> AppState:
    ctx.toast = ""
    return AppState.AWAIT_CLICK


def _prompt_tracker(ctx: AppContext, click: tuple[int, int]) -> None:
    assert ctx.tracker is not None
    ctx.tracker.prompt(ctx.frame.image, _on_capture(click, ctx.view.shape, ctx.frame.image.shape))
    ctx.tracking = True
    ctx.cloak_lost = False
    ctx.pipeline.reset()
    _apply_mask_source(ctx)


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
    if ctx.tracking:
        _apply_tracker_source(ctx)
        return
    assert ctx.model is not None
    source = HsvMaskSource(ctx.preset) if ctx.baseline else ChromaMaskSource(ctx.model)
    ctx.pipeline.set_mask_source(source)
    # The baseline has no fitted hue, so it runs without despill.
    ctx.pipeline.set_despill_direction(None if ctx.baseline else hue_direction(ctx.model))


def _apply_tracker_source(ctx: AppContext) -> None:
    from cloak.tracker.streaming import HybridMaskSource, TrackerMaskSource

    assert ctx.tracker is not None
    source: MaskSource = TrackerMaskSource(ctx.tracker)
    if ctx.hybrid:
        assert ctx.model is not None
        source = HybridMaskSource(source, ChromaMaskSource(ctx.model))
    ctx.pipeline.set_mask_source(source, object_level=True)
    # Despill needs to know the cloth's colour, which only a calibration can tell.
    ctx.pipeline.set_despill_direction(None if ctx.model is None else hue_direction(ctx.model))


def _on_display(rect: Rect) -> Rect:
    """Map a processing-space rectangle onto the mirrored capture-size preview."""
    scale = CAP_SIZE[0] // PROC_SIZE[0]
    mirrored_x = PROC_SIZE[0] - rect.x - rect.w
    return Rect(mirrored_x * scale, rect.y * scale, rect.w * scale, rect.h * scale)


def _on_capture(
    click: tuple[int, int], view_shape: tuple[int, ...], frame_shape: tuple[int, ...]
) -> tuple[int, int]:
    """Map a click on the mirrored preview to unmirrored camera pixels."""
    view_h, view_w = view_shape[:2]
    height, width = frame_shape[:2]
    x = width - 1 - click[0] * width // view_w
    y = click[1] * height // view_h
    return min(max(x, 0), width - 1), min(max(y, 0), height - 1)


def _mirrored(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    # Processing stays in camera coordinates; only the preview is mirrored.
    return np.asarray(cv2.flip(image, 1), dtype=np.uint8)


def _draw_startup_notes(img: NDArray[np.uint8], notes: list[str], elapsed_s: float) -> None:
    current = int(elapsed_s // TOAST_DURATION_S)
    if current < len(notes):
        draw_toast(img, notes[current], elapsed_s - current * TOAST_DURATION_S)
