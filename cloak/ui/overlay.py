from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.camera import CameraStatus
from cloak.color.advisor import ColorAdvice
from cloak.color.calibration import Rect
from cloak.timing import StageTimer

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREY = (140, 140, 140)
PANEL_ALPHA = 0.55
MARGIN_PX = 12
PADDING_PX = 10
HUD_SCALE = 0.5
PROMPT_SCALE = 0.7
TOAST_SCALE = 0.6
TOAST_DURATION_S = 3.0
COUNTDOWN_SCALE = 6.0
COUNTDOWN_THICKNESS = 10
PROGRESS_WIDTH_FRACTION = 0.6
PROGRESS_HEIGHT_PX = 14
BOX_THICKNESS = 3
BOX_FILL_ALPHA = 0.3
SWATCH_PX = 28
SWATCH_GAP_PX = 6
NAME_COLUMN_PX = 90
SCORE_COLUMN_PX = 60
VERDICT_COLUMN_PX = 60
RECORD_RED = (40, 40, 230)
RECORD_DOT_PX = 8
VERDICT_COLOURS = {"good": (90, 220, 90), "risky": (0, 190, 255), "avoid": (70, 70, 255)}


def draw_hud(
    img: NDArray[np.uint8], timer: StageTimer, status: CameraStatus, stats: dict[str, float]
) -> None:
    """Timing and camera panel; `stats` is empty outside LIVE."""
    lines = [f"{timer.fps():.1f} fps"]
    lines += [f"{name}  {ms:.1f} ms" for name, ms in timer.medians_ms().items()]
    lines += [
        f"{status.backend} {status.width}x{status.height}",
        "AE locked" if status.exposure_locked else "AE auto",
        "AWB locked" if status.wb_locked else "AWB auto",
    ]
    if stats:
        lines += [
            "gain  " + " ".join(f"{stats[f'gain_{c}']:.2f}" for c in "bgr"),
            "offset  " + " ".join(f"{stats[f'offset_{c}']:.1f}" for c in "bgr"),
        ]
    if "gpu_mb" in stats:
        lines.append(f"GPU memory  {stats['gpu_mb']:.1f} MB")
    if "dropped" in stats:
        lines.append(f"recording dropped  {stats['dropped']:.0f} frames")
    _draw_panel(img, lines, HUD_SCALE, MARGIN_PX, MARGIN_PX)


def draw_label(img: NDArray[np.uint8], text: str) -> None:
    """Name tag in the top-left corner."""
    _draw_panel(img, [text], HUD_SCALE, 0, 0)


def draw_recording(img: NDArray[np.uint8], elapsed_s: float, label: str = "") -> None:
    """Red dot, optional label and running time in the top-right corner."""
    minutes, seconds = divmod(int(elapsed_s), 60)
    clock = f"{minutes}:{seconds:02d}"
    text = f"    {label} {clock}" if label else f"    {clock}"
    width, height = _panel_size([text], TOAST_SCALE)
    x = img.shape[1] - width - MARGIN_PX
    _draw_panel(img, [text], TOAST_SCALE, x, MARGIN_PX)
    centre = (x + PADDING_PX + RECORD_DOT_PX, MARGIN_PX + height // 2)
    cv2.circle(img, centre, RECORD_DOT_PX, RECORD_RED, cv2.FILLED, cv2.LINE_AA)


def draw_prompt(img: NDArray[np.uint8], lines: list[str]) -> None:
    width, height = _panel_size(lines, PROMPT_SCALE)
    x = (img.shape[1] - width) // 2
    _draw_panel(img, lines, PROMPT_SCALE, x, img.shape[0] - height - MARGIN_PX, centred=True)


def draw_mode_select(img: NDArray[np.uint8], gpu_unavailable_reason: str) -> None:
    """The two modes, with the GPU one greyed out and explained when there is a reason."""
    tracking = "2: Any cloth (GPU)"
    if gpu_unavailable_reason:
        tracking += f" - {gpu_unavailable_reason}"
    lines = ["1: Classic (colour)", tracking]
    colours = [WHITE, GREY if gpu_unavailable_reason else WHITE]
    width, height = _panel_size(lines, PROMPT_SCALE)
    x = (img.shape[1] - width) // 2
    y = img.shape[0] - height - MARGIN_PX
    _draw_panel(img, lines, PROMPT_SCALE, x, y, centred=True, colours=colours)


def draw_toast(img: NDArray[np.uint8], text: str, age_s: float) -> None:
    """Draw a top-centre message that fades out linearly over TOAST_DURATION_S."""
    opacity = 1.0 - age_s / TOAST_DURATION_S
    if opacity <= 0:
        return
    width, _ = _panel_size([text], TOAST_SCALE)
    faded = img.copy()
    _draw_panel(faded, [text], TOAST_SCALE, (img.shape[1] - width) // 2, MARGIN_PX)
    cv2.addWeighted(faded, opacity, img, 1 - opacity, 0, dst=img)


def draw_countdown(img: NDArray[np.uint8], label: str, seconds: int) -> None:
    """Large centred number, readable from across the room, with an instruction below."""
    number = str(seconds)
    (width, height), _ = cv2.getTextSize(number, FONT, COUNTDOWN_SCALE, COUNTDOWN_THICKNESS)
    origin = ((img.shape[1] - width) // 2, (img.shape[0] + height) // 2)
    cv2.putText(img, number, origin, FONT, COUNTDOWN_SCALE, WHITE, COUNTDOWN_THICKNESS, cv2.LINE_AA)
    draw_prompt(img, [label])


def draw_progress(img: NDArray[np.uint8], label: str, progress: float) -> None:
    """Bottom bar filled to `progress` in [0, 1], with a label above it."""
    width = int(img.shape[1] * PROGRESS_WIDTH_FRACTION)
    x = (img.shape[1] - width) // 2
    y = img.shape[0] - MARGIN_PX - PROGRESS_HEIGHT_PX
    track = img[y : y + PROGRESS_HEIGHT_PX, x : x + width]
    track[:] = (track * (1 - PANEL_ALPHA)).astype(np.uint8)
    track[:, : int(width * min(progress, 1.0))] = WHITE

    label_width, label_height = _panel_size([label], PROMPT_SCALE)
    label_x = (img.shape[1] - label_width) // 2
    _draw_panel(img, [label], PROMPT_SCALE, label_x, y - label_height - PADDING_PX)


def draw_box(img: NDArray[np.uint8], rect_display: Rect, progress: float) -> None:
    """Outline the target box and fill it from the bottom up to `progress` in [0, 1]."""
    r = rect_display
    filled = int(r.h * min(progress, 1.0))
    if filled > 0:
        region = img[r.y + r.h - filled : r.y + r.h, r.x : r.x + r.w]
        region[:] = (region * (1 - BOX_FILL_ALPHA) + 255 * BOX_FILL_ALPHA).astype(np.uint8)
    cv2.rectangle(img, (r.x, r.y), (r.x + r.w, r.y + r.h), WHITE, BOX_THICKNESS)


def draw_advisor(img: NDArray[np.uint8], advice: list[ColorAdvice]) -> None:
    """Card in the bottom-left corner listing cloth colours in the order given."""
    row = SWATCH_PX + SWATCH_GAP_PX
    width = SWATCH_PX + NAME_COLUMN_PX + SCORE_COLUMN_PX + VERDICT_COLUMN_PX + 3 * PADDING_PX
    height = len(advice) * row - SWATCH_GAP_PX + 2 * PADDING_PX
    left = MARGIN_PX
    top = img.shape[0] - height - MARGIN_PX
    region = img[top : top + height, left : left + width]
    region[:] = (region * (1 - PANEL_ALPHA)).astype(np.uint8)

    for i, item in enumerate(advice):
        x, y = left + PADDING_PX, top + PADDING_PX + i * row
        cv2.rectangle(img, (x, y), (x + SWATCH_PX - 1, y + SWATCH_PX - 1), item.bgr, cv2.FILLED)
        x += SWATCH_PX + PADDING_PX
        columns = (
            (item.name, NAME_COLUMN_PX, WHITE),
            (f"{item.score:.0%}", SCORE_COLUMN_PX, WHITE),
            (item.verdict, VERDICT_COLUMN_PX, VERDICT_COLOURS[item.verdict]),
        )
        for text, column_width, colour in columns:
            origin = (x, y + SWATCH_PX - 8)
            cv2.putText(img, text, origin, FONT, TOAST_SCALE, colour, 1, cv2.LINE_AA)
            x += column_width


def _ascii(text: str) -> str:
    # Hershey fonts only cover ASCII; anything else renders as question marks.
    return text.replace("—", "-")


def _line_height(scale: float) -> int:
    (_, height), baseline = cv2.getTextSize("Ag", FONT, scale, 1)
    return height + baseline + 6


def _text_width(text: str, scale: float) -> int:
    return cv2.getTextSize(_ascii(text), FONT, scale, 1)[0][0]


def _panel_size(lines: list[str], scale: float) -> tuple[int, int]:
    width = max(_text_width(line, scale) for line in lines)
    return width + 2 * PADDING_PX, len(lines) * _line_height(scale) + 2 * PADDING_PX


def _draw_panel(
    img: NDArray[np.uint8],
    lines: list[str],
    scale: float,
    x: int,
    y: int,
    centred: bool = False,
    colours: Sequence[tuple[int, int, int]] | None = None,
) -> None:
    width, height = _panel_size(lines, scale)
    x, y = max(x, 0), max(y, 0)
    region = img[y : y + height, x : x + width]
    region[:] = (region * (1 - PANEL_ALPHA)).astype(np.uint8)

    line_height = _line_height(scale)
    for i, line in enumerate(lines):
        indent = (width - _text_width(line, scale)) // 2 if centred else PADDING_PX
        origin = (x + indent, y + PADDING_PX + (i + 1) * line_height - 6)
        colour = WHITE if colours is None else colours[i]
        cv2.putText(img, _ascii(line), origin, FONT, scale, colour, 1, cv2.LINE_AA)
