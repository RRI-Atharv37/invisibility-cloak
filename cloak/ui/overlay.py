import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.camera import CameraStatus
from cloak.timing import StageTimer

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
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


def draw_hud(img: NDArray[np.uint8], timer: StageTimer, status: CameraStatus) -> None:
    lines = [f"{timer.fps():.1f} fps"]
    lines += [f"{name}  {ms:.1f} ms" for name, ms in timer.medians_ms().items()]
    lines += [
        f"{status.backend} {status.width}x{status.height}",
        "AE locked" if status.exposure_locked else "AE auto",
        "AWB locked" if status.wb_locked else "AWB auto",
    ]
    _draw_panel(img, lines, HUD_SCALE, MARGIN_PX, MARGIN_PX)


def draw_prompt(img: NDArray[np.uint8], lines: list[str]) -> None:
    width, height = _panel_size(lines, PROMPT_SCALE)
    x = (img.shape[1] - width) // 2
    _draw_panel(img, lines, PROMPT_SCALE, x, img.shape[0] - height - MARGIN_PX, centred=True)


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
    img: NDArray[np.uint8], lines: list[str], scale: float, x: int, y: int, centred: bool = False
) -> None:
    width, height = _panel_size(lines, scale)
    x, y = max(x, 0), max(y, 0)
    region = img[y : y + height, x : x + width]
    region[:] = (region * (1 - PANEL_ALPHA)).astype(np.uint8)

    line_height = _line_height(scale)
    for i, line in enumerate(lines):
        indent = (width - _text_width(line, scale)) // 2 if centred else PADDING_PX
        origin = (x + indent, y + PADDING_PX + (i + 1) * line_height - 6)
        cv2.putText(img, _ascii(line), origin, FONT, scale, WHITE, 1, cv2.LINE_AA)
