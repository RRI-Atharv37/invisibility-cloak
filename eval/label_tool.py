"""Paint ground-truth masks for a clip, starting from the tracker's guess.

uv run --extra gpu python -m eval.label_tool <clip-id>

Left drag paints, right drag erases, [ ] change the brush, F fills holes, U undoes,
N or Space saves and goes on, B goes back, Q saves and quits.
"""

import argparse
import logging
import sys
import tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.gpu import TRACKER_BACKEND, TRACKER_DEVICE, probe_gpu
from cloak.imaging import CAP_SIZE, PROC_SIZE, downscale, write_image
from eval.clips import DATA_DIR, Clip, ClipError, load_clips, save_prompt

log = logging.getLogger("eval")

WINDOW = "label"
ZOOM = 2  # the window shows processing-size frames doubled
START_RADIUS_PX = 8  # at processing size
MAX_RADIUS_PX = 60
UNDO_LEVELS = 10
TINT_BGR = (255, 0, 255)  # magenta: unlikely to be the colour of a cloth or a room
TINT_STRENGTH = 0.45
REDRAW_MS = 15

Prompt = tuple[int, tuple[int, int]]


class MaskEditor:
    """One mask being painted with the mouse."""

    def __init__(self) -> None:
        self.mask = np.zeros((PROC_SIZE[1], PROC_SIZE[0]), np.uint8)
        self.radius = START_RADIUS_PX
        self.cursor = (0, 0)
        self._undo: deque[NDArray[np.uint8]] = deque(maxlen=UNDO_LEVELS)
        self._paint: int | None = None  # the value being painted while a button is down

    def load(self, mask: NDArray[np.uint8]) -> None:
        self.mask = mask.copy()
        self._undo.clear()
        self._paint = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        point = (x // ZOOM, y // ZOOM)
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self._undo.append(self.mask.copy())
            self._paint = 255 if event == cv2.EVENT_LBUTTONDOWN else 0
            self._stroke(point, point)
        elif event == cv2.EVENT_MOUSEMOVE and self._paint is not None:
            self._stroke(self.cursor, point)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self._paint = None
        self.cursor = point

    def resize_brush(self, step: int) -> None:
        self.radius = min(max(self.radius + step, 1), MAX_RADIUS_PX)

    def fill_holes(self) -> None:
        self._undo.append(self.mask.copy())
        outer, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(self.mask, outer, -1, (255,), cv2.FILLED)

    def undo(self) -> None:
        if self._undo:
            self.mask = self._undo.pop()

    def _stroke(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        assert self._paint is not None
        cv2.line(self.mask, start, end, (self._paint,), 2 * self.radius)
        cv2.circle(self.mask, end, self.radius, (self._paint,), cv2.FILLED)


def label_clip(clip: Clip, data_dir: Path) -> None:
    frames = _labelled_frames(clip)
    indices = sorted(frames)
    done = clip.labels()
    cv2.namedWindow(WINDOW)
    prompt = clip.prompt or _ask_for_prompt(clip, data_dir, frames[indices[0]])
    if prompt is None:
        return
    missing = [index for index in indices if index not in done]
    proposals = _propose(clip, prompt, missing, frames[indices[0]]) if missing else {}

    editor = MaskEditor()
    cv2.setMouseCallback(WINDOW, editor.on_mouse)
    # Carry on where the last sitting stopped.
    position = indices.index(missing[0]) if missing else 0
    while position < len(indices):
        index = indices[position]
        # Without a label or a proposal, the mask on screen carries over from the last frame.
        editor.load(done[index] if index in done else proposals.get(index, editor.mask))
        status = f"{clip.id}  frame {index}  ({position + 1}/{len(indices)})"
        step = _edit(editor, frames[index], status)
        clip.save_label(index, editor.mask)
        done[index] = editor.mask.copy()
        if step == 0:
            break
        position = max(position + step, 0)
    log.info("%d of %d frames labelled", len(done), len(indices))


def _edit(editor: MaskEditor, image: NDArray[np.uint8], status: str) -> int:
    """Show the frame until the user moves on. Returns +1 next, -1 back, 0 quit."""
    while True:
        cv2.imshow(WINDOW, _view(editor, image, status))
        key = cv2.waitKey(REDRAW_MS) & 0xFF
        if key in (ord("n"), ord(" ")):
            return 1
        if key == ord("b"):
            return -1
        if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 0
        if key == ord("["):
            editor.resize_brush(-2)
        elif key == ord("]"):
            editor.resize_brush(2)
        elif key == ord("f"):
            editor.fill_holes()
        elif key == ord("u"):
            editor.undo()


def _view(editor: MaskEditor, image: NDArray[np.uint8], status: str) -> NDArray[np.uint8]:
    tint = np.full_like(image, TINT_BGR)
    tinted = cv2.addWeighted(image, 1 - TINT_STRENGTH, tint, TINT_STRENGTH, 0)
    shown = np.where(editor.mask[..., None] > 0, tinted, image).astype(np.uint8)
    large = _zoomed(shown)
    centre = (editor.cursor[0] * ZOOM, editor.cursor[1] * ZOOM)
    cv2.circle(large, centre, editor.radius * ZOOM, (255, 255, 255), 1)
    _write(large, status)
    return large


def _zoomed(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    large = cv2.resize(image, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    return np.asarray(large, dtype=np.uint8)


def _write(image: NDArray[np.uint8], text: str) -> None:
    for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(
            image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, thickness, cv2.LINE_AA
        )


def _labelled_frames(clip: Clip) -> dict[int, NDArray[np.uint8]]:
    """Processing-size copies of the frames that get a label."""
    return {
        index: downscale(image, PROC_SIZE)
        for index, image in enumerate(clip.frames())
        if index % clip.label_stride == 0
    }


def _ask_for_prompt(clip: Clip, data_dir: Path, first: NDArray[np.uint8]) -> Prompt | None:
    """Have the user click the cloth in the first frame, and keep the point in clips.json."""
    clicks: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.setMouseCallback(WINDOW, on_mouse)
    shown = _zoomed(first)
    _write(shown, "Click on the cloth (Q quits)")
    while not clicks:
        cv2.imshow(WINDOW, shown)
        if cv2.waitKey(REDRAW_MS) & 0xFF == ord("q"):
            return None
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None
    # The window is the processing size doubled, which is the capture size.
    x, y = clicks[0]
    point = (min(max(x, 0), CAP_SIZE[0] - 1), min(max(y, 0), CAP_SIZE[1] - 1))
    save_prompt(data_dir, clip.id, 0, point)
    return 0, point


def _propose(
    clip: Clip, prompt: Prompt, wanted: list[int], first: NDArray[np.uint8]
) -> dict[int, NDArray[np.uint8]]:
    """The tracker's mask for each wanted frame, or nothing without a GPU."""
    gpu = probe_gpu()
    if not gpu.available:
        log.warning("no proposals, each frame starts from the one before: %s", gpu.reason)
        return {}
    # Imported here because they need torch, from the gpu extra.
    from cloak.tracker.backends import load_backend
    from cloak.tracker.bidirectional import track_both_ways

    waiting = _zoomed(first)
    _write(waiting, "Tracking the clip...")
    cv2.imshow(WINDOW, waiting)
    cv2.waitKey(1)
    proposals: dict[int, NDArray[np.uint8]] = {}
    with tempfile.TemporaryDirectory(prefix="label-") as temporary:
        folder = Path(temporary) / "frames"
        folder.mkdir()
        paths: list[Path] = []
        for index, image in enumerate(clip.frames()):
            paths.append(folder / f"{index:05d}.jpg")
            write_image(paths[-1], image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        predictor = load_backend(TRACKER_BACKEND, TRACKER_DEVICE)
        frame, point = prompt
        for index, prob in track_both_ways(predictor, paths, frame, point, TRACKER_DEVICE):
            if index in wanted:
                proposals[index] = (downscale(prob, PROC_SIZE) >= 0.5).astype(np.uint8) * 255
    return proposals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval.label_tool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("clip", help="a clip id from clips.json")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder holding clips.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        [clip] = load_clips(args.data, [args.clip])
        label_clip(clip, args.data)
    except ClipError as error:
        log.error("%s", error)
        return 1
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
