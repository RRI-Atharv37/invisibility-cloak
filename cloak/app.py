import argparse
import logging
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.camera import CAP_H, CAP_W, Camera, CameraOpenError, CameraStatus
from cloak.timing import StageTimer
from cloak.ui.overlay import TOAST_DURATION_S, draw_hud, draw_prompt, draw_toast

log = logging.getLogger(__name__)

WINDOW = "Invisibility Cloak"
KEY_ESC = 27
SETUP_PROMPT = ["Camera ready. Space: continue (next sprint)", "H: HUD   Q: quit"]
WAITING_PROMPT = ["Waiting for the camera. Is another app using it?", "Q: quit"]


def run_live(args: argparse.Namespace) -> int:
    camera = Camera()
    try:
        status = camera.open(args.camera)
        log.debug("camera status: %s", status)
        _show_camera(camera, status)
    except CameraOpenError as error:
        log.error("%s", error)
        return 2
    finally:
        camera.close()
        cv2.destroyAllWindows()
    return 0


def _show_camera(camera: Camera, status: CameraStatus) -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, CAP_W, CAP_H)
    # A camera held by another app can open yet never deliver a frame; the window still needs
    # content so that it explains itself and can be closed.
    waiting = np.zeros((CAP_H, CAP_W, 3), dtype=np.uint8)
    draw_prompt(waiting, WAITING_PROMPT)
    cv2.imshow(WINDOW, waiting)
    timer = StageTimer()
    show_hud = True
    started = time.perf_counter()

    while True:
        with timer.stage("capture"):
            frame = camera.read_latest()
        if frame is not None:
            with timer.stage("display"):
                # Processing stays in camera coordinates; only the preview is mirrored.
                view: NDArray[np.uint8] = np.asarray(cv2.flip(frame.image, 1), dtype=np.uint8)
                if show_hud:
                    draw_hud(view, timer, status)
                draw_prompt(view, SETUP_PROMPT)
                _draw_startup_notes(view, status.notes, time.perf_counter() - started)
                cv2.imshow(WINDOW, view)
            timer.frame_done()

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), KEY_ESC):
            return
        if key in (ord("h"), ord("H")):
            show_hud = not show_hud
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return


def _draw_startup_notes(img: NDArray[np.uint8], notes: list[str], elapsed_s: float) -> None:
    current = int(elapsed_s // TOAST_DURATION_S)
    if current < len(notes):
        draw_toast(img, notes[current], elapsed_s - current * TOAST_DURATION_S)
