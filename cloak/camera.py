import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import CAP_SIZE

log = logging.getLogger(__name__)

CAP_W, CAP_H = CAP_SIZE
CAP_FPS = 30

BACKENDS = (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF))
# Drivers disagree on what CAP_PROP_AUTO_EXPOSURE means "manual": 0.25 on DirectShow/V4L
# conventions, 0 or 1 elsewhere.
MANUAL_EXPOSURE_VALUES = (0.25, 0.0, 1.0)
AUTO_EXPOSURE_ON = 0.75
FPS_SAMPLE_FRAMES = 30
FPS_TIMEOUT_S = 3.0
JOIN_TIMEOUT_S = 1.0
READ_RETRY_S = 0.01
PROBED_PROPERTIES = (
    ("FRAME_WIDTH", cv2.CAP_PROP_FRAME_WIDTH),
    ("FRAME_HEIGHT", cv2.CAP_PROP_FRAME_HEIGHT),
    ("FPS", cv2.CAP_PROP_FPS),
    ("FOURCC", cv2.CAP_PROP_FOURCC),
    ("AUTO_EXPOSURE", cv2.CAP_PROP_AUTO_EXPOSURE),
    ("EXPOSURE", cv2.CAP_PROP_EXPOSURE),
    ("AUTO_WB", cv2.CAP_PROP_AUTO_WB),
    ("WB_TEMPERATURE", cv2.CAP_PROP_WB_TEMPERATURE),
    ("GAIN", cv2.CAP_PROP_GAIN),
    ("BRIGHTNESS", cv2.CAP_PROP_BRIGHTNESS),
    ("FOCUS", cv2.CAP_PROP_FOCUS),
    ("AUTOFOCUS", cv2.CAP_PROP_AUTOFOCUS),
)


class CameraOpenError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class CameraStatus:
    backend: str  # "DSHOW" | "MSMF"
    width: int
    height: int
    fps: float  # measured over the first 30 frames, not the driver's claim
    exposure_locked: bool
    wb_locked: bool
    notes: list[str]  # human-readable lines for the UI


@dataclass(frozen=True, slots=True)
class Frame:
    image: NDArray[np.uint8]  # BGR, (720, 1280, 3), unmirrored
    index: int  # monotonically increasing capture counter
    t: float  # time.perf_counter() at grab


def _open_backend(index: int, api: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index, api)
    if cap.isOpened():
        # MJPG must be requested before the size, otherwise DirectShow stays on YUY2,
        # which USB bandwidth limits to 5-10 fps at 720p.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc("M", "J", "P", "G"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
        ok, _ = cap.read()
        if ok:
            return cap
    cap.release()
    return None


def _try_lock_exposure(cap: cv2.VideoCapture) -> tuple[bool, str]:
    exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    for manual in MANUAL_EXPOSURE_VALUES:
        if not cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual):
            continue
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        # Some drivers return True from set() and ignore the value, so only a read-back counts.
        if cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) == manual:
            return True, f"auto exposure locked (AUTO_EXPOSURE={manual:g})"
    # A driver can obey the attempts above yet never confirm them (reads back -1), leaving the
    # image stuck dark in manual mode while we report auto. Hand control back to the camera.
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE_ON)
    return False, "auto exposure could not be locked — photometric matching will compensate"


def _try_lock_wb(cap: cv2.VideoCapture) -> tuple[bool, str]:
    temperature = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
    if cap.set(cv2.CAP_PROP_AUTO_WB, 0):
        # Unsupported properties read as -1 or 0; writing that back would tint the image.
        if temperature > 0:
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, temperature)
        if cap.get(cv2.CAP_PROP_AUTO_WB) == 0:
            return True, "auto white balance locked"
    return False, "auto white balance could not be locked — photometric matching will compensate"


class Camera:
    """Webcam read on a background thread so callers always get the newest frame."""

    def __init__(self) -> None:
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._new_frame = threading.Condition()
        self._stop = threading.Event()
        self._latest: Frame | None = None
        self._returned_index = -1
        self._fps: float | None = None

    def open(self, index: int = 0) -> CameraStatus:
        for backend, api in BACKENDS:
            cap = _open_backend(index, api)
            if cap is not None:
                break
            log.debug("camera %d did not open with %s", index, backend)
        else:
            raise CameraOpenError(
                f"No camera could be opened (tried DSHOW, MSMF, index {index}). "
                "Is another app using it?"
            )

        exposure_locked, exposure_note = _try_lock_exposure(cap)
        wb_locked, wb_note = _try_lock_wb(cap)
        notes = [exposure_note, wb_note]

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (width, height) != (CAP_W, CAP_H):
            notes.append(f"camera delivers {width}x{height} instead of {CAP_W}x{CAP_H}")

        self._cap = cap
        self._stop.clear()
        self._latest = None
        self._returned_index = -1
        self._fps = None
        self._thread = threading.Thread(target=self._capture, args=(cap,), daemon=True)
        self._thread.start()

        with self._new_frame:
            self._new_frame.wait_for(lambda: self._fps is not None, FPS_TIMEOUT_S)
            fps = self._fps
        if fps is None:
            fps = 0.0
            notes.append("frame rate could not be measured")

        return CameraStatus(backend, width, height, fps, exposure_locked, wb_locked, notes)

    def read_latest(self, timeout_s: float = 0.1) -> Frame | None:
        """Return the newest frame not yet returned, or None if none arrives in time."""
        with self._new_frame:
            if not self._new_frame.wait_for(self._has_unread, timeout_s):
                return None
            frame = self._latest
            assert frame is not None
            self._returned_index = frame.index
            return frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(JOIN_TIMEOUT_S)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _has_unread(self) -> bool:
        return self._latest is not None and self._latest.index > self._returned_index

    def _capture(self, cap: cv2.VideoCapture) -> None:
        index = 0
        first_t = 0.0
        while not self._stop.is_set():
            ok, image = cap.read()
            if not ok:
                time.sleep(READ_RETRY_S)
                continue
            frame = Frame(np.asarray(image, dtype=np.uint8), index, time.perf_counter())
            if index == 0:
                first_t = frame.t
            with self._new_frame:
                self._latest = frame
                if index == FPS_SAMPLE_FRAMES - 1:
                    self._fps = index / (frame.t - first_t)
                self._new_frame.notify_all()
            index += 1


def probe_camera_properties(index: int) -> None:
    """Print, per backend, each property's value and whether the driver accepts writing it back."""
    for backend, api in BACKENDS:
        cap = _open_backend(index, api)
        if cap is None:
            print(f"{backend}: camera {index} could not be opened\n")
            continue
        print(f"{backend}, camera {index}")
        print(f"  {'property':<16}{'get()':>14}  set(same)")
        for name, prop in PROBED_PROPERTIES:
            value = cap.get(prop)
            accepted = "yes" if cap.set(prop, value) else "no"
            print(f"  {name:<16}{value:>14g}  {accepted}")
        print()
        # Writing exposure or white balance switches some drivers to manual, and the setting
        # outlives this process.
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE_ON)
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.release()
