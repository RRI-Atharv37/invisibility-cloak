"""Saving stills and clips of the clean output."""

# PyAV's compiled modules are only partly typed.
# pyright: reportUnknownMemberType=false

import logging
import queue
import threading
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from av.container.output import OutputContainer
from av.error import FFmpegError
from numpy.typing import NDArray

log = logging.getLogger(__name__)

CODECS = ("libx264", "h264_mf", "mpeg4")  # in order of preference
QUEUE_FRAMES = 60
TIME_BASE = Fraction(1, 1000)  # milliseconds
BITS_PER_PIXEL = 0.15  # about 4 Mbit/s at 720p30; the encoders' own default is far lower


class RecordingError(Exception):
    """The clip could not be encoded or written."""


def pick_codec() -> str:
    """The first of CODECS that this FFmpeg build can actually open."""
    for name in CODECS:
        try:
            context = av.VideoCodecContext.create(name, "w")
            context.width, context.height = 1280, 720
            context.pix_fmt = "yuv420p"
            context.time_base = TIME_BASE
            context.open()
        except (FFmpegError, ValueError) as error:
            log.debug("codec %s unavailable: %s", name, error)
            continue
        return name
    raise RecordingError(f"none of {', '.join(CODECS)} can be opened")


class ClipRecorder:
    """Encodes on its own thread, so a slow encoder drops frames instead of stalling the view."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[NDArray[np.uint8], int] | None] = queue.Queue(QUEUE_FRAMES)
        self._thread: threading.Thread | None = None
        self._path: Path | None = None
        self._started = 0.0
        self._dropped = 0
        self._error: Exception | None = None
        self.codec = ""

    def start(self, path: Path, fps: int, size: tuple[int, int]) -> None:
        """Open `path` for writing. `size` is (w, h), both even as yuv420p requires."""
        self.codec = pick_codec()
        path.parent.mkdir(parents=True, exist_ok=True)
        container = av.open(str(path), "w")
        stream = container.add_stream(self.codec, rate=fps)
        assert isinstance(stream, av.VideoStream)  # every codec in CODECS is a video codec
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = int(size[0] * size[1] * fps * BITS_PER_PIXEL)
        # Frames are stamped with their arrival time, so playback runs at real speed even when
        # the pipeline is slower than `fps`.
        stream.codec_context.time_base = TIME_BASE
        self._path = path
        self._started = time.perf_counter()
        self._dropped = 0
        self._error = None
        self._thread = threading.Thread(target=self._encode, args=(container, stream))
        self._thread.start()

    def push(self, bgr: NDArray[np.uint8]) -> None:
        """Queue a frame without blocking. The array must not be modified afterwards."""
        stamp = int((time.perf_counter() - self._started) * 1000)
        try:
            self._queue.put_nowait((bgr, stamp))
        except queue.Full:
            self._dropped += 1

    def stop(self) -> Path:
        """Write out what is queued and close the file."""
        assert self._thread is not None
        assert self._path is not None
        self._queue.put(None)
        self._thread.join()
        self._thread = None
        if self._error is not None:
            raise RecordingError(f"could not write {self._path}: {self._error}")
        return self._path

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._started

    @property
    def dropped(self) -> int:
        return self._dropped

    def _encode(self, container: OutputContainer, stream: av.VideoStream) -> None:
        last_stamp = -1
        with container:
            while (item := self._queue.get()) is not None:
                # After a failure the queue is still drained, so that stop() cannot block.
                if self._error is not None:
                    continue
                bgr, stamp = item
                frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                last_stamp = max(stamp, last_stamp + 1)  # encoders reject a repeated timestamp
                frame.pts = last_stamp
                frame.time_base = TIME_BASE
                try:
                    container.mux(stream.encode(frame))
                except (FFmpegError, OSError) as error:
                    self._error = error
            if self._error is None:
                try:
                    container.mux(stream.encode(None))
                except (FFmpegError, OSError) as error:
                    self._error = error


def save_still(bgr: NDArray[np.uint8], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"still-{datetime.now():%Y%m%d-%H%M%S}.png"
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok  # PNG encoding of an 8-bit BGR image cannot fail
    # Not cv2.imwrite: on Windows it silently fails for paths with non-ASCII characters.
    path.write_bytes(encoded.tobytes())
    return path
