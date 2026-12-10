"""Saving stills and clips of the clean output."""

# PyAV's compiled modules are only partly typed.
# pyright: reportUnknownMemberType=false

import contextlib
import logging
import queue
import threading
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container.output import OutputContainer
from av.error import FFmpegError
from numpy.typing import NDArray

from cloak.imaging import write_image

log = logging.getLogger(__name__)

CODECS = ("libx264", "h264_mf", "mpeg4")  # in order of preference
QUEUE_FRAMES = 60
TIME_BASE = Fraction(1, 1000)  # milliseconds
BITS_PER_PIXEL = 0.15  # about 4 Mbit/s at 720p30; the encoders' own default is far lower
# For encoders without a quality setting, when a particular quality was asked for.
HIGH_BITS_PER_PIXEL = 0.6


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


class VideoWriter:
    """An H.264 (or fallback) file whose frames carry their own millisecond timestamps."""

    def __init__(
        self,
        path: Path,
        fps: int,
        size: tuple[int, int],
        crf: int | None = None,
        preset: str = "medium",
    ) -> None:
        """Open `path` for writing. `size` is (w, h), both even as yuv420p requires.

        `crf` asks for a constant quality (lower is better) instead of the default bit rate.
        """
        self.codec = pick_codec()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._container: OutputContainer = av.open(str(path), "w")
        stream = self._container.add_stream(self.codec, rate=fps)
        assert isinstance(stream, av.VideoStream)  # every codec in CODECS is a video codec
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        if crf is not None and self.codec == "libx264":
            stream.options = {"crf": str(crf), "preset": preset}
        else:
            density = BITS_PER_PIXEL if crf is None else HIGH_BITS_PER_PIXEL
            stream.bit_rate = int(size[0] * size[1] * fps * density)
        stream.codec_context.time_base = TIME_BASE
        self._stream = stream
        self._last_stamp = -1

    def write(self, bgr: NDArray[np.uint8], stamp_ms: int) -> None:
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        # Encoders reject a repeated timestamp.
        self._last_stamp = max(stamp_ms, self._last_stamp + 1)
        frame.pts = self._last_stamp
        frame.time_base = TIME_BASE
        self._container.mux(self._stream.encode(frame))

    def finish(self) -> None:
        """Write the frames the encoder is still holding. close() is still needed."""
        self._container.mux(self._stream.encode(None))

    def close(self) -> None:
        self._container.close()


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

    def start(
        self,
        path: Path,
        fps: int,
        size: tuple[int, int],
        crf: int | None = None,
        preset: str = "medium",
    ) -> None:
        """Open `path` for writing; the arguments are VideoWriter's."""
        writer = VideoWriter(path, fps, size, crf, preset)
        self.codec = writer.codec
        self._path = path
        self._started = time.perf_counter()
        self._dropped = 0
        self._error = None
        self._thread = threading.Thread(target=self._encode, args=(writer,))
        self._thread.start()

    def push(self, bgr: NDArray[np.uint8]) -> bool:
        """Queue a frame without blocking; False if it had to be dropped.

        The array must not be modified afterwards.
        """
        # Frames are stamped with their arrival time, so playback runs at real speed even when
        # the pipeline is slower than the nominal frame rate.
        stamp = int((time.perf_counter() - self._started) * 1000)
        try:
            self._queue.put_nowait((bgr, stamp))
        except queue.Full:
            self._dropped += 1
            return False
        return True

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

    def _encode(self, writer: VideoWriter) -> None:
        with contextlib.closing(writer):
            while (item := self._queue.get()) is not None:
                # After a failure the queue is still drained, so that stop() cannot block.
                if self._error is not None:
                    continue
                try:
                    writer.write(*item)
                except (FFmpegError, OSError) as error:
                    self._error = error
            if self._error is None:
                try:
                    writer.finish()
                except (FFmpegError, OSError) as error:
                    self._error = error


def save_still(bgr: NDArray[np.uint8], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"still-{datetime.now():%Y%m%d-%H%M%S}.png"
    write_image(path, bgr)
    return path
