"""A raw session: what the camera saw, kept so that it can be rendered again at leisure."""

# PyAV's compiled modules are only partly typed.
# pyright: reportUnknownMemberType=false

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.color.chroma_model import ChromaModel, model_from_json
from cloak.imaging import CAP_SIZE, read_image, to_u8, write_image
from cloak.plate.model import Plate
from cloak.record import ClipRecorder

RAW_VIDEO = "raw.mp4"
PLATE_IMAGE = "plate.png"
PLATE_COUNTS = "plate_observed.png"
META_FILE = "meta.json"
SESSION_VERSION = 1
SESSION_FPS = 30
RAW_CRF = 12  # close to lossless to the eye, so the render does not work from encoder blur
RAW_PRESET = "veryfast"  # the live loop needs the CPU more than the file needs to be small

SessionMode = Literal["classic", "anycloth"]


class SessionError(Exception):
    """The directory does not hold a session that can be read."""


@dataclass(frozen=True, slots=True)
class RawSession:
    dir: Path
    fps: int  # nominal; each frame carries its own timestamp
    size: tuple[int, int]
    mode: SessionMode
    plate: Plate
    chroma_model: ChromaModel | None
    prompt: tuple[int, tuple[int, int]] | None  # (frame index, (x, y) in unmirrored pixels)
    guard: bool  # whether the live person guard was on when recording started

    @property
    def video(self) -> Path:
        return self.dir / RAW_VIDEO


class RawSessionWriter:
    def __init__(self) -> None:
        self._recorder = ClipRecorder()
        self._dir: Path | None = None
        self._meta: dict[str, Any] = {}
        self._frames = 0

    def start(self, directory: Path, plate: Plate, meta: dict[str, Any]) -> None:
        """`meta` holds "mode", "chroma_model" (JSON form or None), "camera" and "guard"."""
        directory.mkdir(parents=True, exist_ok=True)
        write_image(directory / PLATE_IMAGE, to_u8(plate.image))
        write_image(directory / PLATE_COUNTS, plate.observed)
        self._recorder.start(directory / RAW_VIDEO, SESSION_FPS, CAP_SIZE, RAW_CRF, RAW_PRESET)
        self._dir = directory
        self._frames = 0
        self._meta = {
            "version": SESSION_VERSION,
            "fps": SESSION_FPS,
            "size": list(CAP_SIZE),
            "prompt": None,
            **meta,
        }

    @property
    def needs_prompt(self) -> bool:
        """Whether the tracker still has to be told where the cloak is."""
        return self._meta["mode"] == "anycloth" and self._meta["prompt"] is None

    def set_prompt(self, point_xy_cap: tuple[int, int]) -> None:
        """Record where the cloak is in the frame that is pushed next."""
        self._meta["prompt"] = {"frame": self._frames, "xy": list(point_xy_cap)}

    def push(self, frame_bgr: NDArray[np.uint8]) -> None:
        """Queue the unprocessed camera frame. The array must not be modified afterwards."""
        if self._recorder.push(frame_bgr):
            self._frames += 1

    def stop(self) -> Path:
        """Finish the video and write the metadata. Returns the session directory."""
        assert self._dir is not None
        self._recorder.stop()
        (self._dir / META_FILE).write_text(json.dumps(self._meta), encoding="utf-8")
        return self._dir

    @property
    def elapsed_s(self) -> float:
        return self._recorder.elapsed_s

    @property
    def dropped(self) -> int:
        return self._recorder.dropped


def load_session(directory: Path) -> RawSession:
    """Raises SessionError if the directory is not a complete session."""
    try:
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        if meta["version"] != SESSION_VERSION:
            raise SessionError(f"unsupported session version {meta['version']} in {directory}")
        image = read_image(directory / PLATE_IMAGE, cv2.IMREAD_COLOR)
        observed = read_image(directory / PLATE_COUNTS, cv2.IMREAD_GRAYSCALE)
        document = meta["chroma_model"]
        prompt = meta["prompt"]
        session = RawSession(
            dir=directory,
            fps=int(meta["fps"]),
            size=(int(meta["size"][0]), int(meta["size"][1])),
            mode=meta["mode"],
            plate=Plate(image.astype(np.float32), observed),
            chroma_model=None if document is None else model_from_json(document),
            prompt=None
            if prompt is None
            else (int(prompt["frame"]), (int(prompt["xy"][0]), int(prompt["xy"][1]))),
            guard=bool(meta.get("guard", True)),  # sessions from before it was recorded used it
        )
    except (OSError, ValueError, KeyError) as error:
        raise SessionError(f"{directory} is not a readable session: {error}") from error
    if not session.video.is_file():
        raise SessionError(f"{session.video} is missing")
    return session


def read_frames(video: Path) -> Iterator[tuple[NDArray[np.uint8], int]]:
    """Decode a video one frame at a time as (BGR image, timestamp in ms)."""
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            image = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
            yield image, round((frame.time or 0.0) * 1000)
