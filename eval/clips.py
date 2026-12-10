"""The labelled clip set: raw sessions listed in clips.json, with a mask for every Nth frame."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.color.hsv_baseline import HSV_PRESETS
from cloak.imaging import PROC_SIZE, read_image, write_image
from cloak.offline.session import RawSession, load_session, read_frames

DATA_DIR = Path(__file__).parent / "data"
INDEX_FILE = "clips.json"


class ClipError(Exception):
    """clips.json or the files it points to cannot be used."""


@dataclass(frozen=True, slots=True)
class Clip:
    id: str
    session_dir: Path
    cloth: str  # the HSV preset closest to the cloth's main colour
    patterned: bool
    label_stride: int
    prompt: tuple[int, tuple[int, int]] | None  # (frame, (x, y) in unmirrored capture pixels)
    masks_dir: Path

    def session(self) -> RawSession:
        return load_session(self.session_dir)

    def frames(self) -> Iterator[NDArray[np.uint8]]:
        """Capture-size BGR frames, in order."""
        for image, _ in read_frames(self.session().video):
            yield image

    def labels(self) -> dict[int, NDArray[np.uint8]]:
        """Ground truth by frame index: 0 or 255 at processing size."""
        labels: dict[int, NDArray[np.uint8]] = {}
        for path in sorted(self.masks_dir.glob("*.png")):
            mask = read_image(path, cv2.IMREAD_GRAYSCALE)
            if mask.shape != (PROC_SIZE[1], PROC_SIZE[0]):
                raise ClipError(f"{path} is not {PROC_SIZE[0]}x{PROC_SIZE[1]}")
            labels[int(path.stem)] = mask
        return labels

    def save_label(self, frame: int, mask: NDArray[np.uint8]) -> None:
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        write_image(self.masks_dir / f"{frame:06d}.png", mask)


def load_clips(data_dir: Path, ids: list[str] | None = None) -> list[Clip]:
    """The clips in clips.json, or only those named. Raises ClipError."""
    index = data_dir / INDEX_FILE
    try:
        entries = json.loads(index.read_text(encoding="utf-8"))
        clips = [_clip(data_dir, entry) for entry in entries]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ClipError(f"cannot read {index}: {error!r}") from error
    if ids is not None:
        unknown = set(ids) - {clip.id for clip in clips}
        if unknown:
            raise ClipError(f"not in {index}: {', '.join(sorted(unknown))}")
        clips = [clip for clip in clips if clip.id in ids]
    if not clips:
        raise ClipError(f"{index} lists no clips; see eval/README.md")
    return clips


def save_prompt(data_dir: Path, clip_id: str, frame: int, point_xy: tuple[int, int]) -> None:
    index = data_dir / INDEX_FILE
    entries = json.loads(index.read_text(encoding="utf-8"))
    for entry in entries:
        if entry["id"] == clip_id:
            entry["prompt"] = {"frame": frame, "xy": list(point_xy)}
    # One clip per line, as in the README, so that adding one is a one-line diff.
    lines = ",\n".join(f"  {json.dumps(entry)}" for entry in entries)
    index.write_text(f"[\n{lines}\n]\n", encoding="utf-8")


def _clip(data_dir: Path, entry: dict[str, Any]) -> Clip:
    if entry["cloth"] not in HSV_PRESETS:
        raise ValueError(f"{entry['id']}: cloth must be one of {', '.join(HSV_PRESETS)}")
    prompt = entry.get("prompt")
    return Clip(
        id=entry["id"],
        session_dir=data_dir / entry["session"],
        cloth=entry["cloth"],
        patterned=bool(entry["patterned"]),
        label_stride=int(entry["label_stride"]),
        prompt=None
        if prompt is None
        else (int(prompt["frame"]), (int(prompt["xy"][0]), int(prompt["xy"][1]))),
        masks_dir=data_dir / entry["id"] / "masks",
    )
