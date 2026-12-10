"""Tracks the prompted object through a whole clip, forward and then backward from the prompt.

This is the predictor's own init_state() and propagate_in_video(), with two changes that keep a
long clip in memory: init_state() would load every frame up front (12 MB each), so the frames are
swapped for a loader that reads them when asked; and the memory of frames that no later step will
look at is dropped. Written against EdgeTAM at commit 7711e012. Needs the gpu extra.
"""

import shutil
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

# The package ships no type information.
from sam2.utils.misc import (
    _load_img_as_tensor,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]
)

from cloak.tracker.streaming import IMAGE_MEAN, IMAGE_STD, MEMORY_FRAMES, OBJECT_ID


class _FramesOnDemand:
    """Stands in for the predictor's tensor of all frames; indexing loads one JPEG."""

    def __init__(self, frames: Sequence[Path], image_size: int) -> None:
        self._frames = frames
        self._image_size = image_size
        self._mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
        self._std = torch.tensor(IMAGE_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, index: int) -> torch.Tensor:
        loaded: Any = _load_img_as_tensor(str(self._frames[index]), self._image_size)
        image: torch.Tensor = loaded[0]
        return (image.float() - self._mean) / self._std


def track_both_ways(
    predictor: Any,
    frames: Sequence[Path],
    prompt_frame: int,
    point_xy: tuple[int, int],
    device: str,
) -> Iterator[tuple[int, NDArray[np.float32]]]:
    """Yield (index, probability map at frame size) once for every frame.

    `frames` are JPEG files in playback order and `point_xy` is a pixel of `frames[prompt_frame]`
    on the object. Frames from the prompt onward come first, then the earlier ones, backward.
    """
    # init_state() wants a directory; it only gets the first frame, so that it loads no others.
    with tempfile.TemporaryDirectory(dir=frames[0].parent.parent) as first_only:
        shutil.copy(frames[0], Path(first_only) / "00000.jpg")
        state: dict[str, Any] = predictor.init_state(first_only, offload_video_to_cpu=True)
    state["images"] = _FramesOnDemand(frames, predictor.image_size)
    state["num_frames"] = len(frames)

    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        predictor.add_new_points_or_box(
            state, frame_idx=prompt_frame, obj_id=OBJECT_ID, points=[list(point_xy)], labels=[1]
        )
        for reverse in (False, True) if prompt_frame > 0 else (False,):
            for index, _, logits in predictor.propagate_in_video(
                state, start_frame_idx=prompt_frame, reverse=reverse
            ):
                # The backward pass begins on the prompt frame, which the forward one gave.
                if not (reverse and index == prompt_frame):
                    prob = torch.sigmoid(logits[0, 0].float()).cpu().numpy()
                    yield index, np.asarray(prob, dtype=np.float32)
                _forget(predictor, state, index, prompt_frame, -1 if reverse else 1)


def _forget(
    predictor: Any, state: dict[str, Any], index: int, prompt_frame: int, step: int
) -> None:
    """Drop what no later frame reads, as StreamingTracker does, in either direction.

    Frames close to the prompt are all kept: the backward pass starts there and looks back at
    what the forward pass saw.
    """
    pointers: int = predictor.max_obj_ptrs_in_encoder
    leaving = index - step * MEMORY_FRAMES
    gone = index - step * (pointers - 1)
    # The per-object store holds views of the same tensors, so both have to let go.
    for outputs in (state["output_dict"], state["output_dict_per_obj"][0]):
        earlier: dict[int, Any] = outputs["non_cond_frame_outputs"]
        if leaving in earlier and abs(leaving - prompt_frame) > pointers:
            earlier[leaving] = {"obj_ptr": earlier[leaving]["obj_ptr"]}
        if abs(gone - prompt_frame) > pointers:
            earlier.pop(gone, None)
