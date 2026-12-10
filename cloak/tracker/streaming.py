"""Feeds a camera stream to a SAM 2-style video predictor one frame at a time.

The predictor only offers a whole-clip API: init_state() loads every frame up front and
propagate_in_video() walks through them. This builds the same inference state with room for one
frame, then makes the per-frame calls that propagate_in_video() makes, forgetting what later
frames will not read. Written against EdgeTAM at commit 7711e012; the state keys and the private
method used here can change with that pin. Needs the gpu extra.
"""

from collections import OrderedDict
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional

from cloak.imaging import PROC_SIZE
from cloak.masksource import FrameContext, MaskSource

MEMORY_FRAMES = 6  # earlier frames the model looks back at, besides the prompt frame
LOST_AREA = 0.002  # fraction of the frame
LOST_FRAMES = 15
OBJECT_ID = 1
# The normalisation of the predictor's own frame loader (sam2/utils/misc.py).
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
HYBRID_REACH_PX = 15  # how far outside the tracked shape the colour model may still count
HYBRID_FLOOR = 0.5  # so a shadowed fold the colour model misses is not cut out entirely


class StreamingTracker:
    def __init__(self, predictor: Any, device: str) -> None:
        self._predictor = predictor
        self._device = torch.device(device)
        self._mean = torch.tensor(IMAGE_MEAN, device=self._device).view(3, 1, 1)
        self._std = torch.tensor(IMAGE_STD, device=self._device).view(3, 1, 1)
        self._state: dict[str, Any] | None = None
        self._frame_idx = 0
        self._missing_frames = 0

    @property
    def lost(self) -> bool:
        return self._missing_frames >= LOST_FRAMES

    def prompt(
        self, frame_bgr: NDArray[np.uint8], point_xy_cap: tuple[int, int]
    ) -> NDArray[np.float32]:
        """Start following whatever is at the point, in the frame's own unmirrored pixels.

        Returns its probability map at processing size.
        """
        self.reset()
        height, width = frame_bgr.shape[:2]
        with torch.inference_mode(), torch.autocast(self._device.type, dtype=torch.bfloat16):
            state = self._new_state(self._preprocess(frame_bgr), height, width)
            self._predictor.add_new_points_or_box(
                state, frame_idx=0, obj_id=OBJECT_ID, points=[list(point_xy_cap)], labels=[1]
            )
            # Encodes the prompted mask into the memory that every later frame attends to.
            self._predictor.propagate_in_video_preflight(state)
            prob = self._to_proc(state["output_dict"]["cond_frame_outputs"][0]["pred_masks"])
        self._state = state
        return prob

    def track(self, frame_bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Probability map, at processing size, of the prompted object in the next frame."""
        state = self._state
        assert state is not None, "track() needs a prompt() first"
        self._frame_idx += 1
        index = self._frame_idx
        with torch.inference_mode(), torch.autocast(self._device.type, dtype=torch.bfloat16):
            state["images"] = {index: self._preprocess(frame_bgr)}
            state["num_frames"] = index + 1
            output, logits = self._predictor._run_single_frame_inference(
                inference_state=state,
                output_dict=state["output_dict"],
                frame_idx=index,
                batch_size=1,
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
            )
            earlier: dict[int, Any] = state["output_dict"]["non_cond_frame_outputs"]
            earlier[index] = output
            self._forget(earlier, index)
            prob = self._to_proc(logits)
        missing = np.count_nonzero(prob > 0.5) < LOST_AREA * prob.size
        self._missing_frames = self._missing_frames + 1 if missing else 0
        return prob

    def reset(self) -> None:
        """Drop the tracked object and hand its GPU memory back."""
        self._state = None
        self._frame_idx = 0
        self._missing_frames = 0
        torch.cuda.empty_cache()

    def _new_state(self, image: torch.Tensor, height: int, width: int) -> dict[str, Any]:
        """The keys init_state() creates, with the frames in a dict that holds only the latest."""
        return {
            "images": {0: image},
            "num_frames": 1,
            "offload_video_to_cpu": False,
            "offload_state_to_cpu": False,
            "video_height": height,
            "video_width": width,
            "device": self._device,
            "storage_device": self._device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "consolidated_frame_inds": {
                "cond_frame_outputs": set(),
                "non_cond_frame_outputs": set(),
            },
            "tracking_has_started": False,
            "frames_already_tracked": {},
        }

    def _forget(self, earlier: dict[int, Any], index: int) -> None:
        """Bound the memory held for past frames, without changing what the next frame sees.

        The next frame reads the image memory of the last MEMORY_FRAMES frames, and the much
        smaller object pointer of a few more. The prompt frame is stored elsewhere and stays.
        """
        leaving = index - MEMORY_FRAMES
        if leaving in earlier:
            earlier[leaving] = {"obj_ptr": earlier[leaving]["obj_ptr"]}
        earlier.pop(index - self._predictor.max_obj_ptrs_in_encoder + 1, None)

    def _preprocess(self, frame_bgr: NDArray[np.uint8]) -> torch.Tensor:
        size: int = self._predictor.image_size
        # Resized on the GPU: the tracker is limited by the CPU, not by the card.
        # torch annotates the argument as a bare ndarray, which strict mode calls partly unknown.
        pixels = torch.from_numpy(frame_bgr).to(self._device)  # pyright: ignore[reportUnknownMemberType]
        rgb = pixels.flip(-1).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        resized = functional.interpolate(
            rgb, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )
        return (resized[0] - self._mean) / self._std

    def _to_proc(self, logits: torch.Tensor) -> NDArray[np.float32]:
        width, height = PROC_SIZE
        # Upscaled before the sigmoid, as the predictor does: the other way round moves the edge.
        resized = functional.interpolate(
            logits.float(), size=(height, width), mode="bilinear", align_corners=False
        )
        return np.asarray(torch.sigmoid(resized)[0, 0].cpu().numpy(), dtype=np.float32)


class TrackerMaskSource:
    def __init__(self, tracker: StreamingTracker) -> None:
        self._tracker = tracker

    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        return self._tracker.track(ctx.frame.image)


class HybridMaskSource:
    """The tracked shape, trimmed by the colour model, for a plain cloth that was calibrated."""

    def __init__(self, tracked: MaskSource, colour: MaskSource) -> None:
        self._tracked = tracked
        self._colour = colour
        self._reach = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (HYBRID_REACH_PX, HYBRID_REACH_PX)
        )

    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        tracked = self._tracked.probability(ctx)
        near = cv2.dilate((tracked > 0.5).astype(np.uint8), self._reach)
        colour = np.maximum(self._colour.probability(ctx), HYBRID_FLOOR)
        return np.asarray(tracked * colour * near, dtype=np.float32)
