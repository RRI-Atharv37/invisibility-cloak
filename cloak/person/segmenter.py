# mediapipe ships without type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from cloak.imaging import PROC_SIZE, downscale, upscale

INPUT_SIZE: tuple[int, int] = (256, 144)  # (w, h) of the landscape selfie model


class PersonModelError(Exception):
    """The segmentation model could not be loaded."""


class PersonSegmenter:
    """MediaPipe selfie segmentation: how likely each pixel is to belong to a person."""

    def __init__(self, model: Path) -> None:
        vision = mp.tasks.vision
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        try:
            self._segmenter = vision.ImageSegmenter.create_from_options(options)
        except (OSError, RuntimeError, ValueError) as error:
            raise PersonModelError(f"could not load {model}: {error}") from error

    def segment(self, frame_bgr_cap: NDArray[np.uint8], t_ms: int) -> NDArray[np.float32]:
        """Person probability at processing size. `t_ms` must increase on every call."""
        small = downscale(frame_bgr_cap, INPUT_SIZE)
        rgb = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        masks = self._segmenter.segment_for_video(image, t_ms).confidence_masks
        assert masks is not None  # requested in the options
        # This model has a single output channel, which is the person.
        return np.asarray(upscale(masks[0].numpy_view(), PROC_SIZE), dtype=np.float32)

    def close(self) -> None:
        self._segmenter.close()
