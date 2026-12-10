"""Fills the parts of the plate that the camera never saw.

LaMa (Suvorov et al., 2022) invents plausible structure; Telea (2004), used when onnxruntime is
not installed, only smears the surrounding colours inward.
"""

# onnxruntime is only partly typed.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import logging
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.assets import model_path
from cloak.imaging import to_u8
from cloak.plate.model import Plate

log = logging.getLogger(__name__)

InpaintMethod = Literal["lama", "telea"]

# Carve/LaMa-ONNX lama_fp32.onnx: inputs "image" (N, 3, 512, 512) float32 RGB in 0..1 and "mask"
# (N, 1, 512, 512) float32 with 1 to be filled; output (N, 3, 512, 512) float32 RGB in 0..255.
LAMA_SIZE = (512, 512)
CROP_PAD_FRACTION = 0.25  # of the hole's longer side, to give LaMa surroundings to extend
CROP_MIN_PAD_PX = 64
TELEA_RADIUS_PX = 5
FEATHER_PX = 3
LARGE_HOLE_FRACTION = 0.6
ORT_ERRORS_ONLY = 3  # its warnings about graph copies are noise to a user


def inpaint_plate(plate: Plate, hole: NDArray[np.bool_], method: InpaintMethod) -> Plate:
    """A plate with the `hole` pixels filled in. Observation counts are left as they were,
    so the made-up pixels still count as never seen.
    """
    if hole.mean() > LARGE_HOLE_FRACTION:
        log.warning(
            "%.0f%% of the background was never seen; expect a poor fill. "
            "Capture the background again with more of it uncovered.",
            hole.mean() * 100,
        )
    image = to_u8(plate.image)
    # Everything unseen is hidden from the inpainter, not only the hole: the plate holds a
    # coarse stand-in there that it would otherwise copy.
    unknown: NDArray[np.bool_] = hole | (plate.observed == 0)
    filled = _lama(image, unknown, hole) if method == "lama" else None
    if filled is None:
        filled = np.asarray(
            cv2.inpaint(image, unknown.view(np.uint8), TELEA_RADIUS_PX, cv2.INPAINT_TELEA),
            dtype=np.uint8,
        )
    # Ramped inward from the hole's edge, so that no seam shows.
    depth = cv2.distanceTransform(hole.view(np.uint8), cv2.DIST_L2, 3)
    weight = np.minimum(np.asarray(depth, dtype=np.float32) / FEATHER_PX, 1.0)[..., None]
    blended = plate.image + weight * (filled.astype(np.float32) - plate.image)
    return Plate(blended.astype(np.float32), plate.observed)


def _lama(
    image: NDArray[np.uint8], unknown: NDArray[np.bool_], hole: NDArray[np.bool_]
) -> NDArray[np.uint8] | None:
    """The image with its unknown pixels around the hole filled, or None if LaMa cannot run."""
    try:
        import onnxruntime
    except ImportError:
        log.warning("LaMa needs the gpu extra (uv sync --extra gpu); filling with Telea instead")
        return None
    try:
        model = model_path("lama")
    except OSError as error:
        log.warning("could not download LaMa, filling with Telea instead: %s", error)
        return None
    # Finds the CUDA libraries that ship inside torch.
    onnxruntime.preload_dlls()
    options = onnxruntime.SessionOptions()
    options.log_severity_level = ORT_ERRORS_ONLY
    session = onnxruntime.InferenceSession(
        str(model), options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    log.info("LaMa on %s", session.get_providers()[0])

    rows, cols = _crop_around(hole)
    crop = image[rows, cols]
    missing = unknown[rows, cols]
    small = cv2.resize(crop, LAMA_SIZE, interpolation=cv2.INTER_AREA)
    rgb = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dtype=np.float32) / 255.0
    mask = cv2.resize(missing.view(np.uint8), LAMA_SIZE, interpolation=cv2.INTER_NEAREST)
    feed = {
        "image": rgb.transpose(2, 0, 1)[None],
        "mask": np.asarray(mask, dtype=np.float32)[None, None],
    }
    output = np.asarray(session.run(None, feed)[0], dtype=np.float32)[0].transpose(1, 2, 0)
    bgr = cv2.cvtColor(to_u8(np.maximum(output, 0.0)), cv2.COLOR_RGB2BGR)
    restored = cv2.resize(bgr, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)

    filled = image.copy()
    filled[rows, cols][missing] = np.asarray(restored, dtype=np.uint8)[missing]
    return filled


def _crop_around(hole: NDArray[np.bool_]) -> tuple[slice, slice]:
    """A square around the hole with room to spare, as far as the image allows."""
    x, y, width, height = cv2.boundingRect(hole.view(np.uint8))
    longer = max(width, height)
    side = longer + 2 * max(round(longer * CROP_PAD_FRACTION), CROP_MIN_PAD_PX)
    image_height, image_width = hole.shape
    crop_w, crop_h = min(side, image_width), min(side, image_height)
    left = min(max(x + width // 2 - crop_w // 2, 0), image_width - crop_w)
    top = min(max(y + height // 2 - crop_h // 2, 0), image_height - crop_h)
    return slice(top, top + crop_h), slice(left, left + crop_w)
