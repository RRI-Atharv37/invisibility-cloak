from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.ui.overlay import draw_label

DEBUG_LAYERS = ("frame", "prob", "clean", "person", "plate_matched", "output")
HEATMAP_LAYERS = ("prob", "person")
COLUMNS = 3
ROWS = 2


def compose_debug_grid(
    layers: Mapping[str, NDArray[Any]], size: tuple[int, int]
) -> NDArray[np.uint8]:
    """Two rows of three labelled layers filling `size` (w, h).

    Float single-channel layers are probabilities in [0, 1]. A missing layer stays black.
    """
    width, height = size
    grid = np.zeros((height, width, 3), dtype=np.uint8)
    for i, name in enumerate(DEBUG_LAYERS):
        row, column = divmod(i, COLUMNS)
        left, right = column * width // COLUMNS, (column + 1) * width // COLUMNS
        top, bottom = row * height // ROWS, (row + 1) * height // ROWS
        tile = grid[top:bottom, left:right]
        layer = layers.get(name)
        if layer is not None:
            resized = cv2.resize(layer, (right - left, bottom - top), interpolation=cv2.INTER_AREA)
            tile[:] = _to_bgr(np.asarray(resized), name in HEATMAP_LAYERS)
        draw_label(tile, name if layer is not None else f"{name} (unavailable)")
    return grid


def _to_bgr(layer: NDArray[Any], heatmap: bool) -> NDArray[np.uint8]:
    if layer.ndim == 3:
        return np.asarray(layer, dtype=np.uint8)
    levels = layer if layer.dtype == np.uint8 else cv2.convertScaleAbs(layer, alpha=255)
    if heatmap:
        return np.asarray(cv2.applyColorMap(levels, cv2.COLORMAP_VIRIDIS), dtype=np.uint8)
    return np.asarray(cv2.cvtColor(levels, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
