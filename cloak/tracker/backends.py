"""Builds the video predictor behind the any-cloth mode. Needs the gpu extra."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

# The package ships no type information.
from sam2.build_sam import (
    build_sam2_video_predictor,  # pyright: ignore[reportUnknownVariableType]
)

from cloak.assets import ModelName, model_path

# name: (config, checkpoint)
BACKEND_FILES: dict[str, tuple[ModelName, ModelName]] = {
    "edgetam": ("edgetam_config", "edgetam"),
}


@dataclass(frozen=True, slots=True)
class TrackerBackend:
    name: str
    config: str  # path of the Hydra config file
    checkpoint: Path


def load_backend(name: str, device: str) -> Any:
    """The official video predictor, downloading its files on first use."""
    config_asset, checkpoint_asset = BACKEND_FILES[name]
    backend = TrackerBackend(name, str(model_path(config_asset)), model_path(checkpoint_asset))
    config = Path(backend.config)
    # Importing sam2 points Hydra at the package's own configs; aim it at the downloaded one.
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config.parent), version_base="1.2"):
        predictor: Any = build_sam2_video_predictor(
            config.name, str(backend.checkpoint), device=device
        )
    # The builder turns on hole filling, which needs the CUDA extension we do not compile;
    # left on, it only raises a warning.
    predictor.fill_hole_area = 0
    return predictor
