"""Model files, downloaded on first use and kept in the user's cache."""

from pathlib import Path
from typing import Literal

# One overload mentions an unparameterised tqdm, which strict mode reports as partly unknown.
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

CACHE_DIR = Path.home() / ".cache" / "invisibility-cloak" / "models"

ModelName = Literal["selfie_landscape"]
# name: (repository, file, commit). Pinned so a changed upload cannot change behaviour.
MODELS: dict[ModelName, tuple[str, str, str]] = {
    "selfie_landscape": (
        "litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape",
        "selfie_segmenter_landscape.tflite",
        "f04c07a5598479d0b03c796c0806329e9fab4082",
    ),
}


def model_path(name: ModelName) -> Path:
    """Local path of a model. Raises OSError when it has to be downloaded and cannot be."""
    repo_id, filename, revision = MODELS[name]
    cached = CACHE_DIR / filename
    # hf_hub_download contacts the server even for a file it already has.
    if cached.is_file():
        return cached
    return Path(
        hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=CACHE_DIR)
    )
