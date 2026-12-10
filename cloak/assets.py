"""Model files, downloaded on first use and kept in the user's cache."""

import urllib.request
from pathlib import Path
from typing import Literal

# One overload mentions an unparameterised tqdm, which strict mode reports as partly unknown.
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

CACHE_DIR = Path.home() / ".cache" / "invisibility-cloak" / "models"

ModelName = Literal["selfie_landscape", "lama", "edgetam", "edgetam_config"]
# name: (repository, file, commit). Pinned so a changed upload cannot change behaviour.
HUB_MODELS: dict[ModelName, tuple[str, str, str]] = {
    "selfie_landscape": (
        "litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape",
        "selfie_segmenter_landscape.tflite",
        "f04c07a5598479d0b03c796c0806329e9fab4082",
    ),
    "lama": ("Carve/LaMa-ONNX", "lama_fp32.onnx", "c3c0c9e468934d62e79c329e35d82dd09ff8c444"),
}
# The same commit as the edgetam package in pyproject.toml.
EDGETAM_FILES = (
    "https://github.com/facebookresearch/EdgeTAM/raw/7711e012a30a2402c4eaab637bdb00a521302c91"
)
# The config is fetched too: the package built from that commit leaves its YAML files out.
URL_MODELS: dict[ModelName, str] = {
    "edgetam": f"{EDGETAM_FILES}/checkpoints/edgetam.pt",
    "edgetam_config": f"{EDGETAM_FILES}/sam2/configs/edgetam.yaml",
}


def model_path(name: ModelName) -> Path:
    """Local path of a model. Raises OSError when it has to be downloaded and cannot be."""
    if name in URL_MODELS:
        return _from_url(URL_MODELS[name])
    repo_id, filename, revision = HUB_MODELS[name]
    cached = CACHE_DIR / filename
    # hf_hub_download contacts the server even for a file it already has.
    if cached.is_file():
        return cached
    return Path(
        hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=CACHE_DIR)
    )


def _from_url(url: str) -> Path:
    cached = CACHE_DIR / url.rsplit("/", 1)[1]
    if cached.is_file():
        return cached
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Renamed only once complete, so an interrupted download is not mistaken for the file.
    partial = cached.with_name(cached.name + ".part")
    urllib.request.urlretrieve(url, partial)
    return partial.replace(cached)
