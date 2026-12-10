"""Cloth colour as a Gaussian mixture over Lab a*b*, which leaves lightness out so that folds
and shadows keep their class."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cloak.masksource import FrameContext

DEFAULT_K_SCALE = 2.0  # standard deviations at which probability has fallen to exp(-1/2)
MAX_FIT_SAMPLES = 20_000
EM_ITERATIONS = 40
EM_TOLERANCE_PER_SAMPLE = 1e-4
COV_FLOOR = 4.0  # added to the diagonal, in squared a*b* units; covers sensor noise
KMEANS_ITERATIONS = 20
KMEANS_EPSILON = 0.5
KMEANS_ATTEMPTS = 3
MIN_CHROMA = 6.0  # below this the hue of a pixel is mostly noise
DARK_L = 20.0
MODEL_VERSION = 1
MODEL_SPACE = "lab_ab"


@dataclass(frozen=True, slots=True)
class ChromaModel:
    weights: NDArray[np.float64]  # (K,)
    means: NDArray[np.float64]  # (K, 2) a*, b* in true units
    covs: NDArray[np.float64]  # (K, 2, 2)
    k_scale: float = DEFAULT_K_SCALE


def fit_chroma_model(
    samples_ab: NDArray[np.float32], max_k: int = 3, rng: np.random.Generator | None = None
) -> ChromaModel:
    """Fit 1..max_k components by EM to (N, 2) samples and keep the lowest-BIC mixture."""
    if rng is None:
        rng = np.random.default_rng(0)
    if len(samples_ab) > MAX_FIT_SAMPLES:
        samples_ab = samples_ab[rng.choice(len(samples_ab), MAX_FIT_SAMPLES, replace=False)]
    samples = np.ascontiguousarray(samples_ab, dtype=np.float32)
    cv2.setRNGSeed(int(rng.integers(2**31)))

    best: ChromaModel | None = None
    best_bic = np.inf
    for k in range(1, max_k + 1):
        model, log_likelihood = _fit_mixture(samples, k)
        free_parameters = 6 * k - 1
        bic = -2.0 * log_likelihood + free_parameters * np.log(len(samples))
        if bic < best_bic:
            best, best_bic = model, bic
    assert best is not None
    return best


def _fit_mixture(samples: NDArray[np.float32], k: int) -> tuple[ChromaModel, float]:
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        KMEANS_ITERATIONS,
        KMEANS_EPSILON,
    )
    # The stubs require an array for bestLabels, but OpenCV only reads it with USE_INITIAL_LABELS.
    unused_labels = np.zeros((len(samples), 1), dtype=np.int32)
    _, labels, _ = cv2.kmeans(
        samples, k, unused_labels, criteria, KMEANS_ATTEMPTS, cv2.KMEANS_PP_CENTERS
    )
    x = samples.astype(np.float64)
    responsibilities = np.eye(k)[np.asarray(labels, dtype=np.intp).ravel()]
    model = _maximise(x, responsibilities)

    previous = -np.inf
    log_likelihood = previous
    for _ in range(EM_ITERATIONS):
        log_joint = _log_joint(x, model)
        peak = log_joint.max(axis=1, keepdims=True)
        log_total = peak + np.log(np.exp(log_joint - peak).sum(axis=1, keepdims=True))
        log_likelihood = float(log_total.sum())
        if abs(log_likelihood - previous) < EM_TOLERANCE_PER_SAMPLE * len(x):
            break
        previous = log_likelihood
        model = _maximise(x, np.exp(log_joint - log_total))
    return model, log_likelihood


def _maximise(x: NDArray[np.float64], responsibilities: NDArray[np.float64]) -> ChromaModel:
    counts = responsibilities.sum(axis=0) + 1e-9  # a component can end up owning nothing
    means = (responsibilities.T @ x) / counts[:, None]
    covs = np.empty((len(counts), 2, 2))
    for k, mean in enumerate(means):
        centred = x - mean
        covs[k] = (responsibilities[:, k, None] * centred).T @ centred / counts[k]
    covs += COV_FLOOR * np.eye(2)
    return ChromaModel(counts / counts.sum(), means, covs)


def _log_joint(x: NDArray[np.float64], model: ChromaModel) -> NDArray[np.float64]:
    """log(w_k N(x_n | mu_k, cov_k)) as an (N, K) array."""
    centred = x[:, None, :] - model.means[None, :, :]
    d2 = np.einsum("nki,kij,nkj->nk", centred, np.linalg.inv(model.covs), centred)
    log_det = np.log(np.linalg.det(model.covs))
    return np.log(model.weights) - 0.5 * (d2 + log_det) - np.log(2.0 * np.pi)


def cloak_probability(
    lab_L: NDArray[np.float32], lab_ab: NDArray[np.float32], model: ChromaModel
) -> NDArray[np.float32]:
    """Per-pixel likelihood in [0, 1] from the Mahalanobis distance to the nearest component.

    The largest component is used, not the weighted density, so that a threshold means the same
    thing for every fitted model.
    """
    a, b = lab_ab[..., 0], lab_ab[..., 1]
    nearest = np.full(lab_L.shape, np.inf, dtype=np.float32)
    for mean, inverse in zip(
        model.means, np.linalg.inv(model.covs).astype(np.float32), strict=True
    ):
        da = a - np.float32(mean[0])
        db = b - np.float32(mean[1])
        d2 = da * (inverse[0, 0] * da + 2 * inverse[0, 1] * db) + inverse[1, 1] * db * db
        np.minimum(nearest, d2, out=nearest)
    probability = np.exp(nearest * np.float32(-0.5 / model.k_scale**2))
    # Dark neutral pixels carry no colour evidence either way.
    probability[(a * a + b * b < MIN_CHROMA**2) & (lab_L < DARK_L)] = 0.0
    return probability


def hue_direction(model: ChromaModel) -> NDArray[np.float64] | None:
    """Unit a*b* vector toward the cloth's dominant colour; None for a colourless cloth."""
    mean: NDArray[np.float64] = model.means[int(np.argmax(model.weights))]
    chroma = float(np.hypot(mean[0], mean[1]))
    return mean / chroma if chroma >= MIN_CHROMA else None


def model_to_json(model: ChromaModel) -> dict[str, Any]:
    components = [
        {"weight": float(weight), "mean": mean.tolist(), "cov": cov.tolist()}
        for weight, mean, cov in zip(model.weights, model.means, model.covs, strict=True)
    ]
    return {
        "version": MODEL_VERSION,
        "space": MODEL_SPACE,
        "k_scale": model.k_scale,
        "components": components,
    }


def model_from_json(document: dict[str, Any]) -> ChromaModel:
    """Raises ValueError or KeyError if the document is not a colour model."""
    if document["version"] != MODEL_VERSION or document["space"] != MODEL_SPACE:
        raise ValueError("unsupported colour model format")
    components = document["components"]
    return ChromaModel(
        np.array([c["weight"] for c in components], dtype=np.float64),
        np.array([c["mean"] for c in components], dtype=np.float64),
        np.array([c["cov"] for c in components], dtype=np.float64),
        float(document["k_scale"]),
    )


def save_model(model: ChromaModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model_to_json(model)), encoding="utf-8")


def load_model(path: Path) -> ChromaModel:
    """Read a saved model. Raises ValueError or KeyError if the file is not one."""
    return model_from_json(json.loads(path.read_text(encoding="utf-8")))


class ChromaMaskSource:
    """cloak_probability by table lookup, several times faster than evaluating it every frame.

    Lab from 8-bit video has integer a* and b* in -128..127, so a 256 x 256 table is exact.
    """

    def __init__(self, model: ChromaModel) -> None:
        values = np.arange(-128, 128, dtype=np.float32)
        a, b = np.meshgrid(values, values)
        every_ab = np.stack([a, b], axis=-1)
        self._lit = cloak_probability(np.full(a.shape, 100.0, np.float32), every_ab, model)
        self._dark = cloak_probability(np.zeros(a.shape, np.float32), every_ab, model)

    def probability(self, ctx: FrameContext) -> NDArray[np.float32]:
        # Table columns are a*, rows are b*.
        x, y = cv2.split(ctx.lab_ab + np.float32(128.0))
        probability = np.array(cv2.remap(self._lit, x, y, cv2.INTER_NEAREST), dtype=np.float32)
        dark = cv2.remap(self._dark, x, y, cv2.INTER_NEAREST)
        np.copyto(probability, dark, where=ctx.lab_L < DARK_L)
        return probability
