"""Which cloth colour would be easiest to tell apart from this particular background."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cloak.color.chroma_model import MIN_CHROMA, ChromaModel, cloak_probability
from cloak.imaging import to_lab

# name, typical a*b* of the cloth, display colour (BGR)
CANDIDATES: tuple[tuple[str, tuple[float, float], tuple[int, int, int]], ...] = (
    ("green", (-50, 40), (60, 170, 60)),
    ("blue", (15, -55), (200, 90, 30)),
    ("red", (60, 40), (40, 40, 200)),
    ("magenta", (60, -35), (180, 60, 190)),
    ("yellow", (-5, 70), (40, 210, 230)),
    ("orange", (35, 60), (30, 130, 240)),
    ("cyan", (-35, -20), (200, 200, 40)),
    ("purple", (35, -45), (150, 50, 110)),
)
CLOTH_SIGMA = 10.0  # assumed colour spread of a plain cloth, a*b* units
CONFUSION_SIGMAS = 3.0
WORST_FRACTION = 0.02  # this much of the background looking like the cloth scores zero
GOOD_SCORE = 0.8
RISKY_SCORE = 0.4


@dataclass(frozen=True, slots=True)
class ColorAdvice:
    name: str
    bgr: tuple[int, int, int]
    score: float
    verdict: str  # "good" | "risky" | "avoid"


def rank_cloth_colors(
    plate_proc_bgr: NDArray[np.uint8], person_free: NDArray[np.bool_] | None
) -> list[ColorAdvice]:
    """Score each candidate against the coloured part of the background, best first."""
    _, ab = to_lab(plate_proc_bgr)
    background = ab.reshape(-1, 2) if person_free is None else ab[person_free]
    background = background[np.hypot(background[:, 0], background[:, 1]) >= MIN_CHROMA]

    advice: list[ColorAdvice] = []
    for name, centre, bgr in CANDIDATES:
        offset = background - np.array(centre, dtype=np.float32)
        close = (offset**2).sum(axis=1) < (CONFUSION_SIGMAS * CLOTH_SIGMA) ** 2
        fraction = float(close.mean()) if len(close) else 0.0
        score = 1.0 - min(fraction / WORST_FRACTION, 1.0)
        advice.append(ColorAdvice(name, bgr, score, _verdict(score)))
    return sorted(advice, key=lambda item: item.score, reverse=True)


def model_background_leak(
    model: ChromaModel,
    plate_proc_bgr: NDArray[np.uint8],
    person_free: NDArray[np.bool_] | None,
) -> float:
    """Fraction of the background that the calibrated model would mistake for cloth."""
    lightness, ab = to_lab(plate_proc_bgr)
    leaking = cloak_probability(lightness, ab, model) >= 0.5
    if person_free is not None:
        leaking = leaking[person_free]
    return float(leaking.mean())


def _verdict(score: float) -> str:
    if score >= GOOD_SCORE:
        return "good"
    return "risky" if score >= RISKY_SCORE else "avoid"
