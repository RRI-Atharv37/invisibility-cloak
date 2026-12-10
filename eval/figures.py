"""Draws the figures from results.csv: a bar chart of the metrics and one frame strip per clip.

uv run --extra gpu --group eval python -m eval.figures
"""

# Matplotlib leaves the keyword arguments of savefig and others untyped.
# pyright: reportUnknownMemberType=false

import argparse
import contextlib
import csv
import itertools
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from cloak.composite.blend import composite
from cloak.gpu import probe_gpu
from cloak.imaging import CAP_SIZE, PROC_SIZE, downscale, to_u8, upscale
from eval.clips import DATA_DIR, Clip, ClipError, load_clips
from eval.methods import METHODS
from eval.run_eval import RESULTS_DIR

log = logging.getLogger("eval")

# column of results.csv: axis label
METRICS = {
    "iou_mean": "IoU (higher is better)",
    "boundary_f_mean": "Boundary F (higher is better)",
    "flicker": "Flicker, % (lower is better)",
}
STRIP_METHODS = ("hsv_v0", "classical_full", "tracker")
CHART_SIZE_IN = (9.0, 8.0)
STRIP_SIZE_IN = (12.0, 4.8)  # two rows of three 16:9 pictures
DPI = 150
BAR_WIDTH = 0.38


def plot_metrics(rows: list[dict[str, str]], clips: list[Clip], output: Path) -> None:
    """Each method's mean per metric, plain and patterned clips side by side."""
    methods = [m for m in METHODS if any(row["method"] == m for row in rows)]
    groups = [
        (label, ids)
        for label, patterned in (("plain cloth", False), ("patterned cloth", True))
        if (ids := {clip.id for clip in clips if clip.patterned == patterned})
    ]
    figure = Figure(figsize=CHART_SIZE_IN, layout="constrained")
    axes = figure.subplots(len(METRICS), sharex=True)
    x = np.arange(len(methods))
    for axis, (column, label) in zip(axes, METRICS.items(), strict=True):
        for position, (group, ids) in enumerate(groups):
            means = [
                np.mean([float(r[column]) for r in rows if r["method"] == m and r["clip"] in ids])
                for m in methods
            ]
            offset = (position - (len(groups) - 1) / 2) * BAR_WIDTH
            axis.bar(x + offset, means, BAR_WIDTH, label=group)
        axis.set_ylabel(label, fontsize=9)
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[-1].set_xticks(x, methods, rotation=30, ha="right")
    figure.savefig(output, dpi=DPI)


def plot_strip(clip: Clip, output: Path) -> None:
    """One labelled frame: the picture, its label, three methods' masks and the final look."""
    labels = clip.labels()
    if not labels:
        raise ClipError(f"{clip.id} has no labels in {clip.masks_dir}")
    # From the middle of the clip, where the cloth is likely to be moving.
    index = sorted(labels)[len(labels) // 2]
    frame = next(itertools.islice(clip.frames(), index, None))
    alphas = {method_id: _alpha_at(method_id, clip, index) for method_id in STRIP_METHODS}
    cloaked = composite(frame, clip.session().plate.image, upscale(alphas["tracker"], CAP_SIZE))
    panels: list[tuple[str, NDArray[np.uint8]]] = [
        ("original", _rgb(downscale(frame, PROC_SIZE))),
        ("label", labels[index]),
        *((method_id, to_u8(alpha * 255)) for method_id, alpha in alphas.items()),
        ("composite (tracker)", _rgb(downscale(to_u8(cloaked), PROC_SIZE))),
    ]
    figure = Figure(figsize=STRIP_SIZE_IN, layout="constrained")
    for axis, (title, image) in zip(figure.subplots(2, 3).flat, panels, strict=True):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.savefig(output, dpi=DPI)


def _alpha_at(method_id: str, clip: Clip, index: int) -> NDArray[np.float32]:
    """Runs the method up to the frame, since the later stages depend on the earlier frames."""
    with contextlib.closing(METHODS[method_id].run(clip)) as alphas:
        return next(itertools.islice(alphas, index, None))


def _rgb(bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval.figures", description="Draw the figures from the evaluation results."
    )
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder holding clips.json")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="folder holding results.csv")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    gpu = probe_gpu()
    if not gpu.available:
        log.error("the frame strips need the GPU tracker: %s", gpu.reason)
        return 1
    try:
        clips = load_clips(args.data)
        with (args.out / "results.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        scored = {row["clip"] for row in rows}
        clips = [clip for clip in clips if clip.id in scored]
        plot_metrics(rows, clips, args.out / "metrics.png")
        for clip in clips:
            plot_strip(clip, args.out / f"strip-{clip.id}.png")
            log.info("drew strip-%s.png", clip.id)
    except (ClipError, OSError) as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
