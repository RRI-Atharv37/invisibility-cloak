"""Scores every method on every labelled clip.

uv run --extra gpu python -m eval.run_eval [--methods ...] [--clips ...]
"""

import argparse
import contextlib
import csv
import logging
import platform
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2
import numpy as np

from cloak.gpu import probe_gpu
from cloak.imaging import PROC_SIZE, downscale
from cloak.power import disable_power_throttling
from eval.clips import DATA_DIR, Clip, ClipError, load_clips
from eval.methods import METHODS
from eval.metrics import FlickerMeter, boundary_f, iou

log = logging.getLogger("eval")

RESULTS_DIR = Path(__file__).parent / "results"


@dataclass(frozen=True, slots=True)
class Score:
    method: str
    clip: str
    iou_mean: float
    boundary_f_mean: float
    flicker: float
    ms_per_frame: float
    device: str


def score(method_id: str, clip: Clip) -> Score:
    """Run one method over a whole clip. Timings include the method's own video decoding."""
    method = METHODS[method_id]
    labels = clip.labels()
    if not labels:
        raise ClipError(f"{clip.id} has no labels in {clip.masks_dir}")
    ious: list[float] = []
    boundaries: list[float] = []
    seconds: list[float] = []
    flicker = FlickerMeter()
    with contextlib.closing(method.run(clip)) as alphas:
        for index, image in enumerate(clip.frames()):
            start = time.perf_counter()
            alpha = next(alphas)
            seconds.append(time.perf_counter() - start)
            small = downscale(image, PROC_SIZE)
            flicker.add(np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), np.uint8), alpha)
            if index in labels:
                pred, truth = alpha >= 0.5, labels[index] > 127
                ious.append(iou(pred, truth))
                boundaries.append(boundary_f(pred, truth))
    if len(ious) < len(labels):
        raise ClipError(f"{clip.id} has labels past its last frame, {len(seconds) - 1}")
    # A whole-clip method spends its time before the first frame, so only the average means much.
    per_frame = np.mean(seconds) if method.whole_clip else np.median(seconds)
    gpu = probe_gpu().name if method.uses_gpu else None
    return Score(
        method=method_id,
        clip=clip.id,
        iou_mean=round(float(np.mean(ious)), 4),
        boundary_f_mean=round(float(np.mean(boundaries)), 4),
        flicker=round(flicker.flicker, 4),
        ms_per_frame=round(float(per_frame) * 1000, 1),
        device=gpu or platform.processor(),
    )


def summarise(scores: list[Score], clips: list[Clip]) -> str:
    """Markdown tables of each method's mean over the plain clips and the patterned ones."""
    sections = ["# Evaluation results", ""]
    for patterned, title in ((False, "Plain cloth"), (True, "Patterned cloth")):
        ids = {clip.id for clip in clips if clip.patterned == patterned}
        if not ids:
            continue
        sections += [
            f"## {title} ({len(ids)} {'clip' if len(ids) == 1 else 'clips'})",
            "",
            "| method | IoU | boundary F | flicker | ms/frame |",
            "|---|---|---|---|---|",
        ]
        for method_id, method in METHODS.items():
            rows = [s for s in scores if s.method == method_id and s.clip in ids]
            if not rows:
                continue
            flag = " *" if patterned and method.uses_colour else ""
            sections.append(
                f"| {method_id}{flag} "
                f"| {np.mean([s.iou_mean for s in rows]):.3f} "
                f"| {np.mean([s.boundary_f_mean for s in rows]):.3f} "
                f"| {np.mean([s.flicker for s in rows]):.3f} "
                f"| {np.mean([s.ms_per_frame for s in rows]):.1f} |"
            )
        sections.append("")
        if patterned:
            sections += ["\\* Matches one colour, so it is expected to fail here.", ""]
    devices = sorted({s.device for s in scores})
    sections.append(f"Devices: {'; '.join(devices)}.")
    return "\n".join(sections) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval.run_eval", description="Score every method on every labelled clip."
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--clips", nargs="+", help="clip ids (default: all)")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder holding clips.json")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="where to write results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    disable_power_throttling()
    gpu = probe_gpu()
    if not gpu.available and any(METHODS[m].uses_gpu for m in args.methods):
        log.error("the tracker methods need the GPU: %s", gpu.reason)
        return 1

    scores: list[Score] = []
    try:
        clips = load_clips(args.data, args.clips)
        for clip in clips:
            for method_id in args.methods:
                result = score(method_id, clip)
                log.info(
                    "%s %s: IoU %.3f, boundary F %.3f, flicker %.3f, %.1f ms",
                    clip.id,
                    method_id,
                    result.iou_mean,
                    result.boundary_f_mean,
                    result.flicker,
                    result.ms_per_frame,
                )
                scores.append(result)
    except ClipError as error:
        log.error("%s", error)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [field.name for field in fields(Score)])
        writer.writeheader()
        writer.writerows(asdict(s) for s in scores)
    summary = summarise(scores, clips)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
