"""Time one promptable video tracker on a clip, from a single point on the first frame.

Run with the interpreter of the matching environment (see bench/README.md).
"""

# pyright: standard

import argparse
import csv
import importlib
import logging
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

log = logging.getLogger("tracker_fps")

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
CSV_PATH = RESULTS_DIR / "tracker_fps.csv"
MAX_FRAMES = 300
JPEG_QUALITY = 95
OVERLAY_OPACITY = 0.5
OVERLAY_BGR = (0, 0, 255)


@dataclass(frozen=True, slots=True)
class Tracker:
    module: str
    builder: str
    config: str
    checkpoint: str
    overrides: tuple[str, ...] = ()


TRACKERS = {
    "edgetam": Tracker(
        "sam2.build_sam", "build_sam2_video_predictor", "configs/edgetam.yaml", "edgetam.pt"
    ),
    "efficienttam_s": Tracker(
        "efficient_track_anything.build_efficienttam",
        "build_efficienttam_video_predictor",
        "configs/efficienttam/efficienttam_s.yaml",
        "efficienttam_s.pt",
        # Its config compiles the image encoder, which needs Triton (not available on Windows).
        # The other two run uncompiled, so this also keeps the comparison even.
        ("++model.compile_image_encoder=False",),
    ),
    "sam21_tiny": Tracker(
        "sam2.build_sam",
        "build_sam2_video_predictor",
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        "sam2.1_hiera_tiny.pt",
    ),
}


def extract_frames(clip: Path, directory: Path) -> tuple[int, float]:
    """Write up to MAX_FRAMES as 00000.jpg onwards. Returns the count and the clip's frame rate."""
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {clip}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    while count < MAX_FRAMES:
        ok, frame = capture.read()
        if not ok:
            break
        path = directory / f"{count:05d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise SystemExit(f"cannot write {path}")
        count += 1
    capture.release()
    if count < 2:
        raise SystemExit(f"{clip} has fewer than two frames")
    return count, fps


def track(
    tracker: Tracker, checkpoint: Path, frames_dir: Path, point: tuple[float, float]
) -> tuple[float, list[float], list[NDArray[np.bool_]]]:
    """Returns init seconds, milliseconds per propagated frame, and one mask per frame."""
    build = getattr(importlib.import_module(tracker.module), tracker.builder)
    predictor = build(
        tracker.config,
        str(checkpoint),
        device="cuda",
        hydra_overrides_extra=list(tracker.overrides),
    )
    frame_ms: list[float] = []
    masks: list[NDArray[np.bool_]] = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        started = time.perf_counter()
        # Frames stay in system memory and are uploaded one at a time, as a live camera would;
        # preloading 300 frames at 1024x1024 would take about 3.8 of the card's 8 GB.
        state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        torch.cuda.synchronize()
        init_s = time.perf_counter() - started

        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=np.array([point], np.float32),
            labels=np.array([1], np.int32),
        )
        torch.cuda.synchronize()
        last = time.perf_counter()
        for index, _, logits in predictor.propagate_in_video(state):
            torch.cuda.synchronize()
            # Frame 0 was already segmented by the prompt, so its time says nothing.
            if index > 0:
                frame_ms.append((time.perf_counter() - last) * 1000)
            masks.append((logits[0, 0] > 0).cpu().numpy())
            torch.cuda.synchronize()
            last = time.perf_counter()
    return init_s, frame_ms, masks


def write_overlay(path: Path, frames_dir: Path, masks: list[NDArray[np.bool_]], fps: float) -> None:
    writer = None
    for index, mask in enumerate(masks):
        frame = cv2.imread(str(frames_dir / f"{index:05d}.jpg"))
        assert frame is not None  # written by extract_frames
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                raise SystemExit(f"cannot write {path}")
        tint = np.array(OVERLAY_BGR, np.float32)
        blended = frame[mask] * (1 - OVERLAY_OPACITY) + tint * OVERLAY_OPACITY
        frame[mask] = blended.astype(np.uint8)
        writer.write(frame)
    assert writer is not None  # extract_frames guarantees at least two frames
    writer.release()


def append_row(row: dict[str, str]) -> None:
    new_file = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Time a video tracker on a clip.")
    parser.add_argument("--model", choices=TRACKERS, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument(
        "--point",
        type=float,
        nargs=2,
        required=True,
        metavar=("X", "Y"),
        help="pixel on the object to track, in the first frame",
    )
    parser.add_argument("--verbose", action="store_true", help="log the mask area of every frame")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this environment")
    gpu = torch.cuda.get_device_name()
    log.info(
        "%s, capability %s, torch %s", gpu, torch.cuda.get_device_capability(), torch.__version__
    )

    tracker = TRACKERS[args.model]
    env_dir = BENCH_DIR / "envs" / args.model
    commit = subprocess.run(
        ["git", "-C", str(env_dir / "src"), "rev-parse", "--short=12", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    RESULTS_DIR.mkdir(exist_ok=True)
    overlay = RESULTS_DIR / f"{args.model}-overlay.mp4"
    with tempfile.TemporaryDirectory() as temp:
        frames_dir = Path(temp)
        count, fps = extract_frames(args.clip, frames_dir)
        init_s, frame_ms, masks = track(
            tracker, env_dir / "ckpt" / tracker.checkpoint, frames_dir, tuple(args.point)
        )
        write_overlay(overlay, frames_dir, masks, fps)

    median_ms = float(np.median(frame_ms))
    p90_ms = float(np.percentile(frame_ms, 90))
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    areas = [float(mask.mean()) for mask in masks]
    for index, area in enumerate(areas):
        log.debug("frame %3d: mask covers %.1f %%", index, area * 100)
    log.info(
        "%s: init %.1f s, median %.1f ms, p90 %.1f ms, peak %.2f GB",
        args.model,
        init_s,
        median_ms,
        p90_ms,
        peak_gb,
    )
    log.info(
        "mask area %.1f %% first, %.1f %% median, %.1f-%.1f %% range, empty on %d of %d frames",
        areas[0] * 100,
        float(np.median(areas)) * 100,
        min(areas) * 100,
        max(areas) * 100,
        sum(area == 0 for area in areas),
        count,
    )
    append_row(
        {
            "model": args.model,
            "commit": commit,
            "gpu": gpu,
            "torch": torch.__version__,
            "frames": str(count),
            "init_s": f"{init_s:.2f}",
            "median_ms": f"{median_ms:.1f}",
            "p90_ms": f"{p90_ms:.1f}",
            "peak_vram_gb": f"{peak_gb:.2f}",
            "clip": args.clip.name,
        }
    )
    log.info("overlay: %s", overlay)


if __name__ == "__main__":
    main()
