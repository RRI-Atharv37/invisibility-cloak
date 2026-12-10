"""Hands a render to a ProPainter checkout that the user installed.

ProPainter is under the S-Lab License 1.0, which allows non-commercial use only, so none of it is
shipped or downloaded here. It runs as a separate process.
"""

import logging
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

SCRIPT = "inference_propainter.py"
# At 720p ProPainter needs far more video memory than a laptop card has; only the pixels under
# the cloak are taken from its output, so the rest of the picture keeps full resolution.
PROCESS_SIZE = (640, 360)
SUBVIDEO_FRAMES = 50
LICENCE_NOTICE = (
    "ProPainter is licensed under the S-Lab License 1.0: non-commercial use only. "
    "See the LICENSE file in its folder."
)


class ProPainterError(Exception):
    """ProPainter is not there, or it failed."""


def find_propainter(propainter_root: Path) -> Path:
    """The inference script. Raises ProPainterError if the folder does not have it."""
    script = propainter_root / SCRIPT
    if not script.is_file():
        raise ProPainterError(
            f"no {SCRIPT} in {propainter_root}. Clone https://github.com/sczhou/ProPainter, "
            "install its requirements, and pass that folder to --propainter."
        )
    return script.resolve()


def run_propainter(frames_dir: Path, masks_dir: Path, out_dir: Path, propainter_root: Path) -> Path:
    """Inpaint the masked pixels of every frame. Returns the folder of resulting PNGs.

    Both input folders must hold only images, named so that they sort in playback order.
    """
    script = find_propainter(propainter_root)
    width, height = PROCESS_SIZE
    command = [
        str(_interpreter(script.parent)),
        str(script),
        "--video",
        str(frames_dir.resolve()),
        "--mask",
        str(masks_dir.resolve()),
        "--output",
        str(out_dir.resolve()),
        "--width",
        str(width),
        "--height",
        str(height),
        "--subvideo_length",
        str(SUBVIDEO_FRAMES),
        "--fp16",
        "--save_frames",
    ]
    log.warning(LICENCE_NOTICE)
    # Run from its own folder, where it keeps (and on first use downloads) its weights.
    finished = subprocess.run(command, cwd=script.parent, check=False)
    if finished.returncode != 0:
        raise ProPainterError(f"ProPainter exited with code {finished.returncode}; see above")
    frames = out_dir / frames_dir.name / "frames"
    if not frames.is_dir():
        raise ProPainterError(f"ProPainter finished but wrote no frames to {frames}")
    return frames


def _interpreter(root: Path) -> Path:
    """ProPainter's own virtual environment if it has one, else the one running this."""
    for name in (".venv", "venv"):
        for relative in ("Scripts/python.exe", "bin/python"):
            candidate = root / name / relative
            if candidate.is_file():
                return candidate
    return Path(sys.executable)
