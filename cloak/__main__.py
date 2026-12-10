import argparse
import logging
import sys
from pathlib import Path

from cloak.app import run_live
from cloak.camera import probe_camera_properties
from cloak.offline.propainter_bridge import ProPainterError
from cloak.offline.render import RenderError, RenderOptions, render_session
from cloak.offline.session import SessionError
from cloak.power import disable_power_throttling

log = logging.getLogger("cloak")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cloak", description="Real-time invisibility cloak for a webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("calibrate-camera", help="print which camera properties the driver accepts")
    render = commands.add_parser(
        "render", help="render a raw session (recorded with O) at full quality"
    )
    render.add_argument("session", type=Path, help="a recordings/session-... directory")
    render.add_argument(
        "--inpaint",
        choices=("lama", "telea", "none"),
        default="lama",
        help="how to fill background the camera never saw (default: lama)",
    )
    render.add_argument("--cinematic", action="store_true", help="add the heat-haze look")
    render.add_argument(
        "--side-by-side", action="store_true", help="put the original next to the result"
    )
    render.add_argument(
        "--propainter",
        type=Path,
        metavar="PATH",
        help="your own ProPainter folder, to fill the background with it (non-commercial licence)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "calibrate-camera":
        probe_camera_properties(args.camera)
        return 0
    if args.command == "render":
        return _render(args)
    return run_live(args)


def _render(args: argparse.Namespace) -> int:
    disable_power_throttling()
    options = RenderOptions(args.inpaint, args.cinematic, args.side_by_side, args.propainter)
    try:
        output = render_session(args.session, options)
    except (SessionError, RenderError, ProPainterError, OSError) as error:
        log.error("%s", error)
        return 1
    except RuntimeError as error:
        # torch raises its CUDA out-of-memory error as a RuntimeError subclass.
        log.error("the render stopped: %s", error)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
