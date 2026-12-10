import argparse
import logging
import sys

from cloak.app import run_live
from cloak.camera import probe_camera_properties


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cloak", description="Real-time invisibility cloak for a webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("calibrate-camera", help="print which camera properties the driver accepts")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "calibrate-camera":
        probe_camera_properties(args.camera)
        return 0
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
