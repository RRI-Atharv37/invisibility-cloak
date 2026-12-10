import argparse
import logging
import sys

from cloak.app import run_live


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cloak", description="Real-time invisibility cloak for a webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
