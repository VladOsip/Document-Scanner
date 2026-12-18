"""Thin argparse wrapper. No image-processing logic lives here.

    scan photo.jpg --mode bw --out scan.png --report out.json --debug-dir ./debug

Exit codes: 0 scan produced, 2 invalid input, 3 --strict and overall verdict is fail.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from docscan.debug import write_debug_images
from docscan.errors import DocscanError
from docscan.factory import MODES, default_scanner
from docscan.image_io import load_image, save_image
from docscan.types import FAIL

EXIT_OK = 0
EXIT_INVALID_INPUT = 2
EXIT_STRICT_FAIL = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scan",
        description="Rectify a photo of a document or receipt and report how trustworthy it is.",
    )
    parser.add_argument("image", type=Path, help="input photo")
    parser.add_argument("--mode", default="color", metavar="MODE",
                        help=f"output mode: {' | '.join(MODES)} (default: color)")
    parser.add_argument("--out", type=Path, help="output image (default: <input>_scan.png)")
    parser.add_argument("--report", type=Path, help="write the JSON report here (default: stdout)")
    parser.add_argument("--debug-dir", type=Path, help="write intermediate images here")
    parser.add_argument("--strict", action="store_true",
                        help="exit with code 3 when the overall verdict is fail")
    parser.add_argument("--max-side", type=int, default=1000,
                        help="longest side used for detection (default: 1000)")
    return parser


def default_output_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}_scan.png")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        image = load_image(args.image)
        result = default_scanner(max_side=args.max_side).scan(image, mode=args.mode)
    except DocscanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    save_image(args.out or default_output_path(args.image), result.image)

    report_json = json.dumps(result.report.to_dict(), indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_json + "\n", encoding="utf-8")
    else:
        print(report_json)

    if args.debug_dir:
        write_debug_images(args.debug_dir, image, result)

    if args.strict and result.report.overall == FAIL:
        return EXIT_STRICT_FAIL
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
