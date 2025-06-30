#!/usr/bin/env python3
"""
Convert a batch of SVG files to PNG.

Usage:
  python svg2png.py --pattern "icons/*.svg" --size 256
"""
import argparse
import glob
import os
import sys

import cairosvg

# ---------------------------------------------------------------------------

def convert(svg_path: str, size: int) -> None:
    """Convert a single SVG to a PNG of <size>x<size> pixels."""
    png_path = os.path.splitext(svg_path)[0] + ".png"
    print(f"[+] {svg_path}  ->  {png_path} ({size}x{size})")
    cairosvg.svg2png(url=svg_path,
                     write_to=png_path,
                     output_width=size,
                     output_height=size)

def main() -> None:
    parser = argparse.ArgumentParser(description="Batch SVG → PNG converter")
    parser.add_argument("-p", "--pattern", required=True,
                        help='File pattern (e.g. "icons/*.svg")')
    parser.add_argument("-s", "--size", type=int, required=True,
                        help="Output size in pixels (both width and height)")
    args = parser.parse_args()

    files = glob.glob(args.pattern, recursive=True)
    if not files:
        sys.exit(f"No files matched pattern: {args.pattern}")

    for svg_file in files:
        try:
            convert(svg_file, args.size)
        except Exception as exc:
            print(f"[!] Failed on {svg_file}: {exc}", file=sys.stderr)

if __name__ == "__main__":
    main()