#!/usr/bin/env python3
"""Driver: extract flash-to-bang timing from a video, then solve for yield or HOB.

  python run_analysis.py yield VIDEO --distance 1500 --distance-unc 20 --temp 0
  python run_analysis.py hob VIDEO --yield-kt 0.1 --yield-unc 0.02 --temp 0

Use --no-frames to skip saving JPEGs; --flash/--bang to override the picks.
"""
import argparse
from pathlib import Path

from extract_flash_bang import add_extract_args, extract
from flash_shock import add_solver_args, analyze, check_args


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_solver_args(ap)          # first positional: mode
    ap.add_argument("video", type=Path)
    add_extract_args(ap)
    a = ap.parse_args()
    check_args(a, ap)            # fail before the slow video decode

    print("[1/2] Extracting timing")
    timing = extract(a)
    print("[2/2] Solving")
    analyze(a, timing["dt_s"], timing["u_dt_s"])
    print("Check timing.png before using these numbers.")


if __name__ == "__main__":
    main()
