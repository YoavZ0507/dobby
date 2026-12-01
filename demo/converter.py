#!/usr/bin/env python3
"""A small command-line distance converter.

Converts kilometers to miles.
Usage:
    python converter.py km-to-mi DISTANCE

Example:
    python converter.py km-to-mi 10
    6.2137119223733395
"""

from __future__ import annotations

import io
import math
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

KM_TO_MI = 1 / 1.609344


def km_to_mi(kilometers: float) -> float:
    """Convert a finite number of kilometers to miles."""
    if not math.isfinite(kilometers):
        raise ValueError("distance must be a finite number")
    return kilometers * KM_TO_MI


def main(argv: list[str] | None = None) -> int:
    """Run the command-line converter and return an exit status."""
    args = sys.argv[1:] if argv is None else argv

    if len(args) != 2 or args[0] != "km-to-mi":
        print("Usage: converter.py km-to-mi DISTANCE", file=sys.stderr)
        return 2

    try:
        kilometers = float(args[1])
        miles = km_to_mi(kilometers)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(miles)
    return 0


class ConverterTests(unittest.TestCase):
    """Tests for the converter command and conversion function."""

    def run_main(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(argv)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_km_to_mi_prints_numeric_result(self) -> None:
        status, stdout, stderr = self.run_main(["km-to-mi", "10"])

        self.assertEqual(status, 0)
        self.assertEqual(stdout, "6.2137119223733395\n")
        self.assertEqual(stderr, "")

    def test_km_to_mi_accepts_fractional_distance(self) -> None:
        status, stdout, _ = self.run_main(["km-to-mi", "5.5"])

        self.assertEqual(status, 0)
        self.assertAlmostEqual(float(stdout), 5.5 * KM_TO_MI)

    def test_km_to_mi_rejects_non_numeric_distance(self) -> None:
        status, stdout, stderr = self.run_main(["km-to-mi", "ten"])

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Error:", stderr)

    def test_km_to_mi_rejects_non_finite_distance(self) -> None:
        status, stdout, stderr = self.run_main(["km-to-mi", "nan"])

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("finite", stderr)

    def test_invalid_command_shows_usage(self) -> None:
        status, stdout, stderr = self.run_main(["mi-to-km", "10"])

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Usage:", stderr)

    def test_missing_argument_shows_usage(self) -> None:
        status, stdout, stderr = self.run_main(["km-to-mi"])

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Usage:", stderr)


if __name__ == "__main__":
    raise SystemExit(main())