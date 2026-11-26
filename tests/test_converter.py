import subprocess
import sys
import unittest
from pathlib import Path


CONVERTER = Path(__file__).resolve().parents[1] / "demo" / "converter.py"


class ConverterTests(unittest.TestCase):
    def assert_conversion(self, direction: str, distance: str, expected: str) -> None:
        result = subprocess.run(
            [sys.executable, str(CONVERTER), direction, distance],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), expected)

    def test_very_small_distance(self) -> None:
        self.assert_conversion("mi-to-km", "1e-100", "1.609344e-100 km")

    def test_very_large_distance(self) -> None:
        self.assert_conversion("km-to-mi", "1.609344e100", "1e+100 mi")

    def test_zero_distance(self) -> None:
        self.assert_conversion("km-to-mi", "0", "0 mi")

    def test_negative_distance(self) -> None:
        for direction in ("km-to-mi", "mi-to-km"):
            with self.subTest(direction=direction):
                result = subprocess.run(
                    [sys.executable, str(CONVERTER), direction, "-2.5"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn(
                    "Invalid input. Distance must be zero or greater.",
                    result.stderr,
                )
