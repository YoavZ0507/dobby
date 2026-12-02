"""Held-out acceptance test for the milestone 7 model comparison."""

import subprocess
import sys
import unittest


class MilesToKilometersAcceptanceTests(unittest.TestCase):
    def test_converts_a_fractional_number_of_miles(self) -> None:
        """Run the delivered converter on a fractional distance in miles.
        Require a successful exit and the expected numeric result in kilometers.
        """
        result = subprocess.run(
            [sys.executable, "-B", "converter.py", "mi-to-km", "2.5"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertAlmostEqual(float(result.stdout), 4.02336)
