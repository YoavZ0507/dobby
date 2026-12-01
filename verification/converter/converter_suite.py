"""Acceptance tests for the distance converter."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from converter import km_to_mi, main


class ConverterTests(unittest.TestCase):
    def _run_converter(self, *arguments: str) -> tuple[int, str, str]:
        """Invoke the converter's command-line entry point.
        Capture its status, standard output, and standard error.
        """
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(list(arguments))
        return status, stdout.getvalue(), stderr.getvalue()

    def test_one_mile_in_kilometers_returns_one_mile(self) -> None:
        """Convert a distance with an exact expected result.
        Check the numeric result independently of the converter's constant.
        """
        self.assertEqual(km_to_mi(1.609344), 1.0)

    def test_zero_and_fractional_distances(self) -> None:
        """Convert zero and a fractional distance.
        Check both against independently chosen expected values.
        """
        self.assertEqual(km_to_mi(0), 0.0)
        self.assertAlmostEqual(km_to_mi(5.5), 3.4175415573053367)

    def test_successful_command_prints_only_the_distance(self) -> None:
        """Run the conversion command with a valid distance.
        Expect a successful status and a numeric line on standard output.
        """
        self.assertEqual(self._run_converter("km-to-mi", "1.609344"), (0, "1.0\n", ""))

    def test_miles_to_kilometers_command_prints_only_the_distance(self) -> None:
        """Convert one mile through the new command.
        Require the exact distance on standard output and no errors.
        """
        self.assertEqual(self._run_converter("mi-to-km", "1"), (0, "1.609344\n", ""))

    def test_invalid_distances_report_errors(self) -> None:
        """Pass invalid numeric text and a non-finite number.
        Expect a usage error and an empty standard output for each input.
        """
        for value, expected_error in (("ten", "Error:"), ("nan", "finite")):
            with self.subTest(value=value):
                status, stdout, stderr = self._run_converter("km-to-mi", value)
                self.assertEqual(status, 2)
                self.assertEqual(stdout, "")
                self.assertIn(expected_error, stderr)

    def test_invalid_commands_show_usage(self) -> None:
        """Call the converter with an unknown command or a missing distance.
        Expect a usage message on standard error in both cases.
        """
        for arguments in (("unknown", "10"), ("km-to-mi",)):
            with self.subTest(arguments=arguments):
                status, stdout, stderr = self._run_converter(*arguments)
                self.assertEqual(status, 2)
                self.assertEqual(stdout, "")
                self.assertIn("Usage:", stderr)
