"""THOR Day 2 - tests for the console side of demos/day2_build.py.

Concept: the approval prompt is a security boundary, so what it shows and which
answers it accepts are pinned down here.

Design rules: no network and no real console; `input` is always mocked.
"""
import unittest
from unittest import mock

from demos import day2_build as demo


class ConsoleTests(unittest.TestCase):
    def test_only_yes_approves(self):
        for answer, want in (("y", True), (" YES ", True), ("", False), ("n", False),
                             ("yeah", False), ("yes please", False)):
            with self.subTest(answer=answer), mock.patch("builtins.input", return_value=answer):
                self.assertIs(demo.ask_user({"name": "bash", "args": {}}, "why"), want)

    def test_no_console_refuses(self):
        with mock.patch("builtins.input", side_effect=EOFError):
            self.assertIs(demo.ask_user({"name": "bash", "args": {}}, "why"), False)

    def test_untrusted_text_cannot_control_the_terminal(self):
        shown = demo.visible("rm x\r\x1b[2Kls\u202e\nAPPROVE? é")
        self.assertEqual(shown, "  | rm x\\r\\x1b[2Kls\\u202e\n  | APPROVE? é")

    def test_dry_run_reports_failure(self):
        code, output = demo.dry_run("ls", ".", {}, 1)
        self.assertNotEqual(code, 0)
        self.assertIn("NOT executed", output)


if __name__ == "__main__":
    unittest.main()
