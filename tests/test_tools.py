"""THOR Day 2 - tests for THOR/tools.py.

Concept: each tool runs for real against a throwaway directory, so these tests
pin down what the model sees on success, on failure and at every size limit.

Design rules: no network; `bash` commands stay inside the temporary directory.
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from THOR import tools

PYTHON = Path(sys.executable).as_posix()


def link_dir(link: Path, target: Path) -> None:
    """Create a directory link: a junction on Windows (needs no privileges)."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


class ToolDecoratorTests(unittest.TestCase):
    def setUp(self):
        @tools.tool("Join things", a="first", b="second")
        def join(a, b="x"):
            return a + b
        self.join = join

    def test_spec(self):
        self.assertEqual(self.join.name, "join")
        self.assertEqual(self.join.spec, {"schema": {
            "name": "join", "description": "Join things", "parameters": {
                "type": "OBJECT",
                "properties": {"a": {"type": "STRING", "description": "first"},
                               "b": {"type": "STRING", "description": "second"}},
                "required": ["a"]}}})

    def test_mismatched_params_raise_at_definition(self):
        for params in ({}, {"a": "x", "typo": "y"}):
            with self.subTest(params=params), self.assertRaises(TypeError):
                tools.tool("d", **params)(lambda a: a)

    def test_numbers_become_strings(self):
        self.assertEqual(self.join.run(a=1, b=2.0), "12")
        self.assertEqual(self.join.run(a=1.5), "1.5x")

    def test_bad_arguments_rejected(self):
        for args, word in (({}, "missing"), ({"a": "1", "z": "2"}, "unknown"),
                           ({"a": ["1"]}, "string"), ({"a": True}, "string"),
                           ({"a": None}, "string")):
            with self.subTest(args=args), self.assertRaisesRegex(TypeError, word):
                self.join.run(**args)


class Workspace(unittest.TestCase):
    """Base class: core tools over `outer/work`, so siblings can be tested."""

    execute = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.outer = Path(os.path.realpath(tmp.name))
        self.work = self.outer / "work"
        self.work.mkdir()
        self.tools = {t.name: t for t in tools.core_tools(str(self.work), self.execute)}

    def put(self, path: str, data="") -> Path:
        target = self.work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return target

    def run_tool(self, tool, **args):
        return self.tools[tool].run(**args)


class PathTests(Workspace):
    def test_six_tools(self):
        self.assertEqual(list(self.tools), ["read_file", "write_file", "edit_file",
                                            "bash", "list_files", "grep"])

    def test_escapes_blocked_for_every_path_tool(self):
        (self.outer / "work-evil").mkdir()
        (self.outer / "work-evil" / "x").write_text("secret")
        absolute = str(self.outer / "work-evil" / "x")
        for path in ("../../etc/passwd", "../work-evil/x", absolute, "a/../../x"):
            for name, extra in (("read_file", {}), ("write_file", {"content": "c"}),
                                ("edit_file", {"old": "secret", "new": "n"})):
                with self.subTest(path=path, tool=name):
                    with self.assertRaises(PermissionError) as ctx:
                        self.run_tool(name, path=path, **extra)
                    self.assertEqual(str(ctx.exception),
                                     f"{path!r} escapes the working directory")
        self.assertEqual((self.outer / "work-evil" / "x").read_text(), "secret")

    def test_absolute_path_inside_is_allowed(self):
        self.assertEqual(self.run_tool("read_file", path=str(self.put("a.txt", "hi"))), "1\thi")

    def test_links_cannot_escape(self):
        outside = self.outer / "outside"
        outside.mkdir()
        (outside / "s.txt").write_text("needle")
        link_dir(self.work / "link", outside)
        with self.assertRaises(PermissionError):
            self.run_tool("read_file", path="link/s.txt")
        with self.assertRaises(PermissionError):
            self.run_tool("write_file", path="link/new.txt", content="x")
        self.assertEqual(self.run_tool("list_files"), "(no files match)")
        self.assertEqual(self.run_tool("grep", regex="needle"), "(no matches)")

    def test_secret_files_refused(self):
        for path in (".env", ".ENV", "sub/.env.local", "a.pem", "b.key", "id_rsa",
                     "id_ed25519.pub", "thor-key.sh"):
            self.put(path, "needle")
            with self.subTest(path=path), self.assertRaisesRegex(PermissionError, "secret"):
                self.run_tool("read_file", path=path)
        with self.assertRaises(PermissionError):
            self.run_tool("write_file", path=".env", content="x")
        self.put(".env.example", "needle")
        self.assertEqual(self.run_tool("read_file", path=".env.example"), "1\tneedle")
        self.assertEqual(self.run_tool("grep", regex="needle"), ".env.example:1: needle")

    def test_git_directory_is_read_only(self):
        self.put(".git/config", "a")
        self.assertEqual(self.run_tool("read_file", path=".git/config"), "1\ta")
        with self.assertRaisesRegex(PermissionError, "git"):
            self.run_tool("write_file", path=".git/hooks/pre-commit", content="x")
        with self.assertRaisesRegex(PermissionError, "git"):
            self.run_tool("edit_file", path=".git/config", old="a", new="b")

    @unittest.skipUnless(os.name == "nt", "Windows path tricks")
    def test_windows_aliases_refused(self):
        self.put(".env", "secret")
        for path in (".env::$DATA", "a.txt:hidden", ".env.", ".env "):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                self.run_tool("read_file", path=path)
            with self.subTest(path=path), self.assertRaises(PermissionError):
                self.run_tool("write_file", path=path, content="x")
        with self.assertRaises(OSError):  # a device name is never opened as a file
            self.run_tool("read_file", path="NUL")
        with self.assertRaises(OSError):
            self.run_tool("write_file", path="NUL", content="x")


class FileToolTests(Workspace):
    def test_read_numbers_lines(self):
        self.put("a.txt", "one\r\ntwo\n\nfour é\n")
        self.assertEqual(self.run_tool("read_file", path="a.txt"), "1\tone\n2\ttwo\n3\t\n4\tfour é")
        self.assertEqual(self.run_tool("read_file", path="a.txt", offset="4"), "4\tfour é")

    def test_read_line_limit_and_continue(self):
        self.put("big.txt", "".join(f"L{i}\n" for i in range(1, 4003)))
        out = self.run_tool("read_file", path="big.txt").split("\n")
        self.assertEqual(len(out), 4001)
        self.assertEqual(out[3999], "4000\tL4000")
        self.assertIn("4002", out[4000])
        self.assertIn("offset=4001", out[4000])
        self.assertEqual(self.run_tool("read_file", path="big.txt", offset="4001"),
                         "4001\tL4001\n4002\tL4002")

    def test_read_character_limit_always_advances(self):
        self.put("wide.txt", "x" * 150_000 + "\nsecond\n")
        out = self.run_tool("read_file", path="wide.txt")
        self.assertLess(len(out), 100_300)
        self.assertIn("offset=2", out)
        self.assertEqual(self.run_tool("read_file", path="wide.txt", offset="2"), "2\tsecond")

    def test_read_errors(self):
        self.put("bin", b"\x00\x01")
        self.put("latin", b"caf\xe9")
        self.put("empty", "")
        for path in ("bin", "latin"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "binary"):
                self.run_tool("read_file", path=path)
        with self.assertRaises(FileNotFoundError):
            self.run_tool("read_file", path="missing")
        self.assertEqual(self.run_tool("read_file", path="empty"), "(empty file)")
        self.put("a", "x")
        for offset in ("0", "-1", "two", "9"):
            with self.subTest(offset=offset):
                self.assertTrue(self.run_tool("read_file", path="a", offset=offset)
                                .startswith("ERROR"))

    def test_write_creates_parents(self):
        self.assertEqual(self.run_tool("write_file", path="a/b/c.txt", content="é\n"),
                         "Wrote 2 chars to a/b/c.txt")
        self.assertEqual((self.work / "a/b/c.txt").read_bytes(), "é\n".encode())

    def test_write_keeps_existing_line_endings(self):
        f = self.put("w.txt", "a\r\nb\r\n")
        self.run_tool("write_file", path="w.txt", content="c\nd\n")
        self.assertEqual(f.read_bytes(), b"c\r\nd\r\n")

    def test_failed_write_leaves_original(self):
        f = self.put("a.txt", "original")
        with mock.patch("THOR.tools.os.replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.run_tool("write_file", path="a.txt", content="new")
        self.assertEqual(f.read_text(), "original")
        self.assertEqual(os.listdir(self.work), ["a.txt"])

    def test_edit(self):
        f = self.put("a.txt", "one two two")
        self.assertEqual(self.run_tool("edit_file", path="a.txt", old="one", new=r"\1"),
                         "Edited a.txt")
        self.assertEqual(f.read_text(), r"\1 two two")
        self.assertEqual(self.run_tool("edit_file", path="a.txt", old="nope", new="x"),
                         "ERROR: snippet not found — read the file and copy it exactly")
        self.assertEqual(self.run_tool("edit_file", path="a.txt", old="two", new="x"),
                         "ERROR: snippet appears 2 times — include more context to make it unique")
        self.assertTrue(self.run_tool("edit_file", path="a.txt", old="", new="x")
                        .startswith("ERROR"))
        self.assertEqual(f.read_text(), r"\1 two two")

    def test_edit_counts_overlapping_matches(self):
        self.put("a.txt", "aaa")
        self.assertIn("2 times", self.run_tool("edit_file", path="a.txt", old="aa", new="b"))

    def test_edit_crlf_changes_only_the_snippet(self):
        f = self.put("a.txt", "a\r\nb\r\nc\nd\r\n")
        self.assertEqual(self.run_tool("edit_file", path="a.txt", old="a\nb\n", new="a\nB\n+\n"),
                         "Edited a.txt")
        self.assertEqual(f.read_bytes(), b"a\r\nB\r\n+\r\nc\nd\r\n")


class SearchTests(Workspace):
    def test_list_files(self):
        for p in ("top.py", "src/a.py", "src/deep/b.py", "src/c.txt", ".git/x", "node_modules/x",
                  "src/__pycache__/x", ".venv/x"):
            self.put(p)
        cases = {"**/*": ["src/a.py", "src/c.txt", "src/deep/b.py", "top.py"],
                 "*.py": ["src/a.py", "src/deep/b.py", "top.py"],
                 "**/*.py": ["src/a.py", "src/deep/b.py", "top.py"],
                 "src/**/*.py": ["src/a.py", "src/deep/b.py"],
                 "a.py": ["src/a.py"]}
        for pattern, want in cases.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(self.run_tool("list_files", pattern=pattern).split("\n"), want)
        self.assertEqual(self.run_tool("list_files").split("\n"), cases["**/*"])

    def test_list_cap(self):
        for i in range(503):
            self.put(f"f{i:03}")
        out = self.run_tool("list_files").split("\n")
        self.assertEqual((len(out), out[499], out[500]), (501, "f499", "and 3 more"))

    def test_grep(self):
        self.put("src/a.py", "x = 1\r\nneedle here\n")
        self.put("b.txt", "needle " + "y" * 500)
        self.put("bin", b"needle\x00")
        self.put("huge.txt", "needle" + "z" * 1_000_001)
        self.put(".git/x", "needle")
        out = self.run_tool("grep", regex="need.e").split("\n")
        self.assertEqual(out, ["b.txt:1: " + ("needle " + "y" * 500)[:200],
                               "src/a.py:2: needle here"])
        self.assertEqual(self.run_tool("grep", regex="needle", pattern="*.py"),
                         "src/a.py:2: needle here")

    def test_grep_cap_and_bad_regex(self):
        self.put("exact", "hit\n" * 200)
        self.assertEqual(len(self.run_tool("grep", regex="hit").split("\n")), 200)
        self.put("more", "hit\n")
        out = self.run_tool("grep", regex="hit").split("\n")
        self.assertEqual(len(out), 201)
        self.assertIn("more", out[200])
        self.assertTrue(self.run_tool("grep", regex="(").startswith("ERROR: invalid regex"))


class BashFormattingTests(Workspace):
    """What `bash` reports, using a fake `execute` that starts no process."""

    def execute(self, command, cwd, env, timeout):
        self.seen = (command, cwd, env, timeout)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def test_results(self):
        for result, want in (((0, "hi\n"), "hi\n"), ((0, ""), "(exit 0, no output)"),
                             ((3, ""), "(exit 3, no output)"), ((3, "bad\n"), "bad\n(exit 3)"),
                             ((3, "bad"), "bad\n(exit 3)"),
                             (TimeoutError(), "ERROR: timed out after 120s")):
            with self.subTest(result=result):
                self.result = result
                self.assertEqual(self.run_tool("bash", command="c"), want)
        self.assertEqual(self.seen[0], "c")
        self.assertEqual(self.seen[1], str(self.work))
        self.assertEqual(self.seen[3], 120)

    def test_long_output_truncated(self):
        self.result = (1, "a" * 6000 + "MIDDLE" + "b" * 6000)
        out = self.run_tool("bash", command="c")
        self.assertTrue(out.startswith("a" * 6000 + "\n"))
        self.assertTrue(out.endswith("b" * 6000 + "\n(exit 1)"))
        self.assertIn("6 characters truncated", out)
        self.assertNotIn("MIDDLE", out)

    def test_timeout_argument(self):
        self.result = (0, "ok")
        for bad in ("0", "601", "-1", "soon", "1.5"):
            with self.subTest(bad=bad):
                self.assertTrue(self.run_tool("bash", command="c", timeout=bad)
                                .startswith("ERROR: timeout"))
        self.run_tool("bash", command="c", timeout=600)
        self.assertEqual(self.seen[3], 600)


class RealBashTests(Workspace):
    def test_runs_real_bash_in_workdir(self):
        out = self.run_tool("bash", command="[[ -n $BASH_VERSION ]] && echo bash > made.txt; "
                                            "cat made.txt; echo err >&2; (exit 4)")
        self.assertEqual(out, "bash\nerr\n(exit 4)")
        self.assertTrue((self.work / "made.txt").is_file())

    def test_command_text_arrives_unchanged(self):
        self.assertEqual(self.run_tool("bash", command=r"""printf '%s|' 'a\\\\b' "it's" '"é"'"""),
                         r"""a\\\\b|it's|"é"|""")

    def test_api_key_never_reaches_child(self):
        with mock.patch.dict(os.environ, {"THOR_API_KEY": "sekret-1", "GEMINI_API_KEY": "sekret-2",
                                          "MY_OTHER": "sekret-3"}):
            shell = self.run_tool("bash", command="env; set")
            child = self.run_tool("bash", command=f'"{PYTHON}" -c "import os; print(dict(os.environ))"')
        self.assertIn("PATH", child)
        self.assertNotIn("sekret", shell + child)

    def test_home_is_workdir(self):
        self.run_tool("bash", command="echo x > ~/at-home")
        self.assertTrue((self.work / "at-home").is_file())

    def test_no_stdin(self):
        self.assertEqual(self.run_tool("bash", command="cat", timeout="20"), "(exit 0, no output)")

    def child(self, seconds: float) -> str:
        """Shell text for a Python child that writes `late` after a delay."""
        code = f"import time; time.sleep({seconds}); open('late', 'w').close()"
        return f'"{PYTHON}" -c "{code}"'

    def test_timeout_kills_grandchildren(self):
        start = time.monotonic()
        out = self.run_tool("bash", command=f"bash -c '{self.child(4)} & {self.child(4)}; true'",
                            timeout="2")
        self.assertEqual(out, "ERROR: timed out after 2s")
        self.assertLess(time.monotonic() - start, 3.5)
        time.sleep(3.5)
        self.assertFalse((self.work / "late").exists())

    def test_background_process_does_not_outlive_command(self):
        start = time.monotonic()
        self.assertEqual(self.run_tool("bash", command=f"{self.child(3)} & echo started"), "started\n")
        self.assertLess(time.monotonic() - start, 2.5)
        time.sleep(3.5)
        self.assertFalse((self.work / "late").exists())

    def test_runaway_output_is_stopped(self):
        with mock.patch("THOR.tools.MAX_RAW_OUTPUT", 1_000_000):
            start = time.monotonic()
            out = self.run_tool("bash", command="yes", timeout="30")
        self.assertTrue(out.startswith("ERROR: output exceeded"), out[:80])
        self.assertLess(time.monotonic() - start, 10)

    def test_missing_bash_is_an_error(self):
        with mock.patch("THOR.tools.find_bash", return_value=None):
            self.assertTrue(self.run_tool("bash", command="echo hi").startswith("ERROR: bash not found"))


if __name__ == "__main__":
    unittest.main()
