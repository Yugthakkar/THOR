"""THOR Day 2 - tools: the six core tools a coding agent needs.

Concept: a tool is a spec the model reads plus a function the harness runs. The
`@tool` decorator derives the spec from a plain function, and `core_tools()`
builds read, write, edit, bash, list and grep over one working directory.

Design rules:
- Every parameter is a string: models fill strings reliably, and each tool
  parses and validates its own values.
- Every path goes through one `resolve()`, which compares real paths.
- `resolve()` confines the file tools only. `bash` starts in the working
  directory but is NOT sandboxed: a command can reach anything the user can.
  Deciding which commands may run belongs to `security.Policy`.
- Commands get an allowlisted environment, so API keys never reach them.
- Every result is bounded, and says so when something was left out.
- Known limit: `grep` has no time limit, so a pathological regex can be slow.
"""
import contextlib
import fnmatch
import inspect
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

MAX_READ_LINES = 4000
MAX_READ_CHARS = 100_000
MAX_LISTED = 500
MAX_HITS = 200
MAX_HIT_CHARS = 200
MAX_GREP_BYTES = 1_000_000
MAX_TIMEOUT = 600
KEEP_OUTPUT = 6000  # characters kept from each end of long command output
MAX_RAW_OUTPUT = 50_000_000  # bytes a command may print before it is stopped

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}
SECRET_FILES = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "thor-key.sh")
ENV_ALLOWLIST = ("PATH", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "TZ", "TERM",
                 "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "PROGRAMFILES",
                 "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")


@dataclass
class Tool:
    """A callable the model can request: `spec` is what it sees, `run` executes."""

    name: str
    spec: dict
    run: Callable


def tool(description: str, /, **params: str) -> Callable[[Callable], Tool]:
    """Turn a function into a Tool; `params` describes each of its arguments."""
    def wrap(fn: Callable) -> Tool:
        signature = inspect.signature(fn).parameters
        if set(signature) != set(params):
            raise TypeError(f"{fn.__name__}: described parameters {sorted(params)} do not "
                            f"match arguments {sorted(signature)}")
        required = [n for n, p in signature.items() if p.default is inspect.Parameter.empty]

        def run(**args) -> str:
            missing = [n for n in required if n not in args]
            unknown = [n for n in args if n not in params]
            if missing or unknown:
                raise TypeError(f"{fn.__name__}: missing arguments {missing}, "
                                f"unknown arguments {unknown}")
            return fn(**{n: _to_string(n, v) for n, v in args.items()})

        return Tool(fn.__name__, {"schema": {
            "name": fn.__name__, "description": description, "parameters": {
                "type": "OBJECT",
                "properties": {n: {"type": "STRING", "description": params[n]} for n in signature},
                "required": required}}}, run)
    return wrap


def _to_string(name: str, value: object) -> str:
    """Accept strings, and numbers sent where a string was asked for."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        whole = isinstance(value, float) and value.is_integer()  # 60 may arrive as 60.0
        return str(int(value) if whole else value)
    raise TypeError(f"{name} must be a string, got {type(value).__name__}")


# --- files ---------------------------------------------------------------

def _is_secret(name: str) -> bool:
    """True for file names that conventionally hold credentials."""
    name = name.casefold()
    return name != ".env.example" and any(fnmatch.fnmatchcase(name, p) for p in SECRET_FILES)


def _read_text(file: Path) -> str:
    """Return a text file's contents with line endings untouched, or raise."""
    if not file.is_file():  # also keeps us from blocking on a pipe or device
        raise FileNotFoundError(f"{file.name!r} is not an existing file")
    data = file.read_bytes()
    try:
        if b"\0" not in data:
            return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    raise ValueError(f"{file.name!r} is binary or not UTF-8 text")


def _write_text(file: Path, text: str) -> None:
    """Replace `file` in one step, so a failure never leaves half a file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(f".thor-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(text.encode("utf-8"))
        if file.exists():
            shutil.copymode(file, temporary)
        os.replace(temporary, file)
    finally:
        temporary.unlink(missing_ok=True)


def _to_crlf(text: str) -> str:
    """Convert every line ending to CRLF."""
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _matches(relative: str, pattern: str) -> bool:
    """Match a glob against the relative path or the basename.

    fnmatch's `*` already crosses "/", so dropping "**/" gives it the usual
    meaning of "any number of directories, including none".
    """
    base = relative.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(name, p) for name in (relative, base)
               for p in (pattern, pattern.replace("**/", "")))


# --- commands ------------------------------------------------------------

def find_bash() -> Optional[str]:
    """Locate bash; on Windows only Git Bash, because System32's bash is WSL."""
    if os.name != "nt":
        return shutil.which("bash")
    roots = [Path(os.environ[v], *sub) for v, sub in (
        ("PROGRAMFILES", ("Git",)), ("LOCALAPPDATA", ("Programs", "Git"))) if v in os.environ]
    git = shutil.which("git")
    if git:  # <Git>/cmd/git.exe or <Git>/mingw64/bin/git.exe
        roots = list(Path(git).parents)[1:3] + roots
    return next((str(r / "bin" / "bash.exe") for r in roots
                 if (r / "bin" / "bash.exe").is_file()), None)


@contextlib.contextmanager
def _process_tree(args: list, **options) -> Iterator[subprocess.Popen]:
    """Start a process; on exit kill it and every descendant.

    POSIX uses a process group. Windows uses a job object, because Git Bash
    breaks the parent links that `taskkill /T` follows; the process starts
    suspended so no child can appear before it joins the job.
    """
    if os.name != "nt":
        proc = subprocess.Popen(args, start_new_session=True, **options)
        try:
            yield proc
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        return

    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    resume = ctypes.WinDLL("ntdll").NtResumeProcess
    resume.argtypes = [wintypes.HANDLE]
    create_suspended = 0x4

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        proc = subprocess.Popen(
            args, creationflags=create_suspended | subprocess.CREATE_NO_WINDOW, **options)
        try:
            handle = int(proc._handle)
            if not kernel32.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            if resume(handle) != 0:
                raise OSError("could not start the command")
            yield proc
        finally:
            kernel32.TerminateJobObject(job, 1)
            if proc.poll() is None:
                proc.kill()  # covers a process that never joined the job
            proc.wait()
    finally:
        kernel32.CloseHandle(job)


def run_shell(command: str, cwd: str, env: dict, timeout: int) -> tuple[int, str]:
    """Run `command` in bash; return (exit code, stdout and stderr combined).

    Raises TimeoutError when time runs out. Output goes to a file rather than a
    pipe, so a leftover child holding it open cannot delay the return.
    """
    bash = find_bash()
    if bash is None:
        raise FileNotFoundError("bash not found; on Windows install Git for Windows")
    # Git Bash rewrites backslashes in its arguments, so the command travels in a variable.
    launcher = 'c=$THOR_COMMAND; unset THOR_COMMAND; eval "unset c; $c"'
    with tempfile.TemporaryFile() as output:
        with _process_tree([bash, "-c", launcher], cwd=cwd, env={**env, "THOR_COMMAND": command},
                           stdin=subprocess.DEVNULL, stdout=output,
                           stderr=subprocess.STDOUT) as proc:
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                try:
                    code = proc.wait(min(remaining, 0.2))
                    break
                except subprocess.TimeoutExpired:
                    if os.fstat(output.fileno()).st_size > MAX_RAW_OUTPUT:
                        raise ValueError(f"output exceeded {MAX_RAW_OUTPUT} bytes") from None
        output.seek(0)
        text = output.read(MAX_RAW_OUTPUT).decode("utf-8", "replace")
    return code, text.replace("\r\n", "\n")


def _command_env(workdir: str) -> dict:
    """Build a command's environment: allowlisted variables, workdir as home."""
    env = {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
    return {**env, "HOME": workdir, "USERPROFILE": workdir, "PYTHONUTF8": "1"}


# --- the six tools -------------------------------------------------------

def core_tools(workdir: str,
               execute: Optional[Callable[[str, str, dict, int], tuple[int, str]]] = None
               ) -> list[Tool]:
    """Build the core tools over `workdir`.

    `execute(command, cwd, env, timeout)` runs shell commands and defaults to
    `run_shell`; tests pass a fake, and a sandbox can be plugged in the same way.
    """
    root = Path(os.path.realpath(workdir))
    execute = execute or run_shell

    def resolve(path: str, write: bool = False) -> Path:
        """Return the real path for `path`, or raise PermissionError."""
        real = Path(os.path.realpath(root / path))
        if not real.is_relative_to(root):
            raise PermissionError(f"{path!r} escapes the working directory")
        if os.name == "nt" and ":" in os.path.splitdrive(path)[1]:
            raise PermissionError(f"{path!r} names an alternate data stream")
        parts = real.relative_to(root).parts
        if any(_is_secret(part) for part in parts):
            raise PermissionError(f"{path!r} is a protected secret file")
        if write and any(part.casefold() == ".git" for part in parts):
            raise PermissionError(f"{path!r} is inside .git, which is read-only")
        return real

    def walk(pattern: str) -> list[str]:
        """Return sorted relative paths matching `pattern`; links are not followed out."""
        found = []
        for folder, dirs, files in os.walk(root):
            here = Path(folder)
            # A link's real path differs from its own path; Python before 3.12 follows junctions.
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS
                       and os.path.realpath(here / d) == str(here / d)]
            for name in files:
                file = here / name
                if file.is_symlink() and not Path(os.path.realpath(file)).is_relative_to(root):
                    continue
                relative = file.relative_to(root).as_posix()
                if _matches(relative, pattern):
                    found.append(relative)
        return sorted(found)

    @tool("Read a UTF-8 text file. Returns numbered lines: number, tab, text.",
          path="File path, relative to the working directory",
          offset="Line number to start from; default 1")
    def read_file(path, offset="1"):
        lines = _read_text(resolve(path)).removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
        if lines[-1] == "":
            lines.pop()  # a final newline ends the last line; it does not start another
        if not lines:
            return "(empty file)"
        total = len(lines)
        if not offset.isdecimal() or not 1 <= int(offset) <= total:
            return f"ERROR: offset must be a line number from 1 to {total}"
        start, rows, size = int(offset), [], 0
        for number, line in enumerate(lines[start - 1:start - 1 + MAX_READ_LINES], start):
            row = f"{number}\t{line}"
            if size + len(row) > MAX_READ_CHARS:
                if rows:
                    break
                row = row[:MAX_READ_CHARS] + " [line clipped]"  # still advance past it
            rows.append(row)
            size += len(row) + 1
        last = start + len(rows) - 1
        if last < total:
            rows.append(f"[truncated: lines {start}-{last} of {total}; "
                        f"continue with offset={last + 1}]")
        return "\n".join(rows)

    @tool("Create a text file or replace its whole contents. Creates parent directories.",
          path="File path, relative to the working directory",
          content="The complete new contents")
    def write_file(path, content):
        file = resolve(path, write=True)
        crlf = file.is_file() and b"\r\n" in file.read_bytes()
        _write_text(file, _to_crlf(content) if crlf else content)
        return f"Wrote {len(content)} chars to {path}"

    @tool("Replace one snippet of a text file. The snippet must appear exactly once.",
          path="File path, relative to the working directory",
          old="Exact text to replace, without line numbers",
          new="Replacement text")
    def edit_file(path, old, new):
        file = resolve(path, write=True)
        if not old:
            return "ERROR: old must not be empty"
        text = _read_text(file)
        # Match LF snippets against either line ending; the lookahead finds overlaps too.
        snippet = r"(?:\r\n|(?<!\r)\n)".join(map(re.escape, old.replace("\r\n", "\n").split("\n")))
        found = list(re.finditer(f"(?=({snippet}))", text))
        if not found:
            return "ERROR: snippet not found — read the file and copy it exactly"
        if len(found) > 1:
            return (f"ERROR: snippet appears {len(found)} times — "
                    "include more context to make it unique")
        start, end = found[0].span(1)
        style = text[start:end] if "\n" in text[start:end] else text
        _write_text(file, text[:start] + (_to_crlf(new) if "\r\n" in style else new) + text[end:])
        return f"Edited {path}"

    @tool("Run a bash command in the working directory; returns stdout and stderr. There is no "
          "stdin, and background processes are stopped when the command ends.",
          command="The bash command",
          timeout=f"Seconds to allow, 1 to {MAX_TIMEOUT}; default 120")
    def bash(command, timeout="120"):
        if not timeout.isdecimal() or not 1 <= int(timeout) <= MAX_TIMEOUT:
            return f"ERROR: timeout must be a whole number of seconds from 1 to {MAX_TIMEOUT}"
        try:
            code, output = execute(command, str(root), _command_env(str(root)), int(timeout))
        except TimeoutError:
            return f"ERROR: timed out after {int(timeout)}s"
        except (OSError, ValueError) as e:  # no bash, runaway output, unusable command text
            return f"ERROR: {e}"
        if not output:
            return f"(exit {code}, no output)"
        cut = len(output) - 2 * KEEP_OUTPUT
        if cut > 0:
            output = (f"{output[:KEEP_OUTPUT]}\n[... {cut} characters truncated ...]\n"
                      f"{output[-KEEP_OUTPUT:]}")
        if code:
            output += ("" if output.endswith("\n") else "\n") + f"(exit {code})"
        return output

    @tool("List files under the working directory, as sorted relative paths.",
          pattern="Glob for the path or file name, such as *.py or src/**/*.py; default all files")
    def list_files(pattern="**/*"):
        found = walk(pattern)
        if len(found) > MAX_LISTED:
            found[MAX_LISTED:] = [f"and {len(found) - MAX_LISTED} more"]
        return "\n".join(found) or "(no files match)"

    @tool("Search file contents line by line. Returns path:line: text for each match.",
          regex="Python regular expression",
          pattern="Glob choosing which files to search, such as *.py; default all files")
    def grep(regex, pattern="*"):
        try:
            search = re.compile(regex).search
        except re.error as e:
            return f"ERROR: invalid regex: {e}"
        hits = []
        for relative in walk(pattern):
            try:
                file = resolve(relative)
                if file.stat().st_size > MAX_GREP_BYTES:
                    continue
                text = _read_text(file)
            except (OSError, ValueError):  # secret, unreadable or binary: skip it
                continue
            for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
                if search(line):
                    if len(hits) == MAX_HITS:
                        return "\n".join(hits + [f"[more than {MAX_HITS} matches; "
                                                 "narrow the regex or pattern]"])
                    hits.append(f"{relative}:{number}: {line[:MAX_HIT_CHARS]}")
        return "\n".join(hits) or "(no matches)"

    return [read_file, write_file, edit_file, bash, list_files, grep]
