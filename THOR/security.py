"""THOR Day 2 - security: the policy that decides which tool calls may run.

Concept: the loop asks `before_tool(call)` before every execution. `Policy.check`
is that function: None allows the call, a string blocks it and tells the model
why. The mode sets how much the agent may do without a human.

Design rules:
- The deny list comes first and binds in every mode; no approver can waive it.
- Fail closed: malformed calls, unknown modes, failing approvers and any answer
  other than True all block.
- THE DENY LIST IS A SAFETY NET, NOT A SANDBOX. It catches common destructive
  commands, not every one: a script, an alias or an encoded string can evade it,
  and approved or yolo `bash` can reach files outside the working directory.
  Real isolation needs a container or a virtual machine.
- It prefers false alarms: a command that merely mentions `sudo` is blocked too.
"""
import re
from typing import Callable, Optional

READ_TOOLS = {"read_file", "list_files", "grep"}
MODES = ("read-only", "safe", "yolo")
MAX_COMMAND = 10_000  # characters; the deny patterns get slow on longer text
STOP = "Do not try another way to do this; tell the user it was blocked."

# Building blocks. _REST stays inside one simple command (no ; & | or newline).
_REST = r"[^;&|\n]*"
_START = r"(?<![\w.-])"  # so `--rm`, `add` and `sudo.txt` are not rm, dd and sudo
_END = r"(?=$|[\s;&|)`<>}])"
_SEP = r"[\\/]"
_DEEPER = rf"(?:{_SEP}(?:\*\.\*|\.?\*|\.{{0,2}}))"  # "/", "/*", "/.*", "/..": same place or above
_HOME = (r"(?:~[\w.-]*|\$HOME\b|\$\{HOME\b[^}]*\}|\$\{?USERPROFILE\}?|%USERPROFILE%"
         r"|(?:%HOMEDRIVE%)?%HOMEPATH%|\$env:(?:USERPROFILE|HOME|HOMEPATH))")
_LETTER = r"(?:[a-z]:|%SYSTEMDRIVE%|\$env:SYSTEMDRIVE)"
_MOUNT = rf"{_SEP}(?:cygdrive{_SEP}|mnt{_SEP})?[a-z]"  # Git Bash's /c, WSL's /mnt/c
_PROFILE = rf"{_SEP}{{1,2}}(?:Users|home)(?:{_SEP}{{1,2}}[^\s\\/;&|)]+)?"
# Windows commands use /s and /q as flags, so there `/s` must not read as a drive.
_WINDOWS_PLACE = rf"\s(?:(?:{_HOME}|{_LETTER}(?:{_PROFILE})?){_DEEPER}*|{_DEEPER}+){_END}"
_PLACE = (rf"\s(?:(?:{_HOME}|(?:{_LETTER}|{_MOUNT})(?:{_PROFILE})?|{_PROFILE}|/root)"
          rf"{_DEEPER}*|{_DEEPER}+){_END}")
_READS_STDIN = (r"(?:(?:ba|z|da|k)?sh(?:\.exe)?(?![\w.-])"
                r"|(?:python|perl|ruby|node)[\d.]*(?:\.exe)?(?:\s+-[a-z]*)*\s*(?:$|[;&|)<>\n]))")

DENY_PATTERNS = [
    (rf"{_START}rm(?:\.exe)?\b(?={_REST}\s(?:-[a-z]*r[a-z]*|--r\w*)(?=\s|$))(?={_REST}{_PLACE})",
     "recursive deletion of a root, drive or home directory"),
    (rf"{_START}rm\b{_REST}\s--no-preserve-root", "recursive deletion of the root directory"),
    (rf"{_START}find\b(?={_REST}{_PLACE}){_REST}\s-(?:delete\b|exec(?:dir)?\s+(?:\S*/)?rm\b)",
     "recursive deletion of a root, drive or home directory"),
    (rf"{_START}(?:rd|rmdir|del|erase)\b(?={_REST}/s\b)(?={_REST}{_WINDOWS_PLACE})",
     "recursive deletion of a drive or user profile"),
    (rf"{_START}(?:remove-item|ri|rd|rmdir|del|erase)\b(?={_REST}\s-r\w*)(?={_REST}{_PLACE})",
     "recursive deletion of a root, drive or home directory"),
    (r"(?<![\w.-])sudo(?![\w.-])", "running as administrator"),
    (rf"{_START}mkfs(?:\.\w+)?\b", "formatting a disk"),
    (rf"{_START}format(?:\.com|\.exe)?\s+(?:/\S+\s+)*[a-z]:", "formatting a disk"),
    (rf"{_START}dd\b{_REST}\b(?:if=|of=/dev/(?:sd|nvme))", "raw disk copy"),
    (rf"(?:>\|?|\btee\b{_REST})\s*/dev/(?:sd|nvme)", "writing to a raw disk"),
    (rf"\b(?:curl|wget)\b[^;\n]*\|&?\s*(?:(?:env|exec|command|nohup|\w+=\S*)\s+)*(?:[^\s|]*/)?"
     rf"{_READS_STDIN}", "running a downloaded script"),
    (r"(?:\b(?:ba|z|da|k)?sh|\beval|\bsource|\bpython[\d.]*)\b[^;|\n]*(?:<\(|\$\(|`)\s*(?:curl|wget)\b",
     "running a downloaded script"),
    (r"\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget)\b[^;\n]*\|\s*"
     r"(?:iex|invoke-expression)\b", "running a downloaded script"),
    (r"\b(?:iex|invoke-expression)\b[^;\n]*\b(?:iwr|irm|invoke-webrequest|invoke-restmethod"
     r"|downloadstring)\b", "running a downloaded script"),
    (rf"\bgit\b(?:(?!\bpush\b)[^;&|\n])*\bpush\b{_REST}\s(?:--forc|-(?!-)[a-z]*f[a-z]*(?=\s|$)|\+\S)",
     "force-pushing over remote history"),
]
_DENIED = [(re.compile(pattern, re.IGNORECASE), reason) for pattern, reason in DENY_PATTERNS]


def _spellings(command: str) -> set[str]:
    """Return the command plus versions with shell quoting tricks undone."""
    plain = re.sub(r"\$\{IFS\}|\$IFS\b", " ", command.replace("\\\n", " "))
    unquoted = plain.replace('"', "").replace("'", "")
    return {plain, unquoted, unquoted.replace("\\", "")}


def _refuse(call: dict, reason: str) -> bool:
    """Default approver: with nobody to ask, the answer is no."""
    return False


class Policy:
    """Decides whether a tool call may run; pass `policy.check` as `before_tool`."""

    def __init__(self, mode: str = "safe",
                 approver: Optional[Callable[[dict, str], bool]] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}")
        self.mode = mode
        self.approver = approver or _refuse

    def check(self, call: dict) -> Optional[str]:
        """Return None to allow `call`, or the reason it is blocked."""
        name = call["name"]
        if name == "bash":  # runs before the loop validates arguments, so check them here
            args = call.get("args")
            command = args.get("command") if isinstance(args, dict) else None
            if not isinstance(command, str):
                return "malformed bash call: send an object whose command is a string."
            if len(command) > MAX_COMMAND:
                return (f"command is over {MAX_COMMAND} characters, too long to check. "
                        "Use write_file for long content.")
            spellings = _spellings(command)
            for pattern, reason in _DENIED:
                if any(pattern.search(s) for s in spellings):
                    return f"{reason} is on the deny list. {STOP}"
        if name in READ_TOOLS or self.mode == "yolo":
            return None
        if self.mode == "read-only":
            return f"{name} is not allowed in read-only mode. {STOP}"
        try:
            approved = self.approver(call, f"{name} can change files or run commands")
        except Exception as e:  # an approver that breaks has not said yes
            return f"approval failed ({type(e).__name__}: {e}). {STOP}"
        return None if approved is True else f"the user did not approve {name}. {STOP}"
