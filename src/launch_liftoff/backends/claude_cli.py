"""``ClaudeCliVision``: a development VisionBackend that runs the ``claude`` command.

It proves plumbing, not accuracy: the command is slow (about 7.5 s a call) and its answers differ
from the API's (Tasks#1865 part 2: they agreed on 50 of 60 looks). Never quote its answers as a
result of the detector. It runs on the owner's subscription, so it reports no tokens and costs
nothing. This module never reads Vault.

The picture comes from a live stream, so it is untrusted: text in a frame may ask the model to
read other files. The child is therefore locked down. Only the ``Read`` tool exists, a rule lets it
read only the temporary folder, the mode denies whatever would ask, no MCP server and no user or
project settings load, and the child environment is built from an allowlist (no ``ANTHROPIC_*``
or ``CLAUDE_CODE_USE_*`` variable, no other secret). The parent's environment is never changed.

On Windows ``command`` must be a real executable (``claude.exe``), never a ``.cmd`` or ``.bat``
file: those run through ``cmd.exe``, which would parse the prompt.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.parse import extract_json
from launch_liftoff.types import Tier, VisionReply

logger = logging.getLogger(__name__)

DEFAULT_COMMAND = "claude"
DEFAULT_MODEL = "sonnet"
IMAGE_NAME = "image.jpg"
KILL_GRACE_S = 5.0

# Only these variables reach the child (names compare in upper case). Enough to find the sign-in.
ENV_ALLOWLIST = frozenset(
    {
        "PATH", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "USERNAME", "USER",
        "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC",
        "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
        "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_GIT_BASH_PATH",
    }
)  # fmt: skip
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}|[A-Za-z0-9_\-]{32,}")


def child_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """The allowlisted part of ``source`` (default ``os.environ``). A new dict every call."""
    source = os.environ if source is None else source
    return {k: v for k, v in source.items() if k.upper() in ENV_ALLOWLIST}


def read_rule(folder: str) -> str:
    """The permission rule that lets ``Read`` open files under ``folder`` only.

    The CLI matches paths in POSIX form, and ``//`` marks an absolute path: ``C:\\a\\b`` is
    ``//c/a/b`` and ``/tmp/x`` is ``//tmp/x`` (code.claude.com/docs/en/permissions).
    """
    path = os.path.realpath(folder).replace("\\", "/")
    drive = re.match(r"^([A-Za-z]):/(.*)$", path)
    path = f"/{drive.group(1).lower()}/{drive.group(2)}" if drive else path
    return f"Read(/{path.rstrip('/')}/**)"


def _scrub(text: str) -> str:
    return _KEY_LIKE.sub("<removed>", text)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the child and everything it started. Only a process this call started."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=KILL_GRACE_S,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


class ClaudeCliVision:
    def __init__(
        self,
        command: str | Sequence[str] = DEFAULT_COMMAND,
        model: str = DEFAULT_MODEL,
        timeout: float = 180.0,
    ):
        self.command = [command] if isinstance(command, str) else list(command)
        if not self.command:
            raise VisionError("ClaudeCliVision needs a command")
        if self.command[0].lower().endswith((".cmd", ".bat")):
            raise VisionError("The claude command must be an executable, not a .cmd or .bat file")
        self.model = model
        self.timeout = timeout

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        """Run the command and return its reply. ``tier``, ``max_tokens`` and ``thinking`` are
        accepted so the call matches ``AnthropicVision.ask`` and are ignored: the command takes
        its own model and limits."""
        with tempfile.TemporaryDirectory(prefix="liftoff-claude-", ignore_cleanup_errors=True) as d:
            text = prompt
            if image:
                path = os.path.join(d, IMAGE_NAME)
                with open(path, "wb") as fh:
                    fh.write(image)
                text = f"{prompt}\n\nThe picture is the file {path}. Read it with the Read tool."
            stdout = self._run(self._argv(text, d), d)
        return VisionReply(
            text=self._result_text(stdout), tokens_in=0, tokens_out=0, model=self.model
        )

    def _argv(self, text: str, folder: str) -> list[str]:
        return [
            *self.command,
            "-p",
            "--model", self.model,
            "--output-format", "json",
            "--tools", "Read",
            "--allowedTools", read_rule(folder),
            "--disallowedTools", "Bash", "PowerShell", "Edit", "Write", "NotebookEdit",
            "WebFetch", "WebSearch", "Task", "Agent", "mcp__*",
            "--permission-mode", "dontAsk",
            "--permission-prompts", "none",
            "--restricted",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--",  # the prompt is untrusted text: never read it as a flag
            text,
        ]  # fmt: skip

    def _run(self, argv: list[str], folder: str) -> str:
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(  # noqa: S603
                argv,
                cwd=folder,
                env=child_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                **kwargs,
            )
        except OSError as exc:
            raise VisionError(f"claude command could not start: {type(exc).__name__}") from exc
        try:
            out, err = proc.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_tree(proc)
            try:
                proc.communicate(timeout=KILL_GRACE_S)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                pass
            raise VisionError(f"claude command timed out after {self.timeout:g} s") from exc
        if proc.returncode != 0:
            logger.debug("claude command output: %s", _scrub((err or out or "")[-300:]))
            raise VisionError(
                f"claude command failed (exit {proc.returncode}); is it signed in, "
                "and is the account out of room? Run it by hand to see why"
            )
        return out

    @staticmethod
    def _result_text(output: str) -> str:
        """The ``result`` text of the command's JSON output (which may sit in a code fence)."""
        data = extract_json(output)
        if isinstance(data, list):  # a verbose run prints a list of events; the result is last
            data = next(
                (x for x in reversed(data) if isinstance(x, dict) and x.get("type") == "result"),
                None,
            )
        if not isinstance(data, dict):
            raise VisionError("Unreadable output from the claude command")
        result = data.get("result")
        if data.get("is_error"):
            logger.debug("claude command error result: %s", _scrub(str(result)[:300]))
            raise VisionError("The claude command reported an error; run it by hand to see why")
        if not isinstance(result, str) or not result.strip():
            raise VisionError("The claude command returned no text")
        return result
