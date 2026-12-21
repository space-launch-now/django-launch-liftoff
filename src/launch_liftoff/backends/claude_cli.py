"""VisionBackends that run the ``claude`` command: ``ClaudeCliVision``, ``ClaudeCliPool`` and
``ClaudeCliTieredPool``.

``ClaudeCliVision`` is the simple development path (one process per call). ``ClaudeCliPool``
(below) keeps long-lived processes and answers a look in about 1 s; its notes are on the class.
``ClaudeCliTieredPool`` keeps one such pool per tier, so fast reads run on the fast model.
``ask_claude`` asks the command one text question, with no tool, for a host that reads text.

It proves plumbing, not accuracy: the command is slow (about 7.5 s a call) and its answers differ
from the API's (Tasks#1865 part 2: they agreed on 50 of 60 looks). Never quote its answers as a
result of the detector. It runs on the owner's subscription, so it costs nothing and reports 0
``tokens_in`` and ``tokens_out``, which is what ``MAX_COST_USD`` counts. The tokens the command
says it used go in ``VisionReply.usage``: they give the figure at API list prices on the row and
never reach the cap. This module never reads Vault.

The picture comes from a live stream, so it is untrusted: text in a frame may ask the model to
read other files. The child is therefore locked down. Only the ``Read`` tool exists, a rule lets it
read only the temporary folder, the mode denies whatever would ask, no MCP server and no user or
project settings load, and the child environment is built from an allowlist (no ``ANTHROPIC_*``
or ``CLAUDE_CODE_USE_*`` variable, no other secret). One secret name may reach the child:
``CLAUDE_CODE_OAUTH_TOKEN``, the owner's subscription token, when the parent has it set. Its value
is never logged, never put in an error and never stored; ``_scrub`` also removes it from any
child text that is logged. The parent's environment is never changed.

On Windows ``command`` must be a real executable (``claude.exe``), never a ``.cmd`` or ``.bat``
file: those run through ``cmd.exe``, which would parse the prompt.
"""

from __future__ import annotations

import base64
import functools
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from launch_liftoff.backends.anthropic import DEFAULT_FAST_MODEL, DEFAULT_STRONG_MODEL
from launch_liftoff.errors import LimitReached, NotLoggedIn, VisionError
from launch_liftoff.parse import extract_json
from launch_liftoff.priority import is_first_in_line
from launch_liftoff.types import ModelTokens, Tier, VisionReply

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
# The one secret that may reach the child: the subscription token of the ``claude`` command.
TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
# The flags both backends share: no write or run tool, nothing asks, no MCP server, no session.
LOCKDOWN_ARGS = (
    "--disallowedTools", "Bash", "PowerShell", "Edit", "Write", "NotebookEdit",
    "WebFetch", "WebSearch", "Task", "Agent", "mcp__*",
    "--permission-mode", "dontAsk",
    "--permission-prompts", "none",
    "--restricted",
    "--strict-mcp-config",
    "--no-session-persistence",
)  # fmt: skip
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}|[A-Za-z0-9_\-]{32,}")


def child_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """The allowlisted part of ``source`` (default ``os.environ``) plus ``TOKEN_ENV`` when it is
    set and not empty. A new dict every call."""
    source = os.environ if source is None else source
    env = {k: v for k, v in source.items() if k.upper() in ENV_ALLOWLIST}
    token = next((v for k, v in source.items() if k.upper() == TOKEN_ENV and v), None)
    if token:
        env[TOKEN_ENV] = token
    return env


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
    token = os.environ.get(TOKEN_ENV)
    if token:
        text = text.replace(token, "<removed>")
    return _KEY_LIKE.sub("<removed>", text)


@functools.lru_cache(maxsize=1)
def _win32_api() -> SimpleNamespace:
    """The kernel32 functions and the limit structure the job needs, built once. Windows only:
    nothing here runs at import, so a Linux import cannot fail."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]  # fmt: skip

    class Counters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic),
            ("Io", Counters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]  # fmt: skip

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]  # fmt: skip
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return SimpleNamespace(k32=k32, Extended=Extended, byref=ctypes.byref, sizeof=ctypes.sizeof)


class _Job:
    """A Windows Job Object that holds a child and every process the child starts.

    ``taskkill /T`` takes one snapshot of the tree, so a process started after the snapshot
    survives. A job has no snapshot: ``TerminateJobObject`` ends every member at that moment, and
    members start in the job of their parent. ``KILL_ON_JOB_CLOSE`` also ends the members when the
    last handle closes, even if this process dies first. Windows only. The child joins the job just
    after it starts; ``_kill_tree`` covers a process it starts in that first instant.
    """

    def __init__(self, handle: int, api: SimpleNamespace):
        self._handle: int | None = handle
        self._k32 = api.k32

    @classmethod
    def attach(cls, proc: subprocess.Popen) -> _Job | None:
        """Put ``proc`` in a new job. ``None`` if Windows refuses (the caller falls back). The
        handle is closed on every failure, an unexpected exception included."""
        api = _win32_api()
        k32 = api.k32
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            return None
        try:
            info = api.Extended()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(  # 9 = JobObjectExtendedLimitInformation
                handle, 9, api.byref(info), api.sizeof(info)
            ) and k32.AssignProcessToJobObject(handle, int(proc._handle))  # type: ignore[attr-defined]
            if ok:
                job = cls(handle, api)
                handle = None  # the job owns it now
                return job
            return None
        finally:
            if handle is not None:
                k32.CloseHandle(handle)

    def kill(self) -> None:
        """End every process in the job, then close it. Safe to call twice."""
        handle, self._handle = self._handle, None
        if handle is not None:
            self._k32.TerminateJobObject(handle, 1)
            self._k32.CloseHandle(handle)


_JOB_ATTR = "_liftoff_job"


def _start(argv: list[str], **kwargs: Any) -> subprocess.Popen:
    """``subprocess.Popen`` with its own process group (Linux: session) and, on Windows, a job.
    A child whose job cannot be made, for any reason, has none and ``_kill_tree`` uses taskkill."""
    proc = subprocess.Popen(argv, **kwargs, **_own_group())  # noqa: S603
    if sys.platform == "win32":
        setattr(proc, _JOB_ATTR, None)
        try:
            setattr(proc, _JOB_ATTR, _Job.attach(proc))
        except Exception:  # noqa: BLE001 - any failure here must leave the child to taskkill
            logger.debug("claude child has no job object", exc_info=True)
    return proc


def _end_job(proc: subprocess.Popen) -> None:
    """End the job of ``proc`` (no-op off Windows) and close its handle. This ends every process
    in the job too, and it runs on every normal exit on purpose: a process the child left behind
    must not outlive the call."""
    job = getattr(proc, _JOB_ATTR, None)
    if job is not None:
        job.kill()


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the child and everything it started. Only a process this call started.

    Windows, two steps. First ``taskkill /T /F`` walks the tree while the child is alive: it
    reaches a process started before the child joined the job, which the job does not hold. Then
    the job ends: it reaches every member, also one started while taskkill walked. Without a job
    only the first step runs. Linux ends the process group."""
    if sys.platform == "win32":
        if proc.poll() is None:  # a reaped PID may belong to another process now
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=KILL_GRACE_S,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            _end_job(proc)
        except OSError:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _command_list(command: str | Sequence[str], owner: str) -> list[str]:
    argv = [command] if isinstance(command, str) else list(command)
    if not argv:
        raise VisionError(f"{owner} needs a command")
    if argv[0].lower().endswith((".cmd", ".bat")):
        raise VisionError("The claude command must be an executable, not a .cmd or .bat file")
    return argv


def _own_group() -> dict[str, Any]:
    """Popen options that give the child its own process group (``_kill_tree`` reaches only it)."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _run(argv: list[str], folder: str, timeout: float) -> str:
    """Run one ``claude -p`` process in ``folder`` and return its standard output."""
    try:
        proc = _start(
            argv,
            cwd=folder,
            env=child_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise VisionError(f"claude command could not start: {type(exc).__name__}") from exc
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        exc.output = exc.stderr = None  # on Linux they hold what the child had printed
        _kill_tree(proc)
        try:
            proc.communicate(timeout=KILL_GRACE_S)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            pass
        raise VisionError(f"claude command timed out after {timeout:g} s") from exc
    finally:
        _end_job(proc)
    if proc.returncode != 0:
        logger.debug("claude command output: %s", _scrub(err or out or "")[-300:])
        raise VisionError(
            f"claude command failed (exit {proc.returncode}); is it signed in, "
            "and is the account out of room? Run it by hand to see why"
        )
    return out


def _result_event(data: Any) -> dict[str, Any]:
    """The ``result`` event of the command's parsed JSON output."""
    if isinstance(data, list):  # a verbose run prints a list of events; the result is last
        data = next(
            (x for x in reversed(data) if isinstance(x, dict) and x.get("type") == "result"),
            None,
        )
    if not isinstance(data, dict):
        raise VisionError("Unreadable output from the claude command")
    return data


def _model_usage_tokens(model_usage: object) -> tuple[ModelTokens, ...]:
    """From the ``modelUsage`` of the ``claude`` command, one entry for each model. ``()``
    unless it is a mapping that is not empty and every entry of it can be read. Never raises."""
    try:
        if not isinstance(model_usage, Mapping):
            return ()
        found = tuple(
            ModelTokens.from_counts(
                model,
                entry.get("inputTokens"),
                entry.get("outputTokens"),
                cache_read=entry.get("cacheReadInputTokens"),
                cache_write=entry.get("cacheCreationInputTokens"),
                write_5m=entry.get("cacheCreationEphemeral5mInputTokens"),
                write_1h=entry.get("cacheCreationEphemeral1hInputTokens"),
            )
            for model, entry in model_usage.items()
        )
        return found if all(found) else ()
    except Exception:  # noqa: BLE001 - never raises into a model call
        return ()


def _reply_usage(event: Mapping[str, Any], model: str) -> tuple[tuple[ModelTokens, ...], bool]:
    """``VisionReply.usage`` and ``usage_complete`` of a ``result`` event. Never raises.

    The tokens are ``modelUsage`` (each model of the turn), else ``usage`` under ``model``, else
    ``()``. They are not complete when ``modelUsage`` holds something that cannot be read in full:
    ``usage`` may then lack the tokens of another model.

    ``modelUsage`` is a running total since the last ``/clear``. The pool clears before each look
    on a used process and kills a process whose turn failed, so here it holds one look."""
    model_usage = event.get("modelUsage")
    by_model = _model_usage_tokens(model_usage)
    if by_model:
        return by_model, True
    complete = model_usage is None or (isinstance(model_usage, Mapping) and not model_usage)
    turn = ModelTokens.from_usage(model, event.get("usage"))
    return ((turn,) if turn else ()), complete


def _result_text(data: Any) -> str:
    """The ``result`` text of the command's parsed JSON output."""
    data = _result_event(data)
    result = data.get("result")
    if data.get("is_error"):
        logger.debug("claude command error result: %s", _scrub(str(result))[:300])
        raise VisionError("The claude command reported an error; run it by hand to see why")
    if not isinstance(result, str) or not result.strip():
        raise VisionError("The claude command returned no text")
    return result


def _one_shot_argv(
    command: Sequence[str], model: str, tool_args: Sequence[str], text: str
) -> list[str]:
    """The command line of one ``claude -p`` call. ``tool_args`` says what the child may use."""
    return [
        *command,
        "-p",
        "--model", model,
        "--output-format", "json",
        *tool_args,
        *LOCKDOWN_ARGS,
        "--disable-slash-commands",
        "--",  # the prompt is untrusted text: never read it as a flag
        text,
    ]  # fmt: skip


def ask_claude(
    prompt: str,
    *,
    system: str,
    model: str = DEFAULT_MODEL,
    command: str | Sequence[str] = DEFAULT_COMMAND,
    timeout: float = 120.0,
) -> str:
    """Ask the ``claude`` command one question and return its answer as text.

    One ``claude -p`` process with no tool at all, in an empty temporary folder. ``prompt`` may
    hold untrusted text; the child is locked down as in ``ClaudeCliVision``. Every failure raises
    ``VisionError``.
    """
    tool_args = ["--tools", "", "--system-prompt", system]
    argv = _one_shot_argv(_command_list(command, "ask_claude"), model, tool_args, prompt)
    try:
        with tempfile.TemporaryDirectory(prefix="liftoff-claude-", ignore_cleanup_errors=True) as d:
            stdout = _run(argv, d, timeout)
    except (OSError, ValueError) as exc:  # no folder, or a null byte in an argument
        raise VisionError(f"claude command could not run: {type(exc).__name__}") from exc
    try:
        data = extract_json(stdout)  # it may sit in a code fence
    except (VisionError, ValueError):  # ValueError: an int past Python's digit limit
        data = None  # a VisionError here quotes the output: drop it, and chain nothing to ours
    return _result_text(data)


class ClaudeCliVision:
    def __init__(
        self,
        command: str | Sequence[str] = DEFAULT_COMMAND,
        model: str = DEFAULT_MODEL,
        timeout: float = 180.0,
    ):
        self.command = _command_list(command, "ClaudeCliVision")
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
            stdout = _run(self._argv(text, d), d, self.timeout)
        data = extract_json(stdout)
        reply = _result_text(data)
        usage, complete = _reply_usage(_result_event(data), self.model)
        return VisionReply(reply, 0, 0, self.model, usage=usage, usage_complete=complete)

    def _argv(self, text: str, folder: str) -> list[str]:
        tool_args = ["--tools", "Read", "--allowedTools", read_rule(folder)]
        return _one_shot_argv(self.command, self.model, tool_args, text)


# ---- the pool -------------------------------------------------------------------------------

POOL_SIZE = 4
POOL_TIMEOUT_S = 30.0
POOL_WAIT_S = 10.0
POOL_RECYCLE_AFTER = 200
# Fixed values the backend sets itself; they are never copied from the parent's environment.
POOL_FIXED_ENV = {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
# Added to ``POOL_FIXED_ENV`` when ``think`` is False: the ``claude`` command merges this JSON into
# each API request body, so the model runs with no extended thinking. This is the one switch that
# works on Haiku; ``CLAUDE_CODE_DISABLE_THINKING``, ``MAX_THINKING_TOKENS`` and ``--effort`` do not
# stop it (Tasks#2156). Also fixed, never copied from the parent's environment.
POOL_NO_THINKING_BODY = {"thinking": {"type": "disabled"}}
POOL_NO_THINKING_ENV = {"CLAUDE_CODE_EXTRA_BODY": json.dumps(POOL_NO_THINKING_BODY)}
_CLEAR = "/clear"


def _user_message(content: str | list[dict[str, Any]]) -> str:
    event = {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
    }
    return json.dumps(event) + "\n"


class _PoolChild:
    """One long-lived ``claude`` process that speaks stream-JSON, one turn at a time.

    A reader thread puts each stdout line on a queue, so a read can time out; ``None`` marks the
    end of the stream. One thread at a time owns a child (the pool hands it out); ``kill`` is
    safe from any thread. Nothing the child prints is kept or logged.
    """

    def __init__(self, argv: list[str], cwd: str, env: dict[str, str]):
        self.looks = 0  # looks answered; the first use needs no ``/clear``
        self._proc = _start(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._killed = False
        threading.Thread(target=self._read, daemon=True, name="claude-pool-reader").start()

    def _read(self) -> None:
        try:
            for line in self._proc.stdout:  # type: ignore[union-attr]
                self.lines.put(line)
        except (OSError, ValueError):
            pass
        self.lines.put(None)

    def send(self, line: str) -> None:
        try:
            self._proc.stdin.write(line)  # type: ignore[union-attr]
            self._proc.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError) as exc:
            raise VisionError("The claude process stopped while it was sent a message") from exc

    def kill(self) -> None:
        """Kill the process tree once, reap it and close its pipes. Only this child's own PID."""
        with self._lock:
            if self._killed:
                return
            self._killed = True
        if self._proc.poll() is None:  # a reaped PID may belong to another process now
            _kill_tree(self._proc)
        try:
            self._proc.wait(timeout=KILL_GRACE_S)
        except (subprocess.TimeoutExpired, OSError):
            pass
        _end_job(self._proc)  # also when the process ended alone: no handle is left open
        for pipe in (self._proc.stdin, self._proc.stdout):
            try:
                pipe.close()  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass

    def alive(self) -> bool:
        return not self._killed and self._proc.poll() is None


class ClaudeCliPool:
    """A VisionBackend on the ``claude`` command that keeps ``size`` long-lived processes.

    Each look takes a free process, clears its context (not on its first use), sends the message
    with the picture inline and reads events until the ``result``. Measured on a desktop PC: a
    median of about 1 s a look, against 7.5 s for ``ClaudeCliVision`` (Tasks#1889). The child has
    no tool and no MCP server, saves no session and loads no user or project settings
    (``--tools ""``, ``--restricted``, ``--strict-mcp-config``, ``--no-session-persistence``, an
    empty working folder). ``--disable-slash-commands`` is left out because ``/clear`` needs
    slash commands; with no tool, no skill can run. The model is pinned by ``model``; ``tier``,
    ``max_tokens`` and ``thinking`` are accepted for the common ``ask`` call and ignored.

    The child environment is ``child_environment()`` (no ``ANTHROPIC_*`` name, no
    ``CLAUDE_CODE_USE_*``; ``CLAUDE_CODE_OAUTH_TOKEN`` only when the parent has it) plus
    ``POOL_FIXED_ENV``. With ``think=False`` it also has ``POOL_NO_THINKING_ENV``
    (``CLAUDE_CODE_EXTRA_BODY``, which turns thinking off in the request body), so the model
    writes no thinking text; the default (``think=True``) leaves the command as it is. A parent's
    own ``CLAUDE_CODE_EXTRA_BODY`` or ``MAX_THINKING_TOKENS`` never reaches the child. A process
    that fails, times out or ends is killed and not given back; the next look starts a fresh one.
    A process is also dropped after ``recycle_after`` looks. If no process is free, a call waits up
    to ``wait_s`` and then raises ``VisionError``. While a call that is first in line waits
    (``priority.first_in_line``, the speech read), no other call takes a freed or a new process. A
    plan limit raises ``LimitReached`` and a missing sign-in ``NotLoggedIn``; neither is retried
    here. Safe to call from several threads. Call ``close()`` when done.
    """

    def __init__(
        self,
        command: str | Sequence[str] = DEFAULT_COMMAND,
        model: str = DEFAULT_STRONG_MODEL,
        size: int = POOL_SIZE,
        timeout: float = POOL_TIMEOUT_S,
        wait_s: float = POOL_WAIT_S,
        recycle_after: int = POOL_RECYCLE_AFTER,
        think: bool = True,
    ):
        self.command = _command_list(command, "ClaudeCliPool")
        if size < 1 or recycle_after < 1:
            raise VisionError("ClaudeCliPool needs size and recycle_after of at least 1")
        self.model = model
        self.size = size
        self.timeout = timeout
        self.wait_s = wait_s
        self.recycle_after = recycle_after
        self.think = think
        self._cond = threading.Condition()
        self._idle: list[_PoolChild] = []
        self._all: set[_PoolChild] = set()  # every live child, idle or busy
        self._starting = 0  # children being started: they count against ``size``
        # Calls in ``_acquire`` that are first in line. While there is one, the others sleep on, so
        # each wake is ``notify_all``: one ``notify`` could reach only a call that sleeps again.
        self._first_waiting = 0
        self._closed = False
        self._cwd = tempfile.mkdtemp(prefix="liftoff-claude-pool-")  # empty: no project settings

    def __enter__(self) -> ClaudeCliPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _argv(self) -> list[str]:
        return [
            *self.command,
            "-p",
            "--model", self.model,
            "--tools", "",
            *LOCKDOWN_ARGS,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
        ]  # fmt: skip

    def _spawn(self) -> _PoolChild:
        env = {**child_environment(), **POOL_FIXED_ENV}
        if not self.think:
            env.update(POOL_NO_THINKING_ENV)
        try:
            return _PoolChild(self._argv(), self._cwd, env)
        except OSError as exc:
            raise VisionError(f"claude command could not start: {type(exc).__name__}") from exc

    def _acquire(self) -> _PoolChild:
        first = is_first_in_line()
        deadline = time.monotonic() + self.wait_s
        dead: list[_PoolChild] = []
        try:
            with self._cond:
                self._first_waiting += first
                try:
                    while True:
                        if self._closed:
                            raise VisionError("The claude pool is closed")
                        if first or not self._first_waiting:  # else: leave it to the first
                            while self._idle:
                                child = self._idle.pop()
                                if child.alive():
                                    return child
                                self._all.discard(child)  # died while idle: a fresh one replaces it
                                dead.append(child)
                            if len(self._all) + self._starting < self.size:
                                self._starting += 1
                                break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise VisionError(
                                f"No claude process was free within {self.wait_s:g} s"
                            )
                        self._cond.wait(remaining)
                finally:
                    if first:
                        self._first_waiting -= 1
                        self._cond.notify_all()  # the others may take what is left
        finally:
            for child in dead:
                child.kill()
        return self._start()

    def _start(self) -> _PoolChild:
        """Start a process for a slot ``_acquire`` reserved, and register it."""
        child = None
        try:
            child = self._spawn()
        finally:
            with self._cond:
                self._starting -= 1
                if child is not None and not self._closed:
                    self._all.add(child)
                self._cond.notify_all()
        if self._closed:  # close() ran while the process started
            child.kill()
            raise VisionError("The claude pool is closed")
        return child

    def _release(self, child: _PoolChild, healthy: bool) -> None:
        keep = healthy and child.looks < self.recycle_after and child.alive()
        with self._cond:
            keep = keep and not self._closed
            if keep:
                self._idle.append(child)
            else:
                self._all.discard(child)
            self._cond.notify_all()
        if not keep:
            child.kill()

    def close(self) -> None:
        """End every process, busy ones included (their calls fail). Safe to call twice."""
        with self._cond:
            self._closed = True
            children = list(self._all)
            self._idle.clear()
            self._all.clear()
            self._cond.notify_all()
        for child in children:
            child.kill()
        shutil.rmtree(self._cwd, ignore_errors=True)

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        if prompt.lstrip().startswith("/"):  # the child would read it as a slash command
            raise VisionError("A prompt may not start with a slash")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image:
            data = base64.standard_b64encode(image).decode("ascii")
            source = {"type": "base64", "media_type": "image/jpeg", "data": data}
            content.append({"type": "image", "source": source})
        child = self._acquire()
        healthy = False
        timer = None
        try:
            deadline = time.monotonic() + self.timeout
            timer = threading.Timer(self.timeout, child.kill)  # also frees a blocked write
            timer.daemon = True
            timer.start()
            if child.looks > 0:
                child.send(_user_message(_CLEAR))
                self._read_result(child, deadline)
            child.send(_user_message(content))
            text, event = self._read_result(child, deadline)
            child.looks += 1
            healthy = True
        finally:
            if timer is not None:
                timer.cancel()
            self._release(child, healthy)
        if not text.strip():
            raise VisionError("The claude command returned no text")
        usage, complete = _reply_usage(event, self.model)
        return VisionReply(text, 0, 0, self.model, usage=usage, usage_complete=complete)

    def _read_result(self, child: _PoolChild, deadline: float) -> tuple[str, dict[str, Any]]:
        """Read events until the turn's ``result``; return its text and the event. Raise on any
        failure."""
        while True:
            try:
                line = child.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise VisionError(f"claude command timed out after {self.timeout:g} s") from None
            if line is None:
                if time.monotonic() >= deadline:  # the timer killed it
                    raise VisionError(f"claude command timed out after {self.timeout:g} s")
                raise VisionError("The claude process ended before it answered")
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "rate_limit_event":
                info = event.get("rate_limit_info")
                info = info if isinstance(info, dict) else event
                if info.get("status") == "rejected":
                    raise LimitReached("The plan behind the claude command is out of room")
            elif kind == "result":
                return self._result_text(event), event

    @staticmethod
    def _result_text(event: dict[str, Any]) -> str:
        """The text of a ``result`` event. ``is_error`` counts even if ``subtype`` says success."""
        result = event.get("result")
        text = result if isinstance(result, str) else ""
        if event.get("is_error") or str(event.get("subtype", "success")) != "success":
            head = text.lstrip()[:200]
            if head.startswith("You've hit your"):
                raise LimitReached("The plan behind the claude command is out of room")
            if head.startswith("Not logged in") or "/login" in head:
                raise NotLoggedIn(
                    f"The claude command is not signed in; sign it in on this host "
                    f"or set {TOKEN_ENV}"
                )
            raise VisionError("The claude command reported an error; run it by hand to see why")
        return text


class ClaudeCliTieredPool:
    """A VisionBackend on the ``claude`` command that sends each tier to its own model.

    ``ClaudeCliPool`` pins one model and ignores the tier, so a host on the subscription would run
    the cheap fast reads (clock, text) on the strong model. This backend keeps one
    ``ClaudeCliPool`` per tier: ``fast`` on ``fast_model`` (default ``claude-haiku-5-5``) and
    ``strong`` on ``strong_model`` (default ``claude-sonnet-5-5``), as ``AnthropicVision`` does.
    Each pool has ``size`` processes; the other arguments go to both pools, except
    ``fast_thinking``.
    The fast pool runs with thinking off (``think=False``, so ``POOL_NO_THINKING_ENV``):
    its answers are short JSON, and Haiku with thinking wrote a median of about 300 tokens for one,
    against about 57 without it (Tasks#2156). ``fast_thinking=True`` turns it back on. The strong
    pool always thinks, as before. A reply names the model of the pool that answered. An unknown
    tier raises ``VisionError``. Call ``close()`` when done.
    """

    def __init__(
        self,
        command: str | Sequence[str] = DEFAULT_COMMAND,
        fast_model: str = DEFAULT_FAST_MODEL,
        strong_model: str = DEFAULT_STRONG_MODEL,
        size: int = POOL_SIZE,
        timeout: float = POOL_TIMEOUT_S,
        wait_s: float = POOL_WAIT_S,
        recycle_after: int = POOL_RECYCLE_AFTER,
        fast_thinking: bool = False,
    ):
        def pool(model: str, think: bool) -> ClaudeCliPool:
            return ClaudeCliPool(command, model, size, timeout, wait_s, recycle_after, think)

        fast = pool(fast_model, fast_thinking)
        try:
            strong = pool(strong_model, True)
        except BaseException:
            fast.close()
            raise
        self.pools: dict[str, ClaudeCliPool] = {"fast": fast, "strong": strong}

    def __enter__(self) -> ClaudeCliTieredPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close both pools. Safe to call twice."""
        for pool in self.pools.values():
            pool.close()

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        pool = self.pools.get(tier)
        if pool is None:
            raise VisionError(f"Unknown tier: {tier!r}")
        return pool.ask(image, prompt, tier, max_tokens, thinking)
