"""``ClaudeCliVision``: a development VisionBackend that runs the ``claude`` command.

It proves plumbing, not accuracy: the command is slow (about 7.5 s a call) and its answers differ
from the API's (Tasks#1865 part 2: they agreed on 50 of 60 looks). Never quote its answers as a
result of the detector. It runs on the owner's subscription, so it reports no tokens and costs
nothing. ``ANTHROPIC_API_KEY`` is removed from the child's environment only; the parent's
environment is never changed. This module never reads Vault.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.types import Tier, VisionReply

DEFAULT_COMMAND = "claude"
DEFAULT_MODEL = "sonnet"
IMAGE_NAME = "image.jpg"
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


class ClaudeCliVision:
    def __init__(
        self,
        command: str | Sequence[str] = DEFAULT_COMMAND,
        model: str = DEFAULT_MODEL,
        timeout: float = 180.0,
    ):
        self.command = [command] if isinstance(command, str) else list(command)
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
        with tempfile.TemporaryDirectory(prefix="liftoff-claude-") as folder:
            text = prompt
            if image:
                path = os.path.join(folder, IMAGE_NAME)
                with open(path, "wb") as fh:
                    fh.write(image)
                text = f"{prompt}\n\nThe picture is the file {path}. Read it with the Read tool."
            argv = [
                *self.command,
                "-p",
                text,
                "--model",
                self.model,
                "--allowedTools",
                "Read",
                "--output-format",
                "json",
            ]
            # Child only: the parent's environment keeps its key.
            env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
            try:
                done = subprocess.run(
                    argv,
                    cwd=folder,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise VisionError(f"claude command timed out after {self.timeout:g} s") from exc
            except OSError as exc:
                raise VisionError(f"claude command could not start: {exc}") from exc
        if done.returncode != 0:
            tail = (done.stderr or done.stdout or "").strip()[-300:]
            raise VisionError(f"claude command failed (exit {done.returncode}): {tail}")
        return VisionReply(
            text=self._result_text(done.stdout), tokens_in=0, tokens_out=0, model=self.model
        )

    @staticmethod
    def _result_text(output: str) -> str:
        """The ``result`` text of the command's JSON output (which may sit in a code fence)."""
        body = output.strip()
        try:
            data = json.loads(body)
        except ValueError:
            fenced = _FENCE.search(body)
            try:
                data = json.loads(fenced.group(1).strip()) if fenced else None
            except ValueError:
                data = None
            if data is None:
                raise VisionError("The claude command did not return JSON") from None
        if isinstance(data, list):  # a verbose run prints a list of events; the result is last
            data = next(
                (x for x in reversed(data) if isinstance(x, dict) and x.get("type") == "result"),
                None,
            )
        if not isinstance(data, dict):
            raise VisionError("Unreadable output from the claude command")
        result = data.get("result")
        if data.get("is_error"):
            raise VisionError(f"The claude command reported an error: {str(result)[:300]}")
        if not isinstance(result, str) or not result.strip():
            raise VisionError("The claude command returned no text")
        return result
