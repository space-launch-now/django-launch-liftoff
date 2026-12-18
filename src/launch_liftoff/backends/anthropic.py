"""``AnthropicVision``: the VisionBackend for the Anthropic API (extra ``[anthropic]``).

The host passes a client or an API key. This module never reads the environment or Vault.
"""

from __future__ import annotations

import base64
from typing import Any

from launch_liftoff.errors import VisionError
from launch_liftoff.types import ModelTokens, Tier, VisionReply

DEFAULT_FAST_MODEL = "claude-haiku-5-5"
DEFAULT_STRONG_MODEL = "claude-sonnet-5-5"

# The frozen strong look (Tasks#1865): ``claude-sonnet-5-5``, a 600 token cap, extra thinking off.
# ``claude-sonnet-5-5`` rejects ``{"type": "disabled"}`` with a 400; ``between_tools`` is its lowest
# thinking setting (it turns off the up-front thinking). Pass these to ``ask`` or the constructor.
FROZEN_LOOK_MAX_TOKENS = 600
FROZEN_LOOK_THINKING: dict[str, str] = {"type": "between_tools"}


class AnthropicVision:
    def __init__(
        self,
        client: Any = None,
        api_key: str | None = None,
        fast_model: str = DEFAULT_FAST_MODEL,
        strong_model: str = DEFAULT_STRONG_MODEL,
        max_tokens: int = 8192,
        timeout: float = 60.0,
        thinking: dict[str, Any] | None = None,
    ):
        if client is None:
            if not api_key:
                raise VisionError("AnthropicVision needs a client or an api_key")
            try:
                import anthropic
            except ImportError as exc:
                raise VisionError(
                    "The anthropic package is not installed (pip install django-launch-liftoff"
                    "[anthropic])"
                ) from exc
            client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self.client = client
        self.models = {"fast": fast_model, "strong": strong_model}
        self.max_tokens = max_tokens
        self.thinking = thinking

    def ask(
        self,
        image: bytes,
        prompt: str,
        tier: Tier,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> VisionReply:
        """Send an image (or none, for a text prompt) and return the reply text and token use.

        ``max_tokens`` and ``thinking`` apply to this call; unset, the constructor values hold
        (and no ``thinking`` field is sent when neither is set).
        """
        model = self.models.get(tier)
        if model is None:
            raise VisionError(f"Unknown tier: {tier!r}")
        content: list[dict[str, Any]] = []
        if image:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(image).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        thinking = thinking if thinking is not None else self.thinking
        if thinking is not None:
            request["thinking"] = thinking
        try:
            response = self.client.messages.create(**request)
        except VisionError:
            raise
        except Exception as exc:  # every API, network and timeout error maps to VisionError
            raise VisionError(f"{type(exc).__name__}: {exc}") from exc
        try:
            text = "".join(
                block.text for block in response.content if getattr(block, "type", "text") == "text"
            )
            usage = response.usage
            tokens_in, tokens_out = int(usage.input_tokens), int(usage.output_tokens)
        except (AttributeError, TypeError, ValueError) as exc:
            raise VisionError("Unreadable response from the Anthropic API") from exc
        if not text.strip():
            raise VisionError("The Anthropic API returned no text")
        model = getattr(response, "model", None) or model
        spent = ModelTokens.from_usage(model, usage)  # None when unreadable; never raises
        return VisionReply(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=model,
            usage=(spent,) if spent else (),
        )
