"""Transcribers for `Deps.transcriber`, and `load_transcriber` for the `TRANSCRIBER` setting."""

from __future__ import annotations

import importlib
from typing import Any

from launch_liftoff.errors import LiftoffError
from launch_liftoff.transcribers.faster_whisper import FasterWhisperTranscriber
from launch_liftoff.types import Transcriber

__all__ = ["FasterWhisperTranscriber", "load_transcriber"]

# Names the ``TRANSCRIBER`` setting may hold besides a dotted path.
_BUILT_IN: dict[str, type] = {"faster_whisper": FasterWhisperTranscriber}


def load_transcriber(name: str | None = None, **kwargs: Any) -> Transcriber:
    """Build the transcriber that the ``TRANSCRIBER`` setting names.

    ``name`` is ``faster_whisper`` or a dotted path to a class (``package.module.Class``).
    ``None`` reads the setting. ``kwargs`` go to the class. Building loads no model: the
    ``faster_whisper`` one loads its weights at the first ``transcribe``.
    """
    if name is None:
        from launch_liftoff import conf

        name = str(conf.get("TRANSCRIBER"))
    factory = _BUILT_IN.get(name) or _import_class(name)
    try:
        return factory(**kwargs)
    except Exception as exc:
        raise LiftoffError(f"could not build the transcriber {name!r}: {exc}") from exc


def _import_class(dotted: str) -> type:
    module_name, _, attr = dotted.replace(":", ".").rpartition(".")
    if not module_name:
        known = ", ".join(sorted(_BUILT_IN))
        raise LiftoffError(f"unknown transcriber {dotted!r} (use {known} or a dotted path)")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise LiftoffError(f"could not load the transcriber {dotted!r}: {exc}") from exc
