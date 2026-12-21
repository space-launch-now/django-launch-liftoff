"""The names a host imports from this module, in one place.

``from launch_liftoff import api`` (or ``from launch_liftoff.api import watch_launch``) gives a
host every name it uses today. The old paths (``launch_liftoff.services``, ``launch_liftoff.
engine.runner`` and the rest) keep working and hold the same objects.

Import it after ``django.setup()`` has run (in ``AppConfig.ready`` or later). Before that,
the models are not ready, and the first read of a model name raises ``AppRegistryNotReady``.
``launch_liftoff/__init__.py`` imports nothing, so ``INSTALLED_APPS`` can name the package before
that.

The Django admin is not part of this module, so a host without ``django.contrib.admin`` can
import it. A host with the admin imports ``LiftoffAdminSettingsAdmin`` from
``launch_liftoff.admin``.

The optional extras (``yt-dlp``, ``faster-whisper``, the Anthropic client) are imported by the
modules named here only when you build the object that needs them, so this import needs none.

Each name loads on first use (a module ``__getattr__``, PEP 562), so ``import launch_liftoff.api``
loads no heavy module (Pillow, numpy, OpenCV, the engine runner). A name is not cached here: each
read of ``api.<name>`` returns what its home module holds at that moment, so a patch at the home
module (``monkeypatch.setattr(runner, "make_runner", ...)``) reaches a caller that reads
``api.make_runner`` at call time. ``from launch_liftoff.api import x`` binds ``x`` once, at import.
``from launch_liftoff.api import *`` imports every name, heavy ones included, so a host that wants a
light start-up imports names one by one.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # never runs: it keeps the names visible to type checkers and editors
    from launch_liftoff import conf
    from launch_liftoff.backends.claude_cli import (
        DEFAULT_COMMAND,
        ClaudeCliPool,
        ClaudeCliTieredPool,
        ask_claude,
    )
    from launch_liftoff.engine import hook, runner, statuses
    from launch_liftoff.engine.pulses import Pulse
    from launch_liftoff.engine.runner import (
        WitnessContext,
        Witnesses,
        make_runner,
        register_modes_engine,
    )
    from launch_liftoff.engine.witness import Witness
    from launch_liftoff.errors import VisionError
    from launch_liftoff.models import (
        LiftoffAdminSettings,
        LiftoffCall,
        LiftoffDetection,
        LiftoffEvent,
        LiftoffScore,
        LiftoffSiteBreaker,
        LiftoffSwitch,
        LiftoffTruth,
        LiftoffWitnessEvent,
    )
    from launch_liftoff.notify import detection_notification, event_notification
    from launch_liftoff.services import due_watches, streams_from_vid_urls, watch_launch
    from launch_liftoff.sources.ytdlp import YtDlpFrameSource
    from launch_liftoff.testing import FakeFrameSource, FakeStream
    from launch_liftoff.transcribers.faster_whisper import FasterWhisperTranscriber
    from launch_liftoff.truth import STATUS_IDS
    from launch_liftoff.types import Deps, LaunchSpec, LiveCheck, Notification, WatchResult

# name -> (home module, attribute there). An attribute of ``None`` means the name is the module.
_HOME: dict[str, tuple[str, str | None]] = {
    "ClaudeCliPool": ("launch_liftoff.backends.claude_cli", "ClaudeCliPool"),
    "ClaudeCliTieredPool": ("launch_liftoff.backends.claude_cli", "ClaudeCliTieredPool"),
    "DEFAULT_COMMAND": ("launch_liftoff.backends.claude_cli", "DEFAULT_COMMAND"),
    "Deps": ("launch_liftoff.types", "Deps"),
    "FakeFrameSource": ("launch_liftoff.testing", "FakeFrameSource"),
    "FakeStream": ("launch_liftoff.testing", "FakeStream"),
    "FasterWhisperTranscriber": (
        "launch_liftoff.transcribers.faster_whisper",
        "FasterWhisperTranscriber",
    ),
    "LaunchSpec": ("launch_liftoff.types", "LaunchSpec"),
    "LiftoffAdminSettings": ("launch_liftoff.models", "LiftoffAdminSettings"),
    "LiftoffCall": ("launch_liftoff.models", "LiftoffCall"),
    "LiftoffDetection": ("launch_liftoff.models", "LiftoffDetection"),
    "LiftoffEvent": ("launch_liftoff.models", "LiftoffEvent"),
    "LiftoffScore": ("launch_liftoff.models", "LiftoffScore"),
    "LiftoffSiteBreaker": ("launch_liftoff.models", "LiftoffSiteBreaker"),
    "LiftoffSwitch": ("launch_liftoff.models", "LiftoffSwitch"),
    "LiftoffTruth": ("launch_liftoff.models", "LiftoffTruth"),
    "LiftoffWitnessEvent": ("launch_liftoff.models", "LiftoffWitnessEvent"),
    "LiveCheck": ("launch_liftoff.types", "LiveCheck"),
    "Notification": ("launch_liftoff.types", "Notification"),
    "Pulse": ("launch_liftoff.engine.pulses", "Pulse"),
    "STATUS_IDS": ("launch_liftoff.truth", "STATUS_IDS"),
    "VisionError": ("launch_liftoff.errors", "VisionError"),
    "WatchResult": ("launch_liftoff.types", "WatchResult"),
    "Witness": ("launch_liftoff.engine.witness", "Witness"),
    "WitnessContext": ("launch_liftoff.engine.runner", "WitnessContext"),
    "Witnesses": ("launch_liftoff.engine.runner", "Witnesses"),
    "YtDlpFrameSource": ("launch_liftoff.sources.ytdlp", "YtDlpFrameSource"),
    "ask_claude": ("launch_liftoff.backends.claude_cli", "ask_claude"),
    "conf": ("launch_liftoff.conf", None),
    "detection_notification": ("launch_liftoff.notify", "detection_notification"),
    "due_watches": ("launch_liftoff.services", "due_watches"),
    "event_notification": ("launch_liftoff.notify", "event_notification"),
    "hook": ("launch_liftoff.engine.hook", None),
    "make_runner": ("launch_liftoff.engine.runner", "make_runner"),
    "register_modes_engine": ("launch_liftoff.engine.runner", "register_modes_engine"),
    "runner": ("launch_liftoff.engine.runner", None),
    "statuses": ("launch_liftoff.engine.statuses", None),
    "streams_from_vid_urls": ("launch_liftoff.services", "streams_from_vid_urls"),
    "watch_launch": ("launch_liftoff.services", "watch_launch"),
}

__all__ = [
    "DEFAULT_COMMAND",
    "STATUS_IDS",
    "ClaudeCliPool",
    "ClaudeCliTieredPool",
    "Deps",
    "FakeFrameSource",
    "FakeStream",
    "FasterWhisperTranscriber",
    "LaunchSpec",
    "LiftoffAdminSettings",
    "LiftoffCall",
    "LiftoffDetection",
    "LiftoffEvent",
    "LiftoffScore",
    "LiftoffSiteBreaker",
    "LiftoffSwitch",
    "LiftoffTruth",
    "LiftoffWitnessEvent",
    "LiveCheck",
    "Notification",
    "Pulse",
    "VisionError",
    "WatchResult",
    "Witness",
    "WitnessContext",
    "Witnesses",
    "YtDlpFrameSource",
    "ask_claude",
    "conf",
    "detection_notification",
    "due_watches",
    "event_notification",
    "hook",
    "make_runner",
    "register_modes_engine",
    "runner",
    "statuses",
    "streams_from_vid_urls",
    "watch_launch",
]


def __getattr__(name: str) -> Any:
    try:
        module, attribute = _HOME[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    found = importlib.import_module(module)
    return found if attribute is None else getattr(found, attribute)


def __dir__() -> list[str]:
    return list(__all__)
