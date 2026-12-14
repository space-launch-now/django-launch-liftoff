"""The names a host imports from this module, in one place.

``from launch_liftoff import api`` (or ``from launch_liftoff.api import watch_launch``) gives a
host every name it uses today. The old paths (``launch_liftoff.services``, ``launch_liftoff.
engine.runner`` and the rest) keep working and hold the same objects.

Import it after ``django.setup()`` has run (in ``AppConfig.ready`` or later). Before that,
the models are not ready and the import raises ``AppRegistryNotReady``. ``launch_liftoff/
__init__.py`` imports nothing, so ``INSTALLED_APPS`` can name the package before that.

The Django admin is not part of this module, so a host without ``django.contrib.admin`` can
import it. A host with the admin imports ``LiftoffAdminSettingsAdmin`` from
``launch_liftoff.admin``.

The optional extras (``yt-dlp``, ``faster-whisper``, the Anthropic client) are imported by the
modules named here only when you build the object that needs them, so this import needs none.
"""

from __future__ import annotations

from launch_liftoff import conf
from launch_liftoff.backends.claude_cli import DEFAULT_COMMAND, ClaudeCliPool
from launch_liftoff.engine import hook, runner, statuses
from launch_liftoff.engine.pulses import Pulse
from launch_liftoff.engine.runner import (
    WitnessContext,
    Witnesses,
    make_runner,
    register_modes_engine,
)
from launch_liftoff.engine.witness import Witness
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

__all__ = [
    "DEFAULT_COMMAND",
    "STATUS_IDS",
    "ClaudeCliPool",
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
    "WatchResult",
    "Witness",
    "WitnessContext",
    "Witnesses",
    "YtDlpFrameSource",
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
