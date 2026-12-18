import socket
import subprocess
from datetime import UTC, datetime

import pytest

from launch_liftoff.types import LaunchSpec, StreamRef
from tests.helpers import POSTER, posted

NET = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_network_or_tools(monkeypatch):
    """Fail any socket connect, and any subprocess that starts yt-dlp, ffmpeg or claude."""

    def refuse_connect(self, *args, **kwargs):
        raise AssertionError(f"Network call in a test: {args}")

    def refuse_create(*args, **kwargs):
        raise AssertionError(f"Network call in a test: {args}")

    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    monkeypatch.setattr(socket, "create_connection", refuse_create)

    real_popen = subprocess.Popen

    class GuardedPopen(real_popen):
        def __init__(self, args, *a, **kw):
            first = args if isinstance(args, str) else (args[0] if args else "")
            name = str(first).replace("\\", "/").rsplit("/", 1)[-1].lower()
            if name.startswith(("yt-dlp", "ffmpeg", "ffprobe", "claude")):
                raise AssertionError(f"Subprocess in a test: {first}")
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", GuardedPopen)


@pytest.fixture
def net():
    return NET


@pytest.fixture
def make_spec():
    """Build a LaunchSpec around NET with a window of one hour from NET."""
    from datetime import timedelta

    def build(**overrides):
        fields = {
            "key": "launch-1",
            "name": "Test Launch",
            "net": NET,
            "window_start": NET,
            "window_end": NET + timedelta(hours=1),
            "open": True,
            "streams": (StreamRef(kind="youtube", url="https://example.invalid/live"),),
            "enabled": True,
        }
        fields.update(overrides)
        return LaunchSpec(**fields)

    return build


@pytest.fixture
def poster(settings):
    """Name the fake replay poster of ``tests.helpers``, with no report posted yet."""
    posted.clear()
    settings.LAUNCH_LIFTOFF = {"REPLAY_POSTER": POSTER}


@pytest.fixture
def liftoff_settings(settings, db):
    """Switch the module on with NOTIFY live and the modes engine.

    Call it again with overrides to change them.

    The settings row wins once it exists, so each call drops the row. The next read makes it
    again from the new dict.
    """
    from launch_liftoff.models import LiftoffAdminSettings

    def apply(**overrides):
        settings.LAUNCH_LIFTOFF = {
            "ENABLED": True,
            "NOTIFY": "live",
            "ENGINE": "modes",
            **overrides,
        }
        LiftoffAdminSettings.objects.all().delete()  # queryset delete: the model's is a no-op

    apply()
    return apply
