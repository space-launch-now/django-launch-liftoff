"""What the host app imports from this module must keep working (Tasks#1939).

``HOST_IMPORTS`` is every ``launch_liftoff`` import in ``src/`` and ``tests/`` of the host
(SpaceLaunchNow-Terminus, ``origin/main`` at ``74fb174``). It came from an AST scan (``ast.parse``,
each ``Import`` and ``ImportFrom`` node whose module starts with ``launch_liftoff``, at any depth in
the file, so an import inside a function counts), not from a text search. ``HOST_ATTRIBUTES`` is
each attribute that the host reads from an imported module (``conf.get``, ``hook.MODES`` ...),
from the same scan.

A rename or a move in this module that breaks one of these breaks the host. Change a name here
only after the host stops importing it.
"""

import importlib

import pytest

from launch_liftoff import api

# (module path, name that the host imports from it)
HOST_IMPORTS = [
    ("launch_liftoff", "conf"),
    ("launch_liftoff.admin", "LiftoffAdminSettingsAdmin"),
    ("launch_liftoff.backends.claude_cli", "ClaudeCliPool"),
    ("launch_liftoff.backends.claude_cli", "DEFAULT_COMMAND"),
    ("launch_liftoff.engine", "hook"),
    ("launch_liftoff.engine", "runner"),
    ("launch_liftoff.engine", "statuses"),
    ("launch_liftoff.engine.pulses", "Pulse"),
    ("launch_liftoff.engine.runner", "WitnessContext"),
    ("launch_liftoff.engine.runner", "Witnesses"),
    ("launch_liftoff.engine.runner", "make_runner"),
    ("launch_liftoff.engine.runner", "register_modes_engine"),
    ("launch_liftoff.engine.witness", "Witness"),
    ("launch_liftoff.models", "LiftoffAdminSettings"),
    ("launch_liftoff.models", "LiftoffCall"),
    ("launch_liftoff.models", "LiftoffDetection"),
    ("launch_liftoff.models", "LiftoffEvent"),
    ("launch_liftoff.models", "LiftoffScore"),
    ("launch_liftoff.models", "LiftoffSiteBreaker"),
    ("launch_liftoff.models", "LiftoffSwitch"),
    ("launch_liftoff.models", "LiftoffTruth"),
    ("launch_liftoff.models", "LiftoffWitnessEvent"),
    ("launch_liftoff.notify", "detection_notification"),
    ("launch_liftoff.notify", "event_notification"),
    ("launch_liftoff.services", "due_watches"),
    ("launch_liftoff.services", "streams_from_vid_urls"),
    ("launch_liftoff.services", "watch_launch"),
    ("launch_liftoff.sources.ytdlp", "YtDlpFrameSource"),
    ("launch_liftoff.testing", "FakeFrameSource"),
    ("launch_liftoff.testing", "FakeStream"),
    ("launch_liftoff.transcribers.faster_whisper", "FasterWhisperTranscriber"),
    ("launch_liftoff.truth", "STATUS_IDS"),
    ("launch_liftoff.types", "Deps"),
    ("launch_liftoff.types", "LaunchSpec"),
    ("launch_liftoff.types", "LiveCheck"),
    ("launch_liftoff.types", "Notification"),
    ("launch_liftoff.types", "WatchResult"),
]

# (module path, attribute that the host reads from the module)
HOST_ATTRIBUTES = [
    ("launch_liftoff.conf", "get"),
    ("launch_liftoff.conf", "notify_mode"),
    ("launch_liftoff.engine.hook", "MODES"),
    ("launch_liftoff.engine.hook", "get_engine"),
    ("launch_liftoff.engine.hook", "register_engine"),
    ("launch_liftoff.engine.statuses", "FAILURE"),
    ("launch_liftoff.engine.statuses", "GO_FOR_LAUNCH"),
    ("launch_liftoff.engine.statuses", "HOLD"),
    ("launch_liftoff.engine.statuses", "IN_FLIGHT"),
    ("launch_liftoff.engine.statuses", "LAUNCH_STATUSES"),
    ("launch_liftoff.engine.statuses", "PARTIAL_FAILURE"),
    ("launch_liftoff.engine.statuses", "SUCCESS"),
    ("launch_liftoff.engine.statuses", "TBC"),
    ("launch_liftoff.engine.statuses", "TBD"),
    ("launch_liftoff.engine.statuses", "launch_status_name"),
]

# The host lists the app in INSTALLED_APPS by this name; the app label stays ``launch_liftoff``.
HOST_APP = "launch_liftoff"


def resolve(module: str, name: str):
    """What ``from <module> import <name>`` gives (a name, or a submodule of a package)."""
    found = importlib.import_module(module)
    if hasattr(found, name):
        return getattr(found, name)
    return importlib.import_module(f"{module}.{name}")


@pytest.mark.parametrize(("module", "name"), HOST_IMPORTS)
def test_every_host_import_resolves(module, name):
    assert resolve(module, name) is not None


@pytest.mark.parametrize(("module", "name"), HOST_ATTRIBUTES)
def test_every_host_attribute_resolves(module, name):
    assert hasattr(importlib.import_module(module), name)


@pytest.mark.parametrize(("module", "name"), HOST_IMPORTS)
def test_the_public_api_exports_each_host_import_as_the_same_object(module, name):
    assert name in api.__all__
    assert getattr(api, name) is resolve(module, name)


def test_the_public_api_exports_only_names_that_exist():
    assert len(set(api.__all__)) == len(api.__all__)
    for name in api.__all__:
        assert hasattr(api, name), name


def test_the_app_is_still_named_launch_liftoff():
    from django.apps import apps

    assert apps.get_app_config(HOST_APP).label == "launch_liftoff"


# The private names that ``engine/persist.py`` borrowed, before they were public. Tests of this
# repo import three of them; they stay importable from their old place for now.
def test_the_old_private_names_that_tests_import_still_resolve_to_the_public_ones():
    from launch_liftoff import attempts, notify, services

    assert services._take_lease is attempts.take_lease
    assert services._notify_event is notify.notify_event
    assert notify._notify_event is notify.notify_event
    assert services.LEASED is attempts.LEASED
