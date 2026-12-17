"""What the host app imports from this module must keep working (Tasks#1939).

``HOST_IMPORTS`` is every ``launch_liftoff`` import in ``src/`` and ``tests/`` of the host
(SpaceLaunchNow-Terminus, ``origin/main`` at ``53b7e7c``; the scan of ``74fb174`` gave the same
list). It came from an AST scan (``ast.parse``, each ``Import`` and ``ImportFrom`` node whose
module starts with ``launch_liftoff``, at any depth in the file, so an import inside a function
counts), not from a text search. ``HOST_ATTRIBUTES`` is each attribute that the host reads from
an imported module (``conf.get``, ``hook.MODES`` ...), from the same scan.

A rename or a move in this module that breaks one of these breaks the host. Change a name here
only after the host stops importing it.
"""

import importlib
import os
import subprocess
import sys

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

# What the released host's ``claude`` reader (``sln_launch_watch/claude_cli.py``) imports from the
# home modules, private names included. They need not be in ``api``: the next host release asks
# ``api.ask_claude`` instead (Tasks#1988). Until then, a rename here breaks the host.
HOST_READER_IMPORTS = [
    ("launch_liftoff.backends.claude_cli", "DEFAULT_COMMAND"),
    ("launch_liftoff.backends.claude_cli", "KILL_GRACE_S"),
    ("launch_liftoff.backends.claude_cli", "LOCKDOWN_ARGS"),
    ("launch_liftoff.backends.claude_cli", "_kill_tree"),
    ("launch_liftoff.backends.claude_cli", "_own_group"),
    ("launch_liftoff.backends.claude_cli", "_scrub"),
    ("launch_liftoff.backends.claude_cli", "child_environment"),
    ("launch_liftoff.errors", "VisionError"),
    ("launch_liftoff.parse", "extract_json"),
]

# The admin class is not in ``api``: ``launch_liftoff.admin`` needs ``django.contrib.admin``.
HOST_ADMIN_MODULE = "launch_liftoff.admin"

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


@pytest.mark.parametrize(
    ("module", "name"), [pair for pair in HOST_IMPORTS if pair[0] != HOST_ADMIN_MODULE]
)
def test_the_public_api_exports_each_host_import_as_the_same_object(module, name):
    assert name in api.__all__
    assert getattr(api, name) is resolve(module, name)


@pytest.mark.parametrize(("module", "name"), HOST_READER_IMPORTS)
def test_every_import_of_the_released_host_reader_resolves(module, name):
    assert hasattr(importlib.import_module(module), name)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("launch_liftoff.backends.claude_cli", "DEFAULT_COMMAND"),
        ("launch_liftoff.backends.claude_cli", "ask_claude"),
        ("launch_liftoff.errors", "VisionError"),
    ],
)
def test_the_public_api_gives_a_host_all_it_needs_to_ask_claude(module, name):
    assert name in api.__all__
    assert getattr(api, name) is resolve(module, name)


def test_the_public_api_exports_only_names_that_exist():
    assert len(set(api.__all__)) == len(api.__all__)
    for name in api.__all__:
        assert hasattr(api, name), name


def test_the_app_is_still_named_launch_liftoff():
    from django.apps import apps

    assert apps.get_app_config(HOST_APP).label == "launch_liftoff"


NO_ADMIN_SETTINGS = """
SECRET_KEY = "x"
USE_TZ = True
INSTALLED_APPS = ["django.contrib.contenttypes", "django.contrib.auth", "launch_liftoff"]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
"""


def run_python(tmp_path, code):
    (tmp_path / "noadmin_settings.py").write_text(NO_ADMIN_SETTINGS)
    env = {**os.environ, "DJANGO_SETTINGS_MODULE": "noadmin_settings", "PYTHONPATH": str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )


def test_the_api_imports_without_the_admin_app(tmp_path):
    done = run_python(tmp_path, "import django; django.setup(); import launch_liftoff.api")
    assert done.returncode == 0, done.stderr


def test_the_api_needs_django_setup_first(tmp_path):
    # The import itself is lazy now; the first read of a model name needs the app registry.
    done = run_python(tmp_path, "import launch_liftoff.api as api; api.LiftoffEvent")
    assert done.returncode != 0
    assert "AppRegistryNotReady" in done.stderr


HEAVY = [
    "PIL",
    "numpy",
    "cv2",
    "faster_whisper",
    "yt_dlp",
    "launch_liftoff.engine.runner",
    "launch_liftoff.testing",
    "launch_liftoff.sheet",
    "launch_liftoff.engine.strip",
]

# What a host does at start-up: import ``hook`` from the API and register an engine.
HOST_READY = """
import django; django.setup()
{body}
import sys
heavy = {heavy!r}
print(repr(sorted(k for k in sys.modules if any(k == h or k.startswith(h + ".") for h in heavy))))
"""


def loaded_heavy(tmp_path, body):
    done = run_python(tmp_path, HOST_READY.format(body=body, heavy=HEAVY))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_importing_the_api_loads_no_heavy_module(tmp_path):
    assert loaded_heavy(tmp_path, "import launch_liftoff.api") == "[]"


def test_the_host_start_up_loads_no_heavy_module(tmp_path):
    body = (
        "from launch_liftoff.api import hook\n"
        "hook.register_engine(hook.MODES, lambda *a, **k: None)\n"
        "from launch_liftoff import api\n"
        "api.conf, api.hook, api.statuses"
    )
    assert loaded_heavy(tmp_path, body) == "[]"


def test_a_heavy_name_loads_its_module_on_first_read(tmp_path):
    out = loaded_heavy(tmp_path, "from launch_liftoff import api; api.make_runner")
    assert "launch_liftoff.engine.runner" in out


def test_the_lazy_table_and_the_export_list_name_the_same_names():
    assert set(api._HOME) == set(api.__all__)


def test_dir_lists_every_public_name():
    assert sorted(dir(api)) == sorted(api.__all__)


def test_an_unknown_name_raises_attribute_error_with_the_module_name():
    with pytest.raises(AttributeError, match="launch_liftoff.api"):
        api.no_such_name  # noqa: B018


def test_star_import_gives_every_public_name():
    scope: dict = {}
    exec("from launch_liftoff.api import *", scope)  # noqa: S102
    assert set(api.__all__) <= set(scope)


def test_a_patch_at_the_home_module_is_seen_through_the_api(monkeypatch):
    from launch_liftoff.engine import runner

    before = api.make_runner
    sentinel = object()
    monkeypatch.setattr(runner, "make_runner", sentinel)
    assert api.make_runner is sentinel
    monkeypatch.undo()
    assert api.make_runner is before
