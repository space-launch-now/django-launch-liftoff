"""The ``ENGINE`` setting and the engine numbers reach a watch (build plan U26).

No model call and no network call: a fake runner stands in for the modes runner.
"""

from dataclasses import fields
from datetime import timedelta

import pytest

from launch_liftoff import conf
from launch_liftoff.engine import hook
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.models import LiftoffAdminSettings
from launch_liftoff.services import due_watches, watch_launch
from launch_liftoff.types import StreamRef, WatchResult
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


class ParamsRunner:
    """A modes runner that takes ``params`` and keeps what it got."""

    def __init__(self):
        self.params = []

    def __call__(self, spec_for, deps, *, clock, sleep, stop, params):
        self.params.append(params)
        return WatchResult(outcome="liftoff", steps=1)


class PlainRunner:
    """A modes runner with the old shape: no ``params`` keyword."""

    def __init__(self):
        self.calls = 0

    def __call__(self, spec_for, deps, *, clock, sleep, stop):
        self.calls += 1
        return WatchResult(outcome="liftoff", steps=1)


def set_row(**values):
    row = LiftoffAdminSettings.load()
    for name, value in values.items():
        setattr(row, name, value)
    row.save()


def watch(rig, **kwargs):
    return watch_launch(lambda: None, rig.deps, clock=rig.clock, sleep=rig.sleep, **kwargs)


# --- watch_launch reads the ENGINE setting ---------------------------------------------------


def test_the_setting_modes_hands_the_watch_to_the_modes_runner():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)
    set_row(engine="modes")

    result = watch(rig)

    assert result.outcome == "liftoff"
    assert len(runner.params) == 1


def test_the_setting_rules_runs_the_old_loop():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)
    set_row(engine="rules")

    watch(rig)

    assert runner.params == []


def test_an_untouched_row_runs_the_modes_runner():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)
    set_row()

    watch(rig)

    assert len(runner.params) == 1


def test_an_explicit_argument_beats_the_setting():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)

    set_row(engine="modes")
    watch(rig, engine="rules")
    assert runner.params == []

    set_row(engine="rules")
    watch(rig, engine="modes")
    assert len(runner.params) == 1


def test_a_runner_without_a_params_keyword_still_runs():
    rig = Rig(timeline())
    runner = PlainRunner()
    hook.register_engine("modes", runner)
    watch(rig, engine="modes")
    assert runner.calls == 1


# --- The numbers reach the params of the next watch ------------------------------------------


def test_a_changed_number_reaches_the_params_of_the_next_watch_only():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)
    set_row(engine="modes", countdown_opens_s=45.0)

    watch(rig)
    first = runner.params[0]
    set_row(countdown_opens_s=20.0)
    watch(rig)

    assert first.countdown_opens_s == 45.0  # the watch that ran keeps its value
    assert runner.params[1].countdown_opens_s == 20.0
    assert runner.params[1].look_frames == conf.DEFAULTS["LOOK_FRAMES"]


def test_an_untouched_row_gives_the_default_params():
    rig = Rig(timeline())
    runner = ParamsRunner()
    hook.register_engine("modes", runner)
    watch(rig, engine="modes")
    assert runner.params == [EngineParams()]


def test_from_settings_reads_every_field_from_its_upper_case_name():
    seen = []

    def get(name):
        seen.append(name)
        return EngineParams.__dataclass_fields__[name.lower()].default

    assert EngineParams.from_settings(get) == EngineParams()
    # ``max_model_calls`` is a code default with no setting (Tasks#1919).
    assert sorted(seen) == sorted(
        f.name.upper() for f in fields(EngineParams) if f.name != "max_model_calls"
    )


# --- due_watches reads the setting too -------------------------------------------------------


def spec(rig):
    return rig.spec(streams=(YT,), status="Go for Launch")


def test_due_watches_takes_the_engine_and_the_start_window_from_the_settings():
    rig = Rig(timeline())
    s = spec(rig)
    now = NET - timedelta(seconds=600)
    set_row(enabled=True)
    assert due_watches([s], now) == []  # the default is modes: 10 minutes out is more than 300 s

    set_row(engine="rules")
    assert due_watches([s], now) == [s]  # rules: the 30-minute lead

    set_row(engine="modes")
    assert due_watches([s], now) == []
    set_row(watch_start_before_s=900.0)
    assert due_watches([s], now) == [s]


def test_due_watches_with_an_explicit_engine_ignores_the_setting():
    rig = Rig(timeline())
    s = spec(rig)
    set_row(enabled=True, engine="modes")
    assert due_watches([s], NET - timedelta(seconds=600), engine="rules") == [s]


# --- The two lists of names agree ------------------------------------------------------------

# Settings that no EngineParams field holds, and why.
NOT_PARAMS = {
    "EVENT_LOG_DAYS": "read by the event log unit (U32)",
    "TRUTH_TAIL_S": "read by the truth tracker unit (U33)",
}


def test_the_engine_params_and_the_settings_have_the_same_names():
    from launch_liftoff import admin

    numbers = {name.upper() for name in admin.ENGINE_FIELDS if name != "engine"}
    # ``max_model_calls`` is a code default with no setting (Tasks#1919).
    params = {f.name.upper() for f in fields(EngineParams) if f.name != "max_model_calls"}
    assert params <= set(conf.DEFAULTS), params - set(conf.DEFAULTS)  # a field with no setting
    assert numbers - params == set(NOT_PARAMS), numbers - params  # a setting with no field


def test_the_engine_names_in_conf_and_hook_are_the_same():
    assert conf.ENGINE_NAMES == hook.ENGINE_NAMES
