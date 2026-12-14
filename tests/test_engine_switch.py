"""``watch_launch`` hands every watch to the modes runner (build plan U3).

The rules engine was removed (Tasks#1941): ``modes`` is the only engine. No model call, no
network call.
"""

import logging

import pytest

from launch_liftoff import conf
from launch_liftoff.engine import hook
from launch_liftoff.errors import LiftoffError
from launch_liftoff.models import LiftoffAdminSettings, LiftoffDetection
from launch_liftoff.services import watch_launch
from launch_liftoff.types import WatchResult
from tests.scenario import Rig, timeline

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture(autouse=True)
def forget_the_warning(monkeypatch):
    monkeypatch.setattr(conf, "_warned_stored_rules", False)


class FakeRunner:
    def __init__(self, result=None):
        self.result = result or WatchResult(outcome="liftoff", steps=7)
        self.calls = []

    def __call__(self, spec_for, deps, *, clock, sleep, stop):
        self.calls.append((spec_for, deps, clock, sleep, stop))
        return self.result


def test_the_modes_runner_gets_the_same_arguments_and_its_result_comes_back():
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    spec_for = lambda: rig.spec()  # noqa: E731
    stop = object()

    result = watch_launch(spec_for, rig.deps, clock=rig.clock, sleep=rig.sleep, stop=stop)

    assert result is runner.result
    assert runner.calls == [(spec_for, rig.deps, rig.clock, rig.sleep, stop)]
    assert LiftoffDetection.objects.count() == 0  # no watch ran: the fake runner made no row


def test_the_modes_runner_gets_the_deps_clock_when_no_clock_is_passed():
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    watch_launch(lambda: rig.spec(), rig.deps)
    assert runner.calls[0][2] is rig.deps.clock


def test_no_runner_registered_is_refused():
    rig = Rig(timeline())
    with pytest.raises(LiftoffError, match="the modes engine is not built") as caught:
        watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep)
    assert "rules" not in str(caught.value)
    assert LiftoffDetection.objects.count() == 0


@pytest.mark.parametrize("name", ["modes", "rules", "fast"])
def test_watch_launch_has_no_engine_argument(name):
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    with pytest.raises(TypeError):
        watch_launch(lambda: rig.spec(), rig.deps, engine=name)
    assert runner.calls == []


def test_only_the_modes_engine_can_be_registered():
    with pytest.raises(ValueError, match="removed"):
        hook.register_engine("rules", FakeRunner())
    with pytest.raises(ValueError, match="unknown engine"):
        hook.register_engine("other", FakeRunner())


# --- The ``ENGINE`` setting: modes is accepted, rules is an error -----------------------------


def test_a_host_dict_with_engine_rules_is_an_error_that_says_it_was_removed(settings):
    settings.LAUNCH_LIFTOFF = {"ENGINE": "rules"}
    with pytest.raises(ValueError, match="'rules' was removed in this version"):
        LiftoffAdminSettings.load()  # the row is made from the dict
    with conf.ignore_admin(), pytest.raises(ValueError, match="was removed"):
        conf.get("ENGINE")


def test_a_host_dict_with_an_unknown_engine_is_an_error(settings):
    settings.LAUNCH_LIFTOFF = {"ENGINE": "fast"}
    with conf.ignore_admin(), pytest.raises(ValueError, match="unknown engine 'fast'"):
        conf.get("ENGINE")


def test_a_host_dict_with_engine_modes_is_accepted(settings):
    settings.LAUNCH_LIFTOFF = {"ENGINE": "modes"}
    assert LiftoffAdminSettings.load().engine == "modes"
    assert conf.engine_name() == "modes"


def test_a_settings_row_that_still_says_rules_runs_modes_and_warns_once(caplog):
    """Migration 0003 gave ``rules`` as the default; a host that never changed the row has it."""
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    row = LiftoffAdminSettings.load()
    row.engine = "rules"
    row.save()

    with caplog.at_level(logging.WARNING, logger="launch_liftoff.conf"):
        first = watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep)
        second = watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep)

    assert first is runner.result and second is runner.result
    assert len(runner.calls) == 2
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "'rules'" in warnings[0] and "removed" in warnings[0]


def test_a_settings_row_with_an_unknown_engine_is_refused_before_the_watch_starts():
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    LiftoffAdminSettings.load()
    LiftoffAdminSettings.objects.filter(pk=1).update(engine="fast")
    with pytest.raises(ValueError, match="unknown engine 'fast'"):
        watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep)
    assert runner.calls == []
