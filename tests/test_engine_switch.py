"""The engine switch in ``watch_launch`` (build plan U3). No model call, no network call."""

import pytest

from launch_liftoff.engine import hook
from launch_liftoff.errors import LiftoffError
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import watch_launch
from launch_liftoff.types import WatchResult
from tests.scenario import Rig, timeline

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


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

    result = watch_launch(
        spec_for, rig.deps, clock=rig.clock, sleep=rig.sleep, stop=stop, engine="modes"
    )

    assert result is runner.result
    assert runner.calls == [(spec_for, rig.deps, rig.clock, rig.sleep, stop)]
    assert LiftoffDetection.objects.count() == 0  # the old loop did not run


def test_the_modes_runner_gets_the_deps_clock_when_no_clock_is_passed():
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    watch_launch(lambda: rig.spec(), rig.deps, engine="modes")
    assert runner.calls[0][2] is rig.deps.clock


def test_modes_before_the_runner_exists_is_refused():
    rig = Rig(timeline())
    with pytest.raises(LiftoffError, match="the modes engine is not built"):
        watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep, engine="modes")
    assert LiftoffDetection.objects.count() == 0


@pytest.mark.parametrize("name", ["fast", "", "MODES", "Rules"])
def test_an_unknown_engine_is_refused(name):
    rig = Rig(timeline())
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    with pytest.raises(ValueError, match="unknown engine"):
        watch_launch(lambda: rig.spec(), rig.deps, clock=rig.clock, sleep=rig.sleep, engine=name)
    assert runner.calls == []
    assert LiftoffDetection.objects.count() == 0


def test_only_the_modes_engine_can_be_registered():
    with pytest.raises(ValueError):
        hook.register_engine("rules", FakeRunner())
    with pytest.raises(ValueError):
        hook.register_engine("other", FakeRunner())


@pytest.mark.parametrize("engine", [None, "rules"])
def test_the_old_loop_runs_for_none_and_rules_and_does_not_call_the_runner(
    engine, liftoff_settings
):
    runner = FakeRunner()
    hook.register_engine("modes", runner)
    rig = Rig(timeline())
    result = rig.watch(engine=engine)
    assert result.outcome == "liftoff"
    assert runner.calls == []


@pytest.mark.parametrize("engine", [None, "rules"])
def test_the_old_path_still_releases_the_stream(engine, liftoff_settings):
    rig = Rig(timeline())
    spec = rig.spec()

    def spec_for():
        if calls:
            return calls.pop(0)
        assert rig.deps.state["streams"]  # a stream is held until the finally block
        return None

    calls = [spec]
    result = watch_launch(spec_for, rig.deps, clock=rig.clock, sleep=rig.sleep, engine=engine)
    assert result.outcome == "host_closed"
    assert rig.deps.state.get("streams", {}) == {}
    assert spec.key not in rig.deps.state.get("held", set())
