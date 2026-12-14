"""The cap on the model calls of one watch (Tasks#1919).

No model call and no network call: the vision backend is a script, and the pool test talks to the
fake child of ``test_claude_cli_pool``. A scripted witness asks the vision backend once each
second, on the loop thread, so a run is the same each time.
"""

from __future__ import annotations

import threading
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from launch_liftoff import conf
from launch_liftoff.engine import hook, runner
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.runner import (
    MODEL_CALLS_KEY,
    WitnessContext,
    Witnesses,
    _CountedVision,
    _ModelCalls,
    default_witnesses,
)
from launch_liftoff.engine.spend import SpendMeter
from launch_liftoff.engine.witness import Witness
from launch_liftoff.errors import VisionError
from launch_liftoff.models import LiftoffAdminSettings, LiftoffDetection
from launch_liftoff.testing import stub_frame, stub_jpeg
from launch_liftoff.types import Deps, VisionReply
from tests.engine.test_runner import NET, Harness
from tests.test_claude_cli_pool import pool  # noqa: F401  (the fixture of the pool tests)

pytestmark = pytest.mark.django_db

NO_COST = VisionReply("{}", 0, 0, "claude-sonnet-5-5")


class ScriptedVision:
    """Counts its own asks. ``fail`` makes each ask raise after it was counted."""

    def __init__(self, *, fail: bool = False) -> None:
        self.asks = 0
        self.fail = fail

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        self.asks += 1
        if self.fail:
            raise VisionError("scripted failure")
        return NO_COST


class AskingWitness(Witness):
    """Under the name ``look``, so ``COUNTDOWN`` starts it. ``pump`` runs on the loop thread
    (the test's ``sleep`` calls it) and asks the vision backend of the context once."""

    name = "look"

    def __init__(self, vision) -> None:
        self._vision = vision
        self._ready = threading.Event()
        self._stop: threading.Event | None = None

    def run(self, emit, stop):
        self._stop = stop
        self._ready.set()
        stop.wait(5.0)

    def pump(self, now):
        if not self._ready.wait(1.0) or self._stop.is_set():
            return
        try:
            self._vision.ask(b"", "prompt", "fast")
        except VisionError:
            pass


class CallingHarness(Harness):
    def __init__(self, *args, fail: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.vision = ScriptedVision(fail=fail)
        self.deps.vision = self.vision

    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        def make():
            witness = AskingWitness(ctx.deps.vision)  # the counted backend of the watch
            self.instances.append(witness)
            return witness

        return Witnesses({"look": make})


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


def capped(n: int) -> EngineParams:
    return EngineParams(max_model_calls=n)


def detail_of(harness: Harness) -> str:
    return harness.row().progress["extra"]["svc"]["detail"]


# --- The cap ends the watch --------------------------------------------------------------------


def test_a_backend_with_no_cost_ends_budget_at_the_fifth_call_and_the_detail_names_the_cap(live):
    harness = CallingHarness(-60, stop_after=200)

    result = harness.run(params=capped(5))

    assert result.outcome == "budget"
    assert harness.vision.asks == 5
    assert harness.row().cost_usd == Decimal(0)  # the cost cap had nothing to count
    assert "max_model_calls" in detail_of(harness)
    assert "5 of 5" in detail_of(harness)


def test_a_call_that_fails_counts_too(live):
    harness = CallingHarness(-60, stop_after=200, fail=True)

    result = harness.run(params=capped(5))

    assert result.outcome == "budget"
    assert harness.vision.asks == 5


def test_a_watch_below_the_cap_is_not_changed(live):
    harness = CallingHarness(-60, stop_after=45)

    result = harness.run(params=capped(1000))

    assert result.outcome is None and result.stopped
    assert 0 < harness.vision.asks < 1000
    saved = harness.row().progress["extra"]["engine"]
    assert saved[MODEL_CALLS_KEY] == harness.vision.asks


def test_the_default_cap_is_2000_and_the_runner_default_does_not_end_a_short_watch(live):
    assert EngineParams().max_model_calls == 2000
    harness = CallingHarness(-60, stop_after=45)

    assert harness.run().outcome is None


# --- A restart ---------------------------------------------------------------------------------


def test_a_watch_stopped_at_3_calls_and_started_again_ends_at_2_more(live):
    def stop_at_three(h):
        if h.vision.asks >= 3:
            h.stop.set()

    first = CallingHarness(-60, on_sleep=stop_at_three)
    assert first.run(params=capped(5)).stopped
    assert first.vision.asks == 3
    assert first.row().progress["extra"]["engine"][MODEL_CALLS_KEY] == 3
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = CallingHarness(-27, stop_after=200)
    result = second.run(params=capped(5))

    assert result.outcome == "budget"
    assert second.vision.asks == 2


@pytest.mark.parametrize("junk", [None, -4, "3", 2.5, True])
def test_a_saved_value_that_is_no_count_starts_from_zero(live, junk):
    first = CallingHarness(-60, stop_after=3)
    first.run(params=capped(5))
    row = first.row()
    row.progress["extra"]["engine"][MODEL_CALLS_KEY] = junk
    row.calls = 0  # the column counts too (Tasks#1968), so it is cleared here
    row.save()
    LiftoffDetection.objects.update(lease_until=None)

    second = CallingHarness(-27, stop_after=200)

    assert second.run(params=capped(5)).outcome == "budget"
    assert second.vision.asks == 5


# --- The count ---------------------------------------------------------------------------------


def test_the_count_is_safe_across_threads():
    calls = _ModelCalls()

    def work():
        for _ in range(1000):
            calls.add()

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls.count == 8000


def test_the_wrapper_counts_at_the_start_of_each_ask_and_passes_the_arguments_on():
    calls = _ModelCalls(2)
    inner = ScriptedVision()
    counted = _CountedVision(inner, calls)

    assert counted.ask(b"", "p", "fast", max_tokens=5) is NO_COST
    assert calls.count == 3
    inner.fail = True
    with pytest.raises(VisionError):
        counted.ask(b"", "p", "fast")
    assert calls.count == 4


class OneFrameFeed:
    ended = False

    def __init__(self, frames) -> None:
        self._frames = frames

    def latest(self, count, within_s):
        return self._frames[-count:]

    def subscribe(self, callback):
        return lambda: None


def test_every_model_call_of_the_real_witnesses_goes_through_the_counted_backend(monkeypatch):
    frames = [stub_frame(NET + timedelta(seconds=i)) for i in range(4)]
    stream = SimpleNamespace(
        live_check=lambda: None,
        open_feed=lambda fps=1.0: OneFrameFeed(frames),
        audio=lambda s: None,
    )
    calls = _ModelCalls()
    vision = _CountedVision(ScriptedVision(), calls)
    deps = Deps(frame_sources=[], vision=vision, clock=None, transcriber=object())
    ctx = WitnessContext(stream, deps, EngineParams(), SpendMeter({}, "1.00"), lambda: NET)
    seen = []
    monkeypatch.setattr(runner, "speech_factory", lambda *a, **kw: seen.append(a) or object())

    made = default_witnesses(ctx).factories

    made["look"]().look(frames)
    made["look_slow"]().look(frames)
    made["clock"]().step()
    made["text"]().read_once(lambda pulse: None)
    assert calls.count == 4  # the look, the slow look, the clock and the text each asked once
    assert seen[0][2] is vision  # the speech read gets the same counted backend


# --- The cap is a code default -----------------------------------------------------------------


def test_the_cap_has_no_settings_column_and_from_settings_leaves_it_alone():
    assert "max_model_calls" not in {f.name for f in LiftoffAdminSettings._meta.concrete_fields}
    assert "MAX_MODEL_CALLS" not in conf.DEFAULTS
    seen = []

    def get(name):
        seen.append(name)
        return getattr(EngineParams, name.lower())

    assert EngineParams.from_settings(get).max_model_calls == 2000
    assert "MAX_MODEL_CALLS" not in seen


# --- The claim of the task ---------------------------------------------------------------------


def test_a_claude_pool_reply_has_no_tokens_so_its_cost_is_0(pool):  # noqa: F811
    reply = pool().ask(stub_jpeg(), "describe", "fast")

    assert (reply.tokens_in, reply.tokens_out) == (0, 0)  # claude_cli.py: VisionReply(..., 0, 0)
    prices = {reply.model: {"input": 3, "output": 15}}  # even a model with a price
    meter = SpendMeter(prices, "1.00")
    assert meter.price(reply) == Decimal(0)
    assert SpendMeter(conf.DEFAULTS["PRICES"], "1.00").price(reply) == Decimal(0)
    meter.begin()
    meter.end(reply)
    assert meter.cost == Decimal(0)  # the cost cap never ends a watch on this backend
