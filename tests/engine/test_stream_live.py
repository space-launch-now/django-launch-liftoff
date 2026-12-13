"""The stream-live witness (build unit U21, D31).

The live check is a stub and the clock is simulated: no network, no sleep, no model call.
"""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest

from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.registry import WitnessRegistry
from launch_liftoff.engine.witness import WitnessGroup
from launch_liftoff.engine.witnesses.stream_live import (
    CHECK_ERROR_KIND,
    LIVE_KIND,
    LOST_KIND,
    NAME,
    StreamLiveWitness,
    stream_live_factory,
)
from launch_liftoff.errors import StreamEnded
from launch_liftoff.types import LiveCheck
from tests.helpers import at

WAIT = 5.0


class SimClock:
    """A simulated clock. ``stop.wait(s)`` moves it by ``s`` and never blocks."""

    def __init__(self, checks: int) -> None:
        self.t = 0.0
        self._left = checks

    def now(self):
        return at(self.t)

    # The ``stop`` event: ``run`` asks ``is_set`` and waits with ``wait``.
    def is_set(self) -> bool:
        return self._left <= 0

    def wait(self, seconds: float) -> bool:
        self.t += seconds
        self._left -= 1
        return self.is_set()


def run_sim(results, every_s=None, checks=None):
    """Run the witness on a simulated clock. Return the pulses and the times of the calls."""
    clock = SimClock(checks if checks is not None else len(results))
    calls, out = [], []
    queue = list(results)

    def check():
        calls.append(clock.t)
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    kwargs = {} if every_s is None else {"every_s": every_s}
    witness = StreamLiveWitness(check, now=clock.now, **kwargs)
    witness.run(out.append, clock)
    return out, calls


LIVE = LiveCheck(live=True)


def test_the_default_rate_is_thirty_seconds():
    assert StreamLiveWitness(lambda: LIVE).every_s == 30.0
    assert EngineParams().prelaunch_live_check_every_s == 30.0


def test_checks_are_30_seconds_apart_on_a_simulated_clock():
    out, calls = run_sim([LIVE] * 4)
    assert calls == [0.0, 30.0, 60.0, 90.0]
    assert [p.kind for p in out] == [LIVE_KIND] * 4
    assert [p.frame_at for p in out] == [at(t) for t in calls]
    assert all(p.witness == NAME == "stream_live" for p in out)


def test_the_checks_follow_a_changed_number():
    params = EngineParams(prelaunch_live_check_every_s=12.5)
    clock = SimClock(3)
    calls = []
    witness = stream_live_factory(lambda: calls.append(clock.t) or LIVE, params, now=clock.now)()
    witness.run(lambda p: None, clock)
    assert calls == [0.0, 12.5, 25.0]


def test_a_live_stream_pulses_live_with_its_status():
    out, _ = run_sim([LIVE], checks=1)
    assert out[0].kind == LIVE_KIND and out[0].value == {"status": "live"}


@pytest.mark.parametrize("status", ["upcoming", "ended", "replay", "stalled"])
def test_a_stream_that_is_not_live_gives_a_failure_pulse_with_the_reason(status):
    out, _ = run_sim([LiveCheck(live=False, status=status)], checks=1)
    assert out[0].kind == LOST_KIND and out[0].value == {"status": status}


def test_a_stream_that_goes_off_air_gives_a_failure_pulse_at_that_check():
    out, calls = run_sim([LIVE, LIVE, LiveCheck(live=False, status="ended")], checks=3)
    assert [p.kind for p in out] == [LIVE_KIND, LIVE_KIND, LOST_KIND]
    assert out[2].frame_at == at(calls[2]) == at(60)


def test_stream_ended_from_the_check_is_a_loss():
    out, _ = run_sim([StreamEnded("gone")], checks=1)
    assert out[0].kind == LOST_KIND and out[0].value == {"status": "ended"}


def test_a_check_that_fails_is_an_error_pulse_not_a_loss_and_the_witness_goes_on():
    out, calls = run_sim([OSError("net down"), LIVE], checks=2)
    assert [p.kind for p in out] == [CHECK_ERROR_KIND, LIVE_KIND]
    assert out[0].value == {"error": "OSError"}  # the message is not kept
    assert calls == [0.0, 30.0]


def test_a_zero_period_is_refused():
    with pytest.raises(ValueError):
        StreamLiveWitness(lambda: LIVE, every_s=0)


def test_the_pulse_is_json_safe_and_holds_no_media():
    out, _ = run_sim([LiveCheck(live=False, status="stalled", newest_frame_age_s=99.0)], checks=1)
    assert set(out[0].value) == {"status"}
    assert out[0].arrived_at - out[0].frame_at == timedelta(0)


def test_the_witness_runs_in_a_group_and_stops_at_once():
    registry = WitnessRegistry()
    registry.register(
        NAME, stream_live_factory(lambda: LIVE, EngineParams(prelaunch_live_check_every_s=60.0))
    )
    intake = Intake()
    group = WitnessGroup(intake, registry)
    assert group.start(NAME) == [NAME]
    event = intake.get(timeout=WAIT)
    assert event is not None and event.pulse.kind == LIVE_KIND
    # It now waits 60 s for the next check; the stop must not wait for that.
    assert group.stop_all() == []
    assert group.running() == ()


def test_run_waits_with_the_stop_event_and_never_sleeps(monkeypatch):
    import time

    def no_sleep(_seconds):
        raise AssertionError("the witness must wait with stop.wait, not time.sleep")

    monkeypatch.setattr(time, "sleep", no_sleep)
    witness = StreamLiveWitness(lambda: LIVE, every_s=60.0)
    out, stop = [], threading.Event()
    thread = threading.Thread(target=witness.run, args=(out.append, stop), daemon=True)
    thread.start()
    deadline = WAIT
    while not out and deadline > 0:
        stop.wait(0.01)
        deadline -= 0.01
    stop.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    assert [p.kind for p in out] == [LIVE_KIND]
