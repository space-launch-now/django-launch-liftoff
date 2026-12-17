"""A liftoff after the NET that Launch Library has not moved (Tasks#2022, changes D17 and D28).

When the NET is ``climb_after_s`` or more past, the status is Go and a stream is bound, the watch
looks slowly in ``PRE_LAUNCH`` (the ``look_slow`` witness of ``HOLD``). A slow yes, or a heard
countdown, opens ``COUNTDOWN``; there the climb counts from the entry, and two yes looks in a row
call liftoff as before. With no climb ``COUNTDOWN`` closes ``climb_after_s`` after its entry.

The first half runs hand-written pulses through a real ``Decider`` with the real trees
(``engine_parts``). The second half runs the real runner on a simulated clock with scripted
witnesses. No model call, no network call, no real stream. Names and times are invented.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.engine import hook
from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.modes import COUNTDOWN, LIFTOFF_CONFIRMED, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.runner import Witnesses, engine_parts
from launch_liftoff.engine.trees import prelaunch
from launch_liftoff.engine.trees.countdown import CALL_LIFTOFF, CALL_OUT_OF_SPAN
from launch_liftoff.engine.witnesses import look as look_witness
from launch_liftoff.timeutil import iso
from tests.engine.test_runner import Harness, ScriptedWitness, sec
from tests.helpers import NET

PARAMS = EngineParams()
SPAN = int(PARAMS.climb_after_s)  # 120 s


# --- Through the real decider -------------------------------------------------------------------


class Script:
    """A real ``Decider`` from ``engine_parts()``; each helper feeds one pulse at NET + seconds."""

    def __init__(self, status: str = "Go for Launch") -> None:
        parts = engine_parts()
        self.decider = Decider(
            parts.table, parts.trees, parts.params, keep_latest=parts.keep_latest
        )
        self.seq = Sequencer()
        self.feed(
            Pulse(
                "record",
                "record.baseline",
                {"status": status, "net": iso(NET), "open": True},
                sec(-300),
                sec(-300),
            )
        )

    def feed(self, pulse: Pulse) -> list:
        return self.decider.feed(self.seq.stamp(pulse))

    def tick(self, offset: float) -> list:
        return self.feed(Pulse("tick", "tick", {"second": int(offset)}, sec(offset), sec(offset)))

    def ticks(self, start: int, stop: int) -> list:
        out: list = []
        for offset in range(start, stop + 1):
            out += self.tick(offset)
        return out

    def slow(self, offset: float, yes: bool = True) -> list:
        value = {"yes": yes, "slow": True}
        return self.feed(Pulse("look", "look", value, sec(offset), sec(offset)))

    def fast(self, offset: float, yes: bool = True) -> list:
        return self.feed(Pulse("look", "look", {"yes": yes}, sec(offset), sec(offset)))

    def heard(self, offset: float) -> list:
        value = {"numbers": [10, 9, 8], "quote": "ten nine eight"}
        return self.feed(Pulse("speech", "countdown", value, sec(offset), sec(offset)))

    def status(self, offset: float, new: str, old: str = "Go for Launch") -> list:
        value = {"old": old, "new": new, "from_record": True}
        return self.feed(Pulse("record", "record.status", value, sec(offset), sec(offset)))

    @property
    def mode(self) -> str:
        return self.decider.mode

    def calls(self, kind: str) -> list[Call]:
        return [c for c in self.decider.calls if c.kind == kind]


def test_the_late_state_starts_two_minutes_after_the_net_with_status_go():
    script = Script()
    script.tick(SPAN - 1)
    assert prelaunch.late_watch(script.decider.window, PARAMS) is False
    script.tick(SPAN)
    assert prelaunch.late_watch(script.decider.window, PARAMS) is True
    assert prelaunch.LATE_WITNESSES == ("look_slow",)


@pytest.mark.parametrize("status", ["Hold", "In Flight", "TBD", "Payload Deployed", None])
def test_with_a_status_other_than_go_there_is_no_late_state(status):
    script = Script(status=status)
    window = (*script.decider.window,)
    tick = Pulse("tick", "tick", {"second": 300}, sec(300), sec(300))
    assert prelaunch.late_watch((*window, Sequencer().stamp(tick)), PARAMS) is False


def test_a_late_slow_yes_opens_countdown_and_two_fast_yes_call_liftoff():
    script = Script()
    script.ticks(SPAN, 200)
    assert script.mode == PRE_LAUNCH  # the time rule opens nothing this late
    assert script.slow(205) == [EnterMode(COUNTDOWN)]
    assert script.decider._mode.entered_at == sec(205)
    script.fast(208)
    out = script.fast(209)
    assert [type(a) for a in out] == [Call, EnterMode]
    (call,) = script.calls(CALL_LIFTOFF)
    assert call.at == sec(209)
    assert call.detail["seconds_from_net"] == 209.0
    assert script.mode == LIFTOFF_CONFIRMED


def test_a_fast_look_yes_in_pre_launch_opens_nothing():
    # Only the slow witness runs in the late PRE_LAUNCH; a look with no slow mark is not its own.
    script = Script()
    script.ticks(SPAN, 200)
    assert script.fast(201) == []
    assert script.mode == PRE_LAUNCH


def test_a_slow_yes_from_before_the_late_state_opens_nothing():
    script = Script()
    script.slow(SPAN - 10)  # a yes ten seconds before the late state begins (no tick yet)
    assert script.tick(SPAN + 1) == []
    assert script.mode == PRE_LAUNCH


@pytest.mark.parametrize("status", ["In Flight", "Payload Deployed", "TBC"])
def test_a_slow_yes_with_a_status_other_than_go_does_not_open_countdown(status):
    # Hold is not here: a Hold status moves the watch to HOLD, whose own slow look is unchanged.
    script = Script()
    script.ticks(SPAN, 200)
    script.status(201, status)
    script.slow(205)
    assert script.mode != COUNTDOWN
    assert script.calls(CALL_LIFTOFF) == []


def prelaunch_only(keep_latest):
    """A decider with the real PRE_LAUNCH tree and idle COUNTDOWN and HOLD trees (no hold rule,
    so a Hold status in the baseline leaves the mode alone)."""
    from launch_liftoff.engine.modes import DEFAULT_ROWS
    from launch_liftoff.engine.table import ModeTable, TreeRegistry

    registry = TreeRegistry()
    prelaunch.register(registry)
    registry.register("countdown", lambda window, mode, params: [])
    registry.register("hold", lambda window, mode, params: [])
    return Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=keep_latest)


def test_a_go_status_older_than_the_late_limit_is_still_read():
    # The baseline says Hold; the record turns to Go at NET + 130 s. At NET + 200 s that pulse is
    # 70 s old, past the 30 s late limit: it is kept like the NET, so the watch is still Go.
    def run(keep_latest):
        script = Script.__new__(Script)
        script.decider = prelaunch_only(keep_latest)
        script.seq = Sequencer()
        script.feed(
            Pulse(
                "record",
                "record.baseline",
                {"status": "Hold", "net": iso(NET), "open": True},
                sec(-300),
                sec(-300),
            )
        )
        script.ticks(SPAN, 129)
        script.status(130, "Go for Launch", old="Hold")
        script.ticks(131, 200)
        return script

    kept = run(prelaunch.KEEP_LATEST)
    assert "record.status" in prelaunch.KEEP_LATEST
    assert prelaunch.late_watch(kept.decider.window, PARAMS) is True
    assert kept.slow(201) == [EnterMode(COUNTDOWN)]
    lost = run(("record.baseline", "record.net"))  # the old list: the Go pulse falls out
    assert prelaunch.late_watch(lost.decider.window, PARAMS) is False


def test_a_heard_countdown_in_the_late_state_opens_countdown():
    script = Script()
    script.ticks(SPAN, 200)
    assert script.heard(201) == [EnterMode(COUNTDOWN)]
    script.fast(210)
    script.fast(211)
    assert [c.at for c in script.calls(CALL_LIFTOFF)] == [sec(211)]


def test_a_heard_countdown_past_the_span_with_a_status_other_than_go_opens_nothing():
    script = Script()
    script.ticks(SPAN, 200)
    script.status(200, "In Flight")
    assert script.heard(201) == []
    assert script.mode == PRE_LAUNCH


def test_with_no_climb_countdown_closes_two_minutes_after_its_entry_and_the_old_yes_stays_shut():
    script = Script()
    script.ticks(SPAN, 200)
    script.slow(205)
    assert script.mode == COUNTDOWN
    for offset in range(206, 205 + int(SPAN)):
        script.tick(offset)
        script.fast(offset + 0.5, yes=False)
    assert script.mode == COUNTDOWN  # 324 s: one second before the time-out
    assert script.tick(205 + SPAN) == [EnterMode(PRE_LAUNCH)]
    # The slow yes that opened the mode is older than the new entry: it must not reopen it, and
    # neither may a late-arriving slow yes from before the exit.
    assert script.slow(320) == []
    assert script.ticks(326, 340) == []
    assert script.mode == PRE_LAUNCH
    # A new slow yes after the exit opens the mode again, with its own two minutes.
    assert script.slow(341) == [EnterMode(COUNTDOWN)]
    assert script.decider._mode.entered_at == sec(341)
    assert script.calls(CALL_LIFTOFF) == []


def test_a_pair_inside_the_two_minutes_after_the_net_is_unchanged():
    script = Script()
    script.ticks(-35, -30)
    assert script.mode == COUNTDOWN
    script.fast(100)
    script.fast(101)
    assert [c.at for c in script.calls(CALL_LIFTOFF)] == [sec(101)]


def test_a_pair_before_the_late_entry_is_out_of_span():
    script = Script()
    script.ticks(SPAN, 200)
    script.fast(201)
    script.fast(202)  # no slow mark, in PRE_LAUNCH: no tree reads it as a climb
    out = script.slow(205)
    assert out[0] == EnterMode(COUNTDOWN)  # then the note of the pair from before the entry
    assert script.mode == COUNTDOWN
    assert script.calls(CALL_LIFTOFF) == []
    assert [c.at for c in script.calls(CALL_OUT_OF_SPAN)] == [sec(202)]


def test_the_slow_mark_and_look_names_match_the_look_witness():
    assert prelaunch.LOOK_SLOW_KEY == look_witness.SLOW_KEY
    assert prelaunch.LOOK_WITNESS == look_witness.WITNESS
    assert prelaunch.LOOK_KIND == look_witness.LOOK_KIND


# --- Through the real runner --------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


def slow_rows(*rows):
    return [(offset, "look", {"yes": yes, "slow": True}) for offset, yes in rows]


def fast_rows(*rows):
    return [(offset, "look", {"yes": yes}) for offset, yes in rows]


class LateHarness(Harness):
    """The runner harness with two scripted witnesses, ``look`` and ``look_slow``. ``started``
    keeps the name and the clock of each start."""

    def __init__(self, start_s, *, fast=(), slow=(), status="Go for Launch", **kw):
        super().__init__(start_s, **kw)
        self.fast, self.slow = list(fast), list(slow)
        self.started: list[tuple[str, float]] = []
        base = self.spec_over
        self.spec_over = lambda spec, now: base(replace(spec, status=status), now)

    def witnesses(self, ctx):
        self.meter = ctx.meter

        def make(name, rows):
            def build():
                self.started.append((name, (self.now - NET).total_seconds()))
                witness = ScriptedWitness(rows, self.now, self.lag_s)
                self.instances.append(witness)
                return witness

            return build

        return Witnesses(
            {"look": make("look", self.fast), "look_slow": make("look_slow", self.slow)}
        )

    def starts(self, name):
        return [t for n, t in self.started if n == name]

    def moves(self):
        changes = self.row().progress["extra"]["engine"]["mode_changes"]
        return [(c["from"], c["to"], c["at"]) for c in changes]


@pytest.mark.django_db
def test_a_watch_that_starts_three_minutes_after_the_net_calls_a_late_liftoff(live):
    harness = LateHarness(
        180, slow=slow_rows((190, False), (200, True)), fast=fast_rows((203, True), (204, True))
    )

    result = harness.run()

    row = harness.row()
    assert result.outcome == "liftoff"
    assert row.event_seen_at == sec(204)
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert harness.starts("look_slow") == [180.0]  # the first step: bound and already late
    assert len(harness.starts("look")) == 1 and harness.starts("look")[0] >= 200
    assert [(a, b) for a, b, _ in harness.moves()] == [
        (PRE_LAUNCH, COUNTDOWN),
        (COUNTDOWN, LIFTOFF_CONFIRMED),
    ]
    assert harness.moves()[0][2] == iso(sec(200))


@pytest.mark.django_db
def test_inside_the_two_minutes_no_slow_look_runs_in_pre_launch(live):
    harness = LateHarness(-60, fast=fast_rows((10, True), (11, True)))

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.row().event_seen_at == sec(11)
    assert harness.starts("look_slow") == []
    assert harness.starts("look") == [-30.0]


@pytest.mark.django_db
def test_the_slow_look_starts_in_pre_launch_only_when_countdown_has_closed_at_net_plus_2(live):
    harness = LateHarness(-60, stop_after=200)

    harness.run()

    assert harness.starts("look") == [-30.0]
    assert harness.starts("look_slow") == [SPAN]  # the step in which COUNTDOWN closed


@pytest.mark.django_db
def test_with_a_status_other_than_go_no_slow_look_runs_after_the_net(live):
    harness = LateHarness(180, slow=slow_rows((200, True)), status="In Flight")

    result = harness.run()

    assert harness.starts("look_slow") == []
    assert result.outcome == "timeout"  # the limit after In Flight (D34), unchanged
    assert harness.sent and harness.sent[0].kind == "no_result"


@pytest.mark.django_db
def test_a_late_countdown_with_no_climb_closes_and_the_slow_look_starts_again(live):
    harness = LateHarness(
        180,
        slow=slow_rows((200, True), (330, False)),
        fast=fast_rows(*[(t, False) for t in range(202, 330)]),
        stop_after=180,
    )

    harness.run()

    assert harness.sent == []
    assert [(a, b, at) for a, b, at in harness.moves()] == [
        (PRE_LAUNCH, COUNTDOWN, iso(sec(200))),
        (COUNTDOWN, PRE_LAUNCH, iso(sec(200 + SPAN))),
    ]
    assert harness.starts("look_slow") == [180.0, 200 + SPAN]


@pytest.mark.django_db
def test_a_stream_that_goes_live_late_is_read_and_its_late_liftoff_called(live):
    # Part 1 and part 2 together: the webcast is upcoming at the NET and goes live at NET + 3 min.
    from launch_liftoff.types import LiveCheck

    upcoming = LiveCheck(live=False, status="upcoming")
    late_live = LiveCheck(live=True, status="live", started_at=NET + timedelta(minutes=3))
    harness = LateHarness(
        -60,
        live_checks=[upcoming] * 4 + [late_live],
        slow=slow_rows((400, True)),
        fast=fast_rows((404, True), (405, True)),
    )

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.row().event_seen_at == sec(405)
    assert harness.starts("look_slow") == [180.0]  # bound at +180 and already late


def test_three_hours_of_late_waiting_stay_under_the_model_call_cap():
    # One slow look is one model call. Three hours of the late PRE_LAUNCH at one look each
    # ``hold_look_every_s`` is 1080 calls, under ``max_model_calls`` (2000). The rate itself is
    # tested on the real witness in ``test_slow_look.py``.
    looks = 3 * 3600 / PARAMS.hold_look_every_s
    assert looks == 1080
    assert looks < PARAMS.max_model_calls
