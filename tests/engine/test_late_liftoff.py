"""A liftoff after the NET that Launch Library has not moved (Tasks#2022, changes D17 and D28).

When the NET is ``climb_after_s`` or more past, the status is Go and a stream is bound, the watch
looks slowly in ``PRE_LAUNCH`` (the ``look_slow`` witness of ``HOLD``) and the clock witness does
not run. A slow yes, or a heard
countdown, opens ``COUNTDOWN``; there the climb counts from the entry, and two yes looks in a row
call liftoff as before. With no climb ``COUNTDOWN`` closes ``climb_after_s`` after its entry.

The first half runs hand-written pulses through a real ``Decider`` with the real trees
(``engine_parts``). The second half runs the real runner on a simulated clock with scripted
witnesses. The last test runs ``liftoff_replay`` over three hours of made-up frames with a stub
backend that counts its calls. No model call, no network call, no real stream. Names and times are
invented.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.engine import hook
from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.modes import COUNTDOWN, HOLD, LIFTOFF_CONFIRMED, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.runner import Witnesses, engine_parts
from launch_liftoff.engine.trees import prelaunch
from launch_liftoff.engine.trees.countdown import CALL_LIFTOFF, CALL_OUT_OF_SPAN
from launch_liftoff.engine.trees.signals import CALL_HOLD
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

    def net_move(self, offset: float, new_net_s: float) -> list:
        value = {"old": iso(NET), "new": iso(sec(new_net_s)), "from_record": True}
        return self.feed(Pulse("record", "record.net", value, sec(offset), sec(offset)))

    def spoken_hold(self, offset: float) -> list:
        value = {"hold": True, "quote": "we are holding"}
        return self.feed(Pulse("speech", "read", value, sec(offset), sec(offset)))

    def clock(self, offset: float, state: str) -> list:
        return self.feed(Pulse("clock", state, {}, sec(offset), sec(offset)))

    def witnesses(self) -> tuple[str, ...]:
        """What the runner would run now (``prelaunch.witnesses_for`` on the real row)."""
        row = engine_parts().table.row(self.mode).witnesses
        window, entered = self.decider.window, self.decider.entered_at
        return prelaunch.witnesses_for(self.mode, row, window, PARAMS, entered)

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
    assert prelaunch.LATE_DROPPED == ("clock",)


def test_in_the_late_state_the_slow_look_runs_in_place_of_the_clock():
    early = Script()
    early.tick(-60)
    assert early.witnesses() == ("stream_live", "speech", "clock")  # the row, as today
    late = Script()
    late.tick(SPAN)
    assert late.mode == PRE_LAUNCH
    assert late.witnesses() == ("stream_live", "speech", "look_slow")


def test_the_late_state_changes_no_other_row():
    script = Script()
    script.ticks(SPAN, 200)
    rows = engine_parts().table
    for mode in (COUNTDOWN, HOLD):
        row = rows.row(mode).witnesses
        assert "clock" in row
        assert prelaunch.witnesses_for(mode, row, script.decider.window, PARAMS) == tuple(row)


def test_a_net_move_ends_the_late_state_and_the_clock_runs_again():
    script = Script()
    script.ticks(SPAN, 200)
    assert "clock" not in script.witnesses()
    assert script.net_move(201, 400) == []  # 199 s ahead: under the 5 minutes that end the watch
    script.tick(201)
    assert script.mode == PRE_LAUNCH
    assert script.witnesses() == ("stream_live", "speech", "clock")


def test_the_last_clock_pulse_before_the_stop_gives_no_hold():
    # The clock read ``moving`` until the late state began. A ``moving`` pulse is no hold signal,
    # and the clock emits nothing after its stop (``test_clock``: a read that ends after the stop
    # gives no pulse), so the window holds no ``stopped`` from the stop.
    script = Script()
    for offset in range(-60, SPAN, 2):
        script.ticks(offset, offset + 1)
        script.clock(offset + 0.5, "moving")
    assert script.mode == COUNTDOWN
    assert script.ticks(SPAN, 300) == [EnterMode(PRE_LAUNCH)]  # COUNTDOWN closes, nothing else
    assert script.mode == PRE_LAUNCH
    assert "clock" not in script.witnesses()
    assert script.calls(CALL_HOLD) == []


def test_a_record_hold_in_the_late_state_calls_a_hold():
    script = Script()
    script.ticks(SPAN, 200)
    out = script.status(201, "Hold")
    assert [type(a) for a in out] == [Call, EnterMode]
    (call,) = script.calls(CALL_HOLD)
    assert call.at == sec(201) and call.signals == ("record",)
    assert script.mode == HOLD
    assert "clock" in script.witnesses()  # the HOLD row, clock included, as today


def test_a_spoken_hold_in_the_late_state_calls_a_hold():
    script = Script()
    script.ticks(SPAN, 200)
    assert "speech" in script.witnesses()  # speech still runs in the late state
    out = script.spoken_hold(201)
    assert [type(a) for a in out] == [Call, EnterMode]
    (call,) = script.calls(CALL_HOLD)
    assert call.at == sec(201) and call.signals == ("speech",)
    assert script.mode == HOLD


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


def test_a_count_from_before_the_late_state_opens_nothing_after_the_net_moves_back():
    # The reviewer's case: in PRE_LAUNCH the record moves the NET back, so the tick is at once in
    # the late state. A count pulse that arrives then, with a frame time before the start of the
    # late state, must not open COUNTDOWN: that COUNTDOWN would be no late entry, its two
    # minutes over, and the trees would loop (a TreeError).
    script = Script()
    script.ticks(-200, -100)
    assert script.mode == PRE_LAUNCH
    script.net_move(-99, -229)  # the late state starts at -109, ten seconds before the tick
    assert script.tick(-99) == []
    assert prelaunch.late_watch(script.decider.window, PARAMS) is True
    # Inside the decider's late limit (30 s), so the pulse is read, but before -109.
    assert script.heard(-115) == []
    assert script.mode == PRE_LAUNCH
    assert script.heard(-98) == [EnterMode(COUNTDOWN)]  # a count after the start opens it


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


def test_a_late_countdown_from_hold_with_status_hold_has_no_late_span():
    # The record says Hold from the start, so the watch is in HOLD. A slow yes past the two
    # minutes opens COUNTDOWN, but the status at the entry is not Go: the span is the one around
    # the NET, as before Tasks#2022, and a pair gives only the out-of-span note.
    script = Script(status="Hold")
    assert script.mode == HOLD
    script.ticks(SPAN, 200)
    assert script.slow(205) == [EnterMode(COUNTDOWN)]
    script.fast(208)
    script.fast(209)
    assert script.mode == COUNTDOWN
    assert script.calls(CALL_LIFTOFF) == []
    assert [c.at for c in script.calls(CALL_OUT_OF_SPAN)] == [sec(209)]


def test_a_late_countdown_from_hold_with_status_in_flight_has_no_late_span():
    script = Script()
    script.ticks(SPAN, 200)
    script.spoken_hold(201)
    assert script.mode == HOLD
    script.status(202, "In Flight")
    assert script.slow(205) == [EnterMode(COUNTDOWN)]
    script.fast(208)
    script.fast(209)
    assert script.calls(CALL_LIFTOFF) == []


def test_hold_then_go_then_a_late_liftoff_is_called_and_a_later_in_flight_keeps_the_span():
    # The record says Hold, then Go at NET + 150 s. A slow yes in HOLD at NET + 205 s opens
    # COUNTDOWN with status Go at the entry. Launch Library sets In Flight at NET + 240 s: the Go
    # pulse is then past the late limit and only the In Flight pulse is kept, whose ``old`` says
    # Go. The span stays, and the pair at NET + 242 s is the liftoff call.
    script = Script(status="Hold")
    script.ticks(SPAN, 149)
    script.status(150, "Go for Launch", old="Hold")
    script.ticks(151, 200)
    assert script.mode == HOLD
    assert script.slow(205) == [EnterMode(COUNTDOWN)]
    script.ticks(206, 239)
    script.status(240, "In Flight")
    assert all(e.pulse.value.get("new") != "Go for Launch" for e in script.decider.window)
    script.fast(241)
    out = script.fast(242)
    assert [type(a) for a in out] == [Call, EnterMode]
    assert [c.at for c in script.calls(CALL_LIFTOFF)] == [sec(242)]


def test_in_flight_set_during_a_late_countdown_keeps_the_late_span():
    script = Script()
    script.ticks(SPAN, 200)
    assert script.slow(205) == [EnterMode(COUNTDOWN)]
    script.status(208, "In Flight")
    script.fast(209)
    script.fast(210)
    assert [c.at for c in script.calls(CALL_LIFTOFF)] == [sec(210)]


def test_status_at_reads_the_status_before_the_first_change_after_the_time():
    script = Script(status="Hold")
    script.status(150, "Go for Launch", old="Hold")
    assert prelaunch.status_at(script.decider.window, sec(100)) == "Hold"
    assert prelaunch.status_at(script.decider.window, sec(200)) == "Go for Launch"
    script.status(240, "In Flight")
    window = script.decider.window
    assert prelaunch.status_at(window, sec(200)) == "Go for Launch"  # the Go pulse is gone
    assert prelaunch.status_at(window, sec(300)) == "In Flight"


def test_the_slow_mark_and_look_names_match_the_look_witness():
    # One copy in the trees (``signals``); the others take it from there.
    from launch_liftoff.engine.trees import countdown, signals

    assert signals.LOOK_SLOW_KEY == look_witness.SLOW_KEY
    assert signals.LOOK_WITNESS == look_witness.WITNESS
    assert signals.LOOK_KIND == look_witness.LOOK_KIND
    assert signals.LOOK_YES_KEY == look_witness.YES_KEY
    assert signals.LOOK_FRAMES_KEY == look_witness.FRAMES_KEY
    assert prelaunch.LOOK_SLOW_KEY is signals.LOOK_SLOW_KEY
    assert (countdown.LOOK_WITNESS, countdown.LOOK_KIND, countdown.YES_KEY) == (
        signals.LOOK_WITNESS,
        signals.LOOK_KIND,
        signals.LOOK_YES_KEY,
    )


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


class NamedWitness(ScriptedWitness):
    """A ``ScriptedWitness`` whose pulses carry the witness name ``who`` (``clock``, ``speech``)."""

    def __init__(self, who, rows, born, lag_s=0.0):
        super().__init__(rows, born, lag_s)
        self.who = who

    def pump(self, now):
        if not self.ready.wait(1.0) or self.stopped:
            return
        while self._emitted < len(self._rows):
            offset, kind, value = self._rows[self._emitted]
            frame = sec(offset)
            if frame + self._lag > now:
                return
            self._emitted += 1
            if frame > self._born:
                self._emit(Pulse(self.who, kind, value, frame, frame))


class LateHarness(Harness):
    """The runner harness with four scripted witnesses: ``look``, ``look_slow``, ``clock`` and
    ``speech``. ``started`` keeps the name and the clock of each start; ``clock_off`` keeps the
    seconds from NET, after each sleep, at which no clock witness ran."""

    def __init__(
        self, start_s, *, fast=(), slow=(), clock=(), speech=(), status="Go for Launch", **kw
    ):
        super().__init__(start_s, **kw)
        self.fast, self.slow = list(fast), list(slow)
        self.clock_rows, self.speech_rows = list(clock), list(speech)
        self.started: list[tuple[str, float]] = []
        self.made: list[tuple[str, ScriptedWitness]] = []
        self.clock_off: list[float] = []
        base = self.spec_over
        self.spec_over = lambda spec, now: base(replace(spec, status=status), now)
        self.on_sleep = self.note_clock

    def note_clock(self, harness):
        if not any(n == "clock" and not w.stopped for n, w in self.made):
            self.clock_off.append((self.now - NET).total_seconds())

    def witnesses(self, ctx):
        self.meter = ctx.meter

        def make(name, rows, who=None):
            def build():
                self.started.append((name, (self.now - NET).total_seconds()))
                if who is None:
                    witness = ScriptedWitness(rows, self.now, self.lag_s)
                else:
                    witness = NamedWitness(who, rows, self.now, self.lag_s)
                self.instances.append(witness)
                self.made.append((name, witness))
                return witness

            return build

        return Witnesses(
            {
                "look": make("look", self.fast),
                "look_slow": make("look_slow", self.slow),
                "clock": make("clock", self.clock_rows, "clock"),
                "speech": make("speech", self.speech_rows, "speech"),
            }
        )

    def starts(self, name):
        return [t for n, t in self.started if n == name]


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
    assert harness.starts("look") == [200.0]  # COUNTDOWN opened by the slow yes at +200
    assert row.progress["extra"]["engine"]["mode"] == LIFTOFF_CONFIRMED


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
    # COUNTDOWN from +200 (the fast look starts) to +320 (the slow look starts again).
    assert harness.starts("look") == [200.0]
    assert harness.starts("look_slow") == [180.0, 200 + SPAN]
    assert harness.row().progress["extra"]["engine"]["mode"] == PRE_LAUNCH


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


def moving_clock(first, last):
    """A clock that counts: ``moving`` each 2 s from ``first`` to ``last`` seconds from NET."""
    return [(t, "moving", {}) for t in range(first, last + 1, 2)]


def spans(seconds):
    """``[first, last]`` runs of whole seconds in ``seconds`` (one step apart)."""
    out: list[list[float]] = []
    for t in seconds:
        if out and t - out[-1][1] <= 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


@pytest.mark.django_db
def test_the_clock_does_not_run_in_the_late_state_nor_in_a_late_countdown(live):
    # The clock runs from the watch start through the COUNTDOWN in time (-30 s to +120 s, one
    # witness). From +120 s it is off: in the late PRE_LAUNCH, and in the COUNTDOWN that the slow
    # yes at +200 s opens with status Go. A still clock (``stopped`` at +150 s) is not read.
    harness = LateHarness(
        -60,
        clock=[*moving_clock(-58, 400), (150, "stopped", {})],
        slow=slow_rows((200, True)),
        stop_after=280,
    )

    harness.run()

    assert harness.starts("clock") == [-60.0]
    # ``clock_off`` is read after each 1 s sleep, before the step of that second: the step at +120
    # stops the clock, and nothing starts it again.
    assert spans(harness.clock_off) == [[SPAN + 1, 220.0]]
    assert harness.starts("look") == [-30.0, 200.0]
    assert harness.sent == []  # no hold from the stop, and none from the unread still clock
    assert harness.row().progress["extra"]["engine"]["mode"] == COUNTDOWN


@pytest.mark.django_db
def test_a_clock_frozen_on_screen_does_not_stop_a_late_liftoff_call(live):
    # Past the NET the countdown clock on screen stands still. A clock witness started at the
    # late entry (+200 s) would pulse ``stopped`` after ``clock_still_s`` (the script here pulses
    # it from +204 s on), and the hold rule, which runs before the COUNTDOWN tree, would move the
    # watch to HOLD with a hold notice. In a COUNTDOWN entered late with status Go the clock does
    # not run.
    harness = LateHarness(
        180,
        clock=[(t, "stopped", {}) for t in range(204, 260, 2)],
        slow=slow_rows((200, True)),
        fast=fast_rows((206, True), (207, True)),
    )

    result = harness.run()

    assert result.outcome == "liftoff"
    assert harness.row().event_seen_at == sec(207)
    assert [n.kind for n in harness.sent] == ["liftoff"]  # no hold notice
    assert 200.0 not in harness.starts("clock")


def test_the_clock_runs_in_a_countdown_in_time_or_entered_late_without_go():
    rows = engine_parts().table
    row = rows.row(COUNTDOWN).witnesses
    in_time = Script()
    in_time.ticks(-60, -30)
    assert in_time.mode == COUNTDOWN
    assert "clock" in in_time.witnesses()
    late_go = Script()
    late_go.ticks(SPAN, 200)
    late_go.slow(205)
    assert late_go.mode == COUNTDOWN
    assert late_go.witnesses() == tuple(n for n in row if n != "clock")
    late_hold = Script(status="Hold")
    late_hold.ticks(SPAN, 200)
    late_hold.slow(205)  # from HOLD, with the status Hold at the entry
    assert late_hold.mode == COUNTDOWN
    assert late_hold.witnesses() == tuple(row)


def test_a_spoken_hold_in_a_late_countdown_still_calls_a_hold():
    script = Script()
    script.ticks(SPAN, 200)
    script.slow(205)
    assert script.mode == COUNTDOWN
    assert "speech" in script.witnesses()
    out = script.spoken_hold(210)
    assert [type(a) for a in out] == [Call, EnterMode]
    assert script.mode == HOLD


@pytest.mark.django_db
def test_a_net_move_ends_the_late_state_and_the_clock_starts_again(live):
    # At +200 the record moves the NET to +400: 200 s ahead, so the watch goes on (under the
    # 5 minutes that end it), the late state ends and PRE_LAUNCH runs its own row again.
    def move(spec, now):
        return replace(spec, net=sec(400)) if now >= sec(200) else spec

    harness = LateHarness(180, clock=moving_clock(182, 400), spec_over=move, stop_after=100)

    harness.run()

    assert harness.starts("look_slow") == [180.0]
    # The bind at +180 starts the PRE_LAUNCH row before the first tick says "late", and the same
    # step stops the clock again; the NET move starts it once more.
    first, restart = harness.starts("clock")
    assert first == 180.0
    assert 200 <= restart < 240
    assert spans(harness.clock_off) == [[181.0, restart]]
    assert harness.sent == []
    assert harness.row().progress["extra"]["engine"]["mode"] == PRE_LAUNCH


@pytest.mark.django_db
def test_a_spoken_hold_in_the_late_state_calls_a_hold_and_the_clock_runs_in_hold(live):
    harness = LateHarness(
        180, speech=[(200, "read", {"hold": True, "quote": "holding"})], stop_after=40
    )

    harness.run()

    assert [n.kind for n in harness.sent] == ["hold"]
    assert harness.starts("speech") == [180.0]
    # Started by the bind and stopped in the same step (see the NET-move test), then run by HOLD.
    assert harness.starts("clock") == [180.0, 200.0]
    assert spans(harness.clock_off) == [[181.0, 200.0]]
    assert harness.row().progress["extra"]["engine"]["mode"] == HOLD


@pytest.mark.django_db
def test_a_record_hold_in_the_late_state_calls_a_hold_through_the_runner(live):
    def hold(spec, now):
        return replace(spec, status="Hold") if now >= sec(200) else spec

    harness = LateHarness(180, spec_over=hold, stop_after=60)

    harness.run()

    assert [n.kind for n in harness.sent] == ["hold"]
    assert harness.starts("clock")[-1] >= 200  # the late state ended with the Go status
    assert harness.row().progress["extra"]["engine"]["mode"] == HOLD


# --- Three hours late through liftoff_replay, every model call counted ---------------------------

LATE_WAIT_S = 3 * 3600


class CountingBackend:
    """A stub vision backend, made with no arguments, that counts the calls of each witness by
    their prompt. The look says no; the clock reads a clock that counts (never "stopped")."""

    made: list[CountingBackend] = []

    def __init__(self):
        self.calls = {"clock": 0, "look": 0, "other": 0}
        CountingBackend.made.append(self)

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        from launch_liftoff.engine.prompts_look import look_prompt
        from launch_liftoff.prompts import fast_frame_prompt
        from launch_liftoff.testing import tiles_reply
        from launch_liftoff.types import ClockReading, TileReading, VisionReply

        if prompt == fast_frame_prompt():
            self.calls["clock"] += 1
            n = self.calls["clock"]
            clock = ClockReading(0, f"T+00:{n // 60 % 60:02d}:{n % 60:02d}")
            text = tiles_reply([TileReading(taken_at=NET, state="pad", clock=clock)])
        elif prompt == look_prompt(PARAMS.look_frames):
            self.calls["look"] += 1
            text = '{"climbing": false, "confidence": 0.9, "why": "stub"}'
        else:
            self.calls["other"] += 1
            text = "{}"
        return VisionReply(text, 0, 0, "stub")


@pytest.mark.django_db
def test_three_hours_of_late_waiting_with_every_witness_stay_under_the_model_call_cap(tmp_path):
    """The watch starts at NET - 60 s with every witness a replay can run (look, look_slow,
    clock, text, light, motion; speech has no audio in a recording, and calls the model only
    on a heard trigger). The time rule opens COUNTDOWN at NET - 30 s; it closes at NET + 120 s;
    then three hours of the late PRE_LAUNCH with status Go. Frames come each second up to
    NET + 120 s and each 2 s after it, so a clock that ran would read (and pay) each 2 s."""
    from io import StringIO

    from django.core.management import call_command

    from launch_liftoff.management.commands import liftoff_replay
    from launch_liftoff.sources.file import frame_filename
    from launch_liftoff.testing import stub_frame

    if "clock" not in getattr(liftoff_replay, "REPLAYED_WITNESSES", ()):
        # A hotfix base from before ``--witnesses all``: its replay runs the look witnesses
        # only, so it cannot count the clock. The runner tests above cover the clock there.
        pytest.skip("this liftoff_replay runs no clock witness")
    recording = tmp_path / "recording"
    recording.mkdir()
    jpeg = stub_frame(NET).jpeg
    end = SPAN + LATE_WAIT_S
    for second in [*range(-60, SPAN), *range(SPAN, end + 1, 2)]:
        (recording / frame_filename(sec(second))).write_bytes(jpeg)
    CountingBackend.made.clear()
    out = StringIO()

    call_command(
        "liftoff_replay",
        str(recording),
        "--net",
        NET.isoformat(),
        "--window-end",
        sec(end + 600).isoformat(),
        "--backend",
        f"{__name__}.CountingBackend",
        "--witnesses",
        "all",
        "--allow-near-now",
        stdout=out,
    )

    text = out.getvalue()
    (backend,) = CountingBackend.made
    calls = backend.calls
    total = sum(calls.values())
    assert "outcome: budget" not in text
    assert f"calls: {total} " in text
    assert calls["other"] == 0  # no text read: HOLD never opened
    # The clock reads at most each 2 s from NET - 60 s to NET + 120 s (90 reads) and never after:
    # in the late state it would read each 2 s for three hours (5400 reads).
    assert 0 < calls["clock"] <= (SPAN + 60) / PARAMS.clock_read_every_s
    # Fast looks in COUNTDOWN (about 150) and one slow look each 10 s for three hours (1080).
    slow = LATE_WAIT_S / PARAMS.hold_look_every_s
    assert slow + 140 <= calls["look"] <= slow + 160
    assert "outcome: window_closed" in text
    assert total < PARAMS.max_model_calls
    print(f"three hours late: {total} model calls {calls}")  # the count for the PR body


def test_three_hours_of_late_waiting_stay_under_the_model_call_cap():
    # One slow look is one model call. Three hours of the late PRE_LAUNCH at one look each
    # ``hold_look_every_s`` is 1080 calls, under ``max_model_calls`` (2000). With the clock
    # witness too (one read each ``clock_read_every_s``) it would be 6480: the cap would end the
    # watch after about 55 minutes. So the late state does not run the clock.
    looks = 3 * 3600 / PARAMS.hold_look_every_s
    assert looks == 1080
    assert looks < PARAMS.max_model_calls
    with_clock = looks + 3 * 3600 / PARAMS.clock_read_every_s
    assert with_clock > PARAMS.max_model_calls


# --- Tasks#2160: speech is read at the HOLD rate in the span of a late COUNTDOWN ----------------


class RateHarness(LateHarness):
    """A ``LateHarness`` that keeps what the read trigger says (the rate of the speech reads) at
    each sleep of the loop, by the seconds from NET."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger = None
        self.fast_at: dict[float, bool] = {}

    def witnesses(self, ctx):
        self.trigger = ctx.read_trigger
        return super().witnesses(ctx)

    def note_clock(self, harness):
        super().note_clock(harness)
        if self.trigger is not None:
            self.fast_at[(self.now - NET).total_seconds()] = self.trigger.hold

    def fast_seconds(self):
        return spans(s for s, fast in sorted(self.fast_at.items()) if fast)


@pytest.mark.django_db
def test_a_late_countdown_is_read_at_the_hold_rate_from_its_entry_to_the_end_of_its_span(live):
    # The NET span ends at +120. The slow yes at +200 opens COUNTDOWN with status Go, so it counts
    # its climb from the entry to +320 (``SPAN`` after it), and with no climb it closes then. The
    # speech is read at the HOLD rate in both spans and at the timed rate between and after them.
    harness = RateHarness(-60, slow=slow_rows((200, True)), stop_after=400)

    harness.run()

    assert harness.starts("look") == [-30.0, 200.0]  # the second start is the late entry
    got = harness.fast_seconds()
    # Each value is read after a 1 s sleep, before the step of that second: one second late.
    # The late COUNTDOWN closes at the end of its span, so the loop sets the rate back at +320.
    assert got == [[1, SPAN + 1], [201, 200 + SPAN]]
    assert harness.fast_at[SPAN + 2] is False  # between the two spans: the late PRE_LAUNCH
    assert harness.fast_at[200 + SPAN + 1] is False  # after the span of the late entry


@pytest.mark.django_db
def test_with_a_status_other_than_go_only_the_net_span_is_read_at_the_hold_rate(live):
    # The slow yes opens no late COUNTDOWN with status TBC, so there is no late span.
    harness = RateHarness(-60, slow=slow_rows((200, True)), status="TBC", stop_after=400)

    harness.run()

    assert harness.fast_seconds() == [[1, SPAN + 1]]
