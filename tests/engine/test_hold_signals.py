"""Tests of the hold signals (build plan U17).

Every word here is hand-written; shape only. The trees are small test trees that call
``hold_exit``: the real ``PRE_LAUNCH`` and ``COUNTDOWN`` trees are other units.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import launch_liftoff.engine.trees.signals as signals_module
from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, HOLD, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees.signals import (
    CALL_HOLD,
    SIGNAL_CLOCK,
    SIGNAL_RECORD,
    SIGNAL_SPEECH,
    SIGNAL_TEXT,
    find_hold_signals,
    hold_exit,
)
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


# -- hand-written pulses, one for each signal and each non-signal ---------------------------


def clock(state, sec):
    return pulse("clock", state, {}, at(sec))


def speech(sec, *, hold=False, resumed=False, called_off=False):
    value = {"hold": hold, "resumed": resumed, "called_off": called_off}
    value.update(quote="hand written words", read_at="2026-01-01T00:00:00Z", placed=True)
    return pulse("speech", "read", value, at(sec))


def text(sec, *, hold_card=False, scrub_card=False):
    value = {"hold_card": hold_card, "scrub_card": scrub_card, "strings": []}
    return pulse("text", "text", value, at(sec))


def status(sec, new, old="Go for Launch"):
    value = {"old": old, "new": new, "from_record": True}
    return pulse("record", "record.status", value, at(sec))


def baseline(sec, state):
    return pulse("record", "record.baseline", {"status": state, "net": "x", "open": True}, at(sec))


SIGNALS = {
    SIGNAL_CLOCK: lambda sec: clock("stopped", sec),
    SIGNAL_SPEECH: lambda sec: speech(sec, hold=True),
    SIGNAL_TEXT: lambda sec: text(sec, hold_card=True),
    SIGNAL_RECORD: lambda sec: status(sec, "Hold"),
}

NOT_SIGNALS = {
    "clock moving": clock("moving", 5),
    "clock no_clock": clock("no_clock", 5),
    "clock error": clock("clock_error", 5),
    "speech resumed": speech(5, resumed=True),
    "speech called_off": speech(5, called_off=True),
    "speech countdown": pulse("speech", "countdown", {"numbers": [3, 2, 1], "quote": "x"}, at(5)),
    "text scrub card": text(5, scrub_card=True),
    "text nothing": text(5),
    "record Go": status(5, "Go for Launch", old="TBC"),
    "record No Hold": status(5, "In Flight"),
    "record net": pulse("record", "record.net", {"old": "a", "new": "b", "delta_s": 40.0}, at(5)),
    "record baseline Go": baseline(5, "Go for Launch"),
    "a hold key on a look": pulse("look", "look", {"hold": True, "yes": False}, at(5)),
    "hold flag on the wrong witness": pulse("clock", "read", {"hold": True}, at(5)),
}


# -- a real decider with the real mode table and small test trees ---------------------------


def exit_tree(window, mode, params):
    return hold_exit(window, mode)


def idle(window, mode, params):
    return []


def make_decider(start):
    registry = TreeRegistry()
    registry.register("pre_launch", exit_tree)
    registry.register("countdown", exit_tree)
    registry.register("hold", idle)
    return Decider(ModeTable(DEFAULT_ROWS, registry, start=start), registry, PARAMS)


def run(decider, events):
    actions = []
    for event in events:
        actions.extend(decider.feed(event))
    return actions


def calls_of(actions):
    return [a for a in actions if isinstance(a, Call)]


# -- Done when: each signal alone gives one call and the move, in both modes ----------------


@pytest.mark.parametrize("start", [PRE_LAUNCH, COUNTDOWN])
@pytest.mark.parametrize("name", list(SIGNALS))
def test_each_signal_alone_gives_one_hold_call_and_the_move(start, name):
    decider = make_decider(start)
    actions = run(decider, script(SIGNALS[name](10)))
    assert actions == [
        Call(CALL_HOLD, at(10), (name,), from_record=name == SIGNAL_RECORD),
        EnterMode(HOLD),
    ]
    assert decider.mode == HOLD
    assert decider.calls == (actions[0],)


def test_signals_run_through_a_whole_watch_with_other_pulses_around_them():
    decider = make_decider(COUNTDOWN)
    rows = [clock("moving", 1), text(2), speech(3, resumed=True), clock("stopped", 4)]
    actions = run(decider, script(*rows, clock("moving", 5)))
    assert calls_of(actions) == [Call(CALL_HOLD, at(4), (SIGNAL_CLOCK,))]
    assert decider.mode == HOLD


@pytest.mark.parametrize("start", [PRE_LAUNCH, COUNTDOWN])
@pytest.mark.parametrize("label", list(NOT_SIGNALS))
def test_a_pulse_that_is_no_hold_signal_gives_nothing(start, label):
    decider = make_decider(start)
    assert run(decider, script(NOT_SIGNALS[label])) == []
    assert decider.mode == start
    assert decider.calls == ()


def test_a_clock_that_moves_or_has_none_gives_nothing_for_a_long_run():
    # P21: no clock is no signal; a moving clock is none either
    rows = [clock("moving" if n % 2 else "no_clock", n) for n in range(25)]
    decider = make_decider(COUNTDOWN)
    assert run(decider, script(*rows)) == []
    assert decider.mode == COUNTDOWN


# -- Done when: two signals within one second give one call ---------------------------------


def test_two_signals_in_the_same_second_give_one_call_that_names_both():
    window = script(clock("stopped", 10), speech(10.6, hold=True))
    actions = hold_exit(window, ModeState(COUNTDOWN))
    assert actions == [
        Call(CALL_HOLD, at(10), (SIGNAL_CLOCK, SIGNAL_SPEECH)),
        EnterMode(HOLD),
    ]


def test_all_four_signals_in_one_second_give_one_call():
    window = script(*(make(10 + 0.2 * n) for n, make in enumerate(SIGNALS.values())))
    actions = hold_exit(window, ModeState(COUNTDOWN))
    assert len(calls_of(actions)) == 1
    assert set(actions[0].signals) == set(SIGNALS)
    assert actions[0].from_record is False


def test_two_signals_fed_one_after_the_other_still_give_one_call():
    decider = make_decider(COUNTDOWN)
    actions = run(decider, script(clock("stopped", 10), text(10.5, hold_card=True)))
    assert len(calls_of(actions)) == 1
    assert len(decider.calls) == 1


def test_a_signal_exactly_one_second_later_is_in_the_same_call_and_later_is_not():
    inside = hold_exit(script(clock("stopped", 10), text(11, hold_card=True)), ModeState(COUNTDOWN))
    outside = hold_exit(
        script(clock("stopped", 10), text(11.1, hold_card=True)), ModeState(COUNTDOWN)
    )
    assert inside[0].signals == (SIGNAL_CLOCK, SIGNAL_TEXT)
    assert outside[0].signals == (SIGNAL_CLOCK,)


def test_the_same_signal_twice_is_named_once():
    window = script(clock("stopped", 10), clock("stopped", 10.4))
    assert hold_exit(window, ModeState(COUNTDOWN))[0].signals == (SIGNAL_CLOCK,)


# -- Done when: the record signal is marked from_record --------------------------------------


def test_a_record_hold_alone_is_marked_from_the_record():
    call = hold_exit(script(status(10, "Hold")), ModeState(PRE_LAUNCH))[0]
    assert call.from_record is True
    assert call.signals == (SIGNAL_RECORD,)


def test_a_witness_signal_alone_is_not_from_the_record():
    for name in (SIGNAL_CLOCK, SIGNAL_SPEECH, SIGNAL_TEXT):
        call = hold_exit(script(SIGNALS[name](10)), ModeState(PRE_LAUNCH))[0]
        assert call.from_record is False


def test_a_record_hold_that_a_witness_also_saw_in_the_second_is_a_detector_call():
    window = script(status(10, "Hold"), text(10.5, hold_card=True))
    call = hold_exit(window, ModeState(COUNTDOWN))[0]
    assert call.signals == (SIGNAL_RECORD, SIGNAL_TEXT)
    assert call.from_record is False


@pytest.mark.parametrize("raw", ["Hold", "On Hold", "hold", " HOLD "])
def test_the_record_hold_is_read_by_either_name_of_the_status(raw):
    assert hold_exit(script(status(10, raw)), ModeState(COUNTDOWN))[0].signals == (SIGNAL_RECORD,)


def test_a_watch_that_starts_on_a_record_that_already_says_hold_moves_at_once():
    decider = make_decider(PRE_LAUNCH)
    actions = run(decider, script(baseline(0, "Hold")))
    assert actions == [Call(CALL_HOLD, at(0), (SIGNAL_RECORD,), from_record=True), EnterMode(HOLD)]


def test_a_status_value_that_is_not_text_gives_nothing():
    for bad in (None, 5, True, ["Hold"]):
        assert hold_exit(script(status(10, bad)), ModeState(COUNTDOWN)) == []


# -- order, late events, and the mode that the watch is in ----------------------------------


def test_the_call_time_is_the_oldest_signal_whatever_the_arrival_order():
    rows = [clock("stopped", 12), text(10, hold_card=True)]
    forward = hold_exit(script(*rows), ModeState(COUNTDOWN))
    backward = hold_exit(script(*reversed(rows)), ModeState(COUNTDOWN))
    assert forward[0].at == backward[0].at == at(10)


def test_a_late_signal_that_arrives_after_the_move_gives_no_second_call():
    decider = make_decider(COUNTDOWN)
    first = run(decider, script(clock("stopped", 12)))
    late = run(decider, script(text(10, hold_card=True), first_seq=2))
    assert len(calls_of(first)) == 1
    assert late == []
    assert len(decider.calls) == 1


def test_a_signal_from_before_the_mode_began_does_not_move_it_again():
    # HOLD went back to COUNTDOWN at second 20; the stopped clock at second 12 is old news
    window = script(clock("stopped", 12), status(13, "Hold"), clock("moving", 20))
    assert hold_exit(window, ModeState(COUNTDOWN, at(20))) == []


def test_a_signal_after_the_mode_began_moves_it_again():
    window = script(clock("stopped", 12), clock("moving", 20), clock("stopped", 24))
    assert hold_exit(window, ModeState(COUNTDOWN, at(20))) == [
        Call(CALL_HOLD, at(24), (SIGNAL_CLOCK,)),
        EnterMode(HOLD),
    ]


def test_a_signal_at_the_very_frame_of_the_entry_counts():
    window = script(clock("stopped", 20))
    assert len(hold_exit(window, ModeState(COUNTDOWN, at(20)))) == 2


def test_the_start_mode_counts_every_signal_in_the_window():
    assert len(hold_exit(script(clock("stopped", -500)), ModeState(PRE_LAUNCH))) == 2


def test_an_empty_window_gives_nothing():
    assert hold_exit((), ModeState(COUNTDOWN)) == []


def test_the_function_is_pure_it_does_not_change_the_window():
    window = tuple(script(clock("stopped", 10), text(10.2, hold_card=True)))
    before = [e.pulse.value for e in window]
    assert hold_exit(window, ModeState(COUNTDOWN)) == hold_exit(window, ModeState(COUNTDOWN))
    assert [e.pulse.value for e in window] == before


def test_find_hold_signals_lists_oldest_first():
    window = script(text(12, hold_card=True), clock("stopped", 10), clock("moving", 11))
    found = find_hold_signals(window)
    assert [(s.name, s.at) for s in found] == [(SIGNAL_CLOCK, at(10)), (SIGNAL_TEXT, at(12))]
    assert find_hold_signals(window, since=at(11)) == found[1:]


# -- the hard limits of the unit -------------------------------------------------------------


def test_the_call_carries_no_pulse_value():
    window = script(speech(10, hold=True))
    call = hold_exit(window, ModeState(COUNTDOWN))[0]
    assert call.detail == {}
    assert "hand written words" not in repr(call)


def test_the_module_imports_no_django_clock_thread_or_logging():
    tree = ast.parse(Path(signals_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"django", "time", "threading", "logging", "sqlite3", "random"}
    assert "datetime.now" not in ast.unparse(tree)


def test_the_trees_package_init_stays_empty():
    assert Path(signals_module.__file__).with_name("__init__.py").stat().st_size == 0


def test_the_names_match_the_merged_witnesses():
    from launch_liftoff.engine.witnesses import clock as clock_module
    from launch_liftoff.engine.witnesses import text as text_module

    assert signals_module.CLOCK_WITNESS == clock_module.NAME
    assert signals_module.CLOCK_STOPPED_KIND == clock_module.STOPPED
    assert signals_module.TEXT_WITNESS == text_module.NAME
    assert signals_module.TEXT_KIND == text_module.KIND


def test_the_speech_names_match_the_merged_witness():
    from launch_liftoff.engine import speech_read

    assert signals_module.SPEECH_WITNESS == speech_read.WITNESS
    assert signals_module.SPEECH_READ_KIND == speech_read.READ_KIND
