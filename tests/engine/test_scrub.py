"""The pure rules of a scrub in any mode (Tasks#1862, ``trees/scrub.py``). Invented words only."""

from __future__ import annotations

import logging

import pytest

from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, HOLD, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.runner import engine_parts
from launch_liftoff.engine.table import ModeTable
from launch_liftoff.engine.trees import scrub
from launch_liftoff.timeutil import iso
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


def read(sec, *, quote_end=None, placed=True, called_off=True):
    value = {"called_off": called_off, "hold": False, "resumed": False, "placed": placed}
    value["quote"] = "invented words"
    if quote_end is not None:
        value["quote_end"] = iso(at(quote_end))
    return pulse("speech", "read", value, at(sec))


def pending_call(sec, quote_end=None):
    detail = {} if quote_end is None else {scrub.QUOTE_END_KEY: iso(at(quote_end))}
    return Call(scrub.CALL_SCRUB_PENDING, at(sec), ("speech",), detail)


def mode_with(*calls, name=HOLD, entered=None):
    return ModeState(name, entered, tuple(calls))


# -- pending ---------------------------------------------------------------------------------------


def test_a_scrub_is_open_from_the_notice_until_the_next_count_resumed():
    first = pending_call(10, quote_end=12)
    resumed = scrub.count_resumed_call(at(20), "clock", scrub.pending([first]))
    assert scrub.pending([]) is None
    assert scrub.pending([first]) == scrub.Pending(at(10), at(12))
    assert scrub.pending([first, resumed]) is None
    again = pending_call(30)
    assert scrub.pending([first, resumed, again]) == scrub.Pending(at(30), at(30))


def test_a_quote_end_before_the_words_is_taken_as_the_words_themselves():
    assert scrub.pending([pending_call(10, quote_end=5)]).quote_end == at(10)


# -- the first called-off read, in PRE_LAUNCH and COUNTDOWN ----------------------------------------


@pytest.mark.parametrize("mode", [PRE_LAUNCH, COUNTDOWN])
def test_the_first_called_off_read_gives_the_notice_and_the_move_to_hold(mode):
    actions = scrub.pending_rule(
        tuple(script(read(10, quote_end=13))), mode_with(name=mode), PARAMS
    )
    assert actions == [pending_call(10, quote_end=13), EnterMode(HOLD)]


@pytest.mark.parametrize("mode", [PRE_LAUNCH, COUNTDOWN])
def test_a_read_that_is_not_called_off_gives_nothing(mode):
    window = tuple(script(read(10, called_off=False)))
    assert scrub.pending_rule(window, mode_with(name=mode), PARAMS) == []


def test_the_rule_gives_no_second_notice_while_a_scrub_is_open():
    window = tuple(script(read(10), read(30)))
    assert scrub.pending_rule(window, mode_with(pending_call(10), name=COUNTDOWN), PARAMS) == []


def test_a_read_from_before_the_count_resumed_does_not_open_a_new_scrub():
    first = pending_call(10)
    resumed = scrub.count_resumed_call(at(20), "clock", scrub.pending([first]))
    mode = mode_with(first, resumed, name=COUNTDOWN)
    assert scrub.pending_rule(tuple(script(read(15))), mode, PARAMS) == []  # the old words
    assert scrub.pending_rule(tuple(script(read(25))), mode, PARAMS)[0].at == at(25)  # new words


def test_the_notice_and_the_state_hold_no_quote_and_the_tree_logs_nothing(caplog):
    caplog.set_level(logging.DEBUG)
    actions = scrub.pending_rule(tuple(script(read(10))), mode_with(name=COUNTDOWN), PARAMS)
    assert "invented words" not in repr(actions)
    assert caplog.records == []


def test_the_real_trees_of_prelaunch_and_countdown_join_the_rule():
    parts = engine_parts()
    for name, tree in (("PRE_LAUNCH", "pre_launch"), ("COUNTDOWN", "countdown")):
        decider = Decider(
            ModeTable(DEFAULT_ROWS, parts.trees), parts.trees, PARAMS, start_mode=name
        )
        out = []
        for event in script(read(10)):
            out.extend(decider.feed(event))
        assert [a.kind for a in out if isinstance(a, Call)] == ["scrub_pending"], tree
        assert decider.mode == HOLD


# -- the second signals ----------------------------------------------------------------------------


def found(first=20, quote_end=25):
    return scrub.Pending(at(first), at(quote_end))


def signals_of(*rows, first=20, quote_end=25, calls=()):
    return scrub.confirmations(tuple(script(*rows)), found(first, quote_end), calls)


def test_words_in_a_later_sentence_are_a_second_signal_and_not_independent():
    [one] = signals_of(read(30, quote_end=33))
    assert (one.signal, one.independent) == ("speech", False)


def test_the_same_sentence_read_again_is_one_signal_not_two():
    # Difference 3: a read each 30 s can see one sentence twice. A read that starts inside the
    # first sentence, or at it, adds nothing; one that starts after its end is a new sentence.
    assert signals_of(read(20, quote_end=25)) == []
    assert signals_of(read(24, quote_end=25)) == []
    assert signals_of(read(25, quote_end=28)) == []
    assert len(signals_of(read(25.5, quote_end=28))) == 1


def test_words_that_were_not_found_in_the_audio_are_no_signal():
    assert signals_of(read(40, placed=False)) == []


def test_a_stopped_or_missing_clock_is_no_second_signal():
    # Difference 2: a real hold stops the clock too.
    rows = [
        pulse("clock", "stopped", {}, at(30)),
        pulse("clock", "no_clock", {}, at(31)),
        pulse("clock", "moving", {}, at(32)),
    ]
    assert signals_of(*rows) == []


def test_a_scrub_card_after_the_words_is_a_second_signal_at_any_time():
    card = pulse("text", "text", {"scrub_card": True}, at(70))
    [one] = signals_of(card)
    assert (one.signal, one.independent) == ("text", True)
    late = pulse("text", "text", {"scrub_card": True}, at(600))
    assert [c.signal for c in signals_of(late)] == ["text"]  # the design sets no limit
    assert signals_of(pulse("text", "text", {"hold_card": True}, at(30))) == []


def test_a_scrub_card_before_the_words_counts_only_in_the_minute_before_them():
    card = pulse("text", "text", {"scrub_card": True}, at(40))
    assert [c.signal for c in signals_of(card, first=100, quote_end=105)] == ["text"]
    assert signals_of(card, first=101, quote_end=105) == []


def test_a_net_move_to_another_day_is_a_signal_and_a_move_on_the_same_day_is_not():
    other = {"old": "2026-01-01T23:50:00Z", "new": "2026-01-02T00:20:00Z"}
    same = {"old": "2026-01-01T10:00:00Z", "new": "2026-01-01T10:30:00Z"}
    assert [c.signal for c in signals_of(pulse("record", "record.net", other, at(30)))] == [
        "record"
    ]
    assert signals_of(pulse("record", "record.net", same, at(30))) == []
    assert signals_of(pulse("record", "record.net", {"old": "bad", "new": "bad"}, at(30))) == []


def test_only_the_end_of_the_broadcast_counts_not_a_stall():
    ended = pulse("stream_live", "stream_lost", {"status": "ended"}, at(30))
    assert [c.signal for c in signals_of(ended)] == ["stream"]
    for status in ("stalled", "replay", "upcoming"):
        lost = pulse("stream_live", "stream_lost", {"status": status}, at(30))
        assert signals_of(lost) == []


def test_a_signal_from_before_the_last_resume_does_not_count():
    resumed = scrub.count_resumed_call(at(40), "clock", found())
    assert signals_of(read(35, quote_end=36), calls=(resumed,)) == []


def test_the_level_is_high_when_a_signal_that_is_not_speech_agrees_and_medium_otherwise():
    words = scrub.Confirmation(at(30), "speech", False)
    card = scrub.Confirmation(at(31), "text", True)
    assert scrub.scrub_call(found(), [words]).detail == {"level": "medium"}
    call = scrub.scrub_call(found(), [words, card])
    assert call.detail == {"level": "high"}
    assert (call.kind, call.at, call.signals) == ("scrub", at(20), ("speech", "text"))


# -- the state over a restart ----------------------------------------------------------------------


def test_the_open_state_round_trips_through_the_saved_engine_state():
    state = scrub.saved_state(scrub.Pending(at(10), at(14)))
    assert state == {"at": iso(at(10)), "quote_end": iso(at(14))}
    call = scrub.restored_call(state)
    assert scrub.pending([call]) == scrub.Pending(at(10), at(14))
    assert scrub.saved_state(None) is None


@pytest.mark.parametrize("damaged", [None, {}, "x", {"at": "nope", "quote_end": "nope"}, {"at": 1}])
def test_an_old_or_damaged_saved_state_restores_no_scrub(damaged):
    assert scrub.restored_call(damaged) is None


def test_a_decider_that_starts_with_the_call_has_the_scrub_open_and_never_returns_it_again():
    parts = engine_parts()
    call = scrub.restored_call(scrub.saved_state(scrub.Pending(at(10), at(14))))
    decider = Decider(
        ModeTable(DEFAULT_ROWS, parts.trees),
        parts.trees,
        PARAMS,
        start_mode=HOLD,
        start_calls=(call,),
    )
    assert scrub.pending(decider.calls) is not None
    out = []
    for event in script(read(30)):  # a new sentence after the first words
        out.extend(decider.feed(event))
    assert [a.kind for a in out if isinstance(a, Call)] == ["scrub"]
    assert out[-1] == EnterMode("SCRUBBED")


# -- Tasks#1862 difference 1: the timed reads run in PRE_LAUNCH too -------------------------------


def test_the_speech_witness_runs_in_prelaunch_in_every_state_of_it():
    # A scrub said in PRE_LAUNCH in words outside the list would leave the 30 s window before
    # COUNTDOWN opens. The speech witness (with its timed reads) is in the row, and the late state
    # of PRE_LAUNCH (Tasks#2022) changes the clock and the look but never the speech.
    from launch_liftoff.engine.trees import prelaunch

    row = next(r for r in DEFAULT_ROWS if r.name == PRE_LAUNCH)
    assert "speech" in row.witnesses
    record = pulse(
        "record", "record.baseline", {"net": iso(at(0)), "status": "Go for Launch"}, at(0)
    )
    late = tuple(script(record, pulse("tick", "tick", {"second": 1}, at(500))))
    assert prelaunch.late_state(PRE_LAUNCH, late, PARAMS)  # the late state holds here
    assert "speech" in prelaunch.witnesses_for(PRE_LAUNCH, row.witnesses, late, PARAMS)
    assert "speech" in prelaunch.witnesses_for(PRE_LAUNCH, row.witnesses, (), PARAMS)


def test_a_called_off_read_in_prelaunch_is_no_longer_ignored():
    parts = engine_parts()
    decider = Decider(ModeTable(DEFAULT_ROWS, parts.trees), parts.trees, PARAMS)
    assert decider.mode == PRE_LAUNCH
    out = []
    for event in script(read(10)):
        out.extend(decider.feed(event))
    assert [a.kind for a in out if isinstance(a, Call)] == ["scrub_pending"]
    assert decider.mode == HOLD
