"""The pure rules of a scrub in any mode (Tasks#1862, ``trees/scrub.py``). Invented words only."""

from __future__ import annotations

import itertools
import logging
import random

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


# -- the count resumed in the same window as the called-off words ----------------------------------


def heard(sec, words, key):
    """A read handled at ``sec`` of words that started at ``words``."""
    value = {"called_off": False, "hold": False, "resumed": False, "placed": True, key: True}
    value["quote"] = "invented words"
    value["quote_start"] = iso(at(words))
    value["quote_end"] = iso(at(words + 1))
    return pulse("speech", "read", value, at(sec))


def fed(mode, *rows):
    """The actions of the real decider that starts in ``mode``, and the decider."""
    parts = engine_parts()
    decider = Decider(
        parts.table, parts.trees, PARAMS, keep_latest=parts.keep_latest, start_mode=mode
    )
    return [action for event in script(*rows) for action in decider.feed(event)], decider


@pytest.mark.parametrize("mode", [PRE_LAUNCH, COUNTDOWN, HOLD])
@pytest.mark.parametrize("order", [("resumed", "called_off"), ("called_off", "resumed")])
def test_resume_words_said_after_the_called_off_words_answer_the_scrub(mode, order):
    words = {"called_off": 10, "resumed": 15}
    actions, decider = fed(mode, *(heard(20, words[key], key) for key in order))
    assert decider.mode == COUNTDOWN
    assert scrub.pending(decider.calls) is None
    calls = [a.kind for a in actions if isinstance(a, Call)]
    # From HOLD with the resume fed first, the watch is in COUNTDOWN when the scrub is read.
    assert calls == ["scrub_pending", "count_resumed"]


@pytest.mark.parametrize("mode", [PRE_LAUNCH, COUNTDOWN, HOLD])
@pytest.mark.parametrize("order", [("resumed", "called_off"), ("called_off", "resumed")])
@pytest.mark.parametrize("resumed_words", [5, 10])  # before the scrub words, and with them
def test_resume_words_not_said_after_the_called_off_words_do_not_answer_the_scrub(
    mode, order, resumed_words
):
    words = {"called_off": 10, "resumed": resumed_words}
    actions, decider = fed(mode, *(heard(20, words[key], key) for key in order))
    assert decider.mode == HOLD
    assert [a.kind for a in actions if isinstance(a, Call)] == ["scrub_pending"]


@pytest.mark.parametrize("mode", [PRE_LAUNCH, COUNTDOWN, HOLD])
@pytest.mark.parametrize("order", list(itertools.permutations(range(4))))
@pytest.mark.parametrize(
    "resumed_words,called_off_words",
    [(5, 7), (7, 5), (5, 5), (15, 5), (5, 15), (25, 15), (15, 25), (35, 5), (5, 35), (35, 37)],
)
def test_no_mix_of_speech_and_clock_signals_loops_the_modes(
    mode, order, resumed_words, called_off_words
):
    """Every order of the four signals (each shorter order is a start of one of these)."""

    def row(kind, sec):
        if kind == 0:
            return heard(sec, min(resumed_words, sec), "resumed")
        if kind == 1:
            return heard(sec, min(called_off_words, sec), "called_off")
        if kind == 2:
            return pulse("clock", "stopped", {}, at(sec))
        return pulse("clock", "moving", {"restarted_at": iso(at(sec))}, at(sec))

    fed(mode, *(row(kind, 10 * n) for n, kind in enumerate(order, start=1)))  # no TreeError


def test_an_answered_hold_signal_stays_answered_when_a_later_move_of_the_run_leaves_countdown():
    # The NET moves before the reply with the older words arrives: HOLD, COUNTDOWN (the count was
    # on again), PRE_LAUNCH (the NET moved), and the stop that was answered must not hold again.
    def tick(sec):
        return pulse("tick", "tick", {}, at(sec))

    record = {"net": iso(at(40)), "status": "Go for Launch"}
    moved = {"old": iso(at(40)), "new": iso(at(130))}
    _, decider = fed(
        COUNTDOWN,
        pulse("record", "record.baseline", record, at(0)),
        tick(10),
        pulse("clock", "stopped", {}, at(10)),
        tick(20),
        heard(20, 15, "resumed"),
        tick(30),
        pulse("record", "record.net", moved, at(30)),
        tick(40),
        heard(40, 5, "called_off"),
    )
    assert decider.mode == PRE_LAUNCH
    assert [c.kind for c in decider.calls][-2:] == ["scrub_pending", "count_resumed"]


# -- an ordinary hold: a repeat card read or a lagging status is no new hold ----------------------


def card(sec):
    value = {"hold_card": True, "scrub_card": False, "strings": []}
    return pulse("text", "text", value, at(sec))


def hold_status(sec):
    value = {"old": "Go for Launch", "new": "Hold"}
    return pulse("record", "record.status", value, at(sec))


def slow_yes(sec):
    return pulse("look", "look", {"yes": True, "slow": True}, at(sec))


def tick(sec):
    return pulse("tick", "tick", {}, at(sec))


def watching():
    """The real decider in ``COUNTDOWN`` and a feeder that gives each pulse the next number."""
    parts = engine_parts()
    decider = Decider(
        parts.table, parts.trees, PARAMS, keep_latest=parts.keep_latest, start_mode=COUNTDOWN
    )
    numbers = itertools.count(1)

    def feed(*pulses):
        for item in pulses:
            decider.feed(script(item, first_seq=next(numbers))[0])

    return decider, feed


def kinds(decider):
    return [c.kind for c in decider.calls]


def test_a_launch_library_hold_status_that_lags_the_resume_words_does_not_keep_the_hold():
    decider, feed = watching()
    feed(heard(14, 10, "hold"), hold_status(22))
    assert decider.mode == HOLD
    feed(heard(30, 18, "resumed"))
    assert decider.mode == COUNTDOWN
    feed(tick(31), tick(70))
    assert decider.mode == COUNTDOWN
    assert kinds(decider) == ["hold"]


def test_a_card_read_again_after_the_resume_words_does_not_delay_the_resume():
    decider, feed = watching()
    feed(card(5), card(10), card(15), card(20), card(25))
    assert decider.mode == HOLD
    feed(heard(28, 17, "resumed"))
    assert decider.mode == COUNTDOWN
    feed(tick(30), tick(56), tick(90))
    assert decider.mode == COUNTDOWN
    assert kinds(decider) == ["hold"]


@pytest.mark.parametrize("reply,last_card", [(28, 30), (40, 45)])
def test_a_card_that_stays_up_past_a_late_reply_holds_again_with_no_second_notice(reply, last_card):
    decider, feed = watching()
    feed(*(card(sec) for sec in range(5, reply, 5)))
    feed(heard(reply, 17, "resumed"))
    assert decider.mode == COUNTDOWN
    feed(card(last_card))
    assert decider.mode == HOLD
    assert kinds(decider) == ["hold"]  # the count ran for less than 20 s (Tasks#2155)
    # the card is gone: the next slow look that sees the count ends the hold
    feed(tick(last_card + 10), slow_yes(last_card + 12))
    assert decider.mode == COUNTDOWN


@pytest.mark.parametrize("new_signal", [card, hold_status], ids=["card", "status"])
def test_a_card_or_status_that_comes_after_the_count_resumed_holds_again(new_signal):
    decider, feed = watching()
    feed(heard(14, 10, "hold"), heard(30, 18, "resumed"))
    assert decider.mode == COUNTDOWN
    feed(new_signal(45))
    assert decider.mode == HOLD
    assert kinds(decider) == ["hold", "hold"]


@pytest.mark.parametrize(
    "newer",
    [pulse("clock", "stopped", {}, at(25)), heard(27, 25, "hold")],
    ids=["clock", "speech"],
)
def test_a_slow_look_older_than_a_stop_or_a_spoken_hold_does_not_end_the_hold(newer):
    decider, feed = watching()
    feed(card(10), newer, slow_yes(20))  # the reply of the look comes late
    assert decider.mode == HOLD
    feed(pulse("clock", "no_clock", {}, at(28)))  # a slow yes does not end a standing clock
    feed(slow_yes(30))
    assert decider.mode == COUNTDOWN


def test_a_slow_look_older_than_the_scrub_words_does_not_resume_the_count():
    decider, feed = watching()
    feed(card(10), heard(30, 25, "called_off"))
    assert kinds(decider) == ["hold", "scrub_pending"]
    feed(slow_yes(20))  # the reply of the look comes after the reply with the words
    assert decider.mode == HOLD
    assert kinds(decider) == ["hold", "scrub_pending"]
    feed(slow_yes(35))
    assert kinds(decider) == ["hold", "scrub_pending", "count_resumed"]


def test_no_random_mix_of_signals_loops_the_modes_or_calls_one_hold_twice():
    rng = random.Random(1862)

    def one(sec):
        said = sec - rng.choice([0, 2, 8, 20])
        kind = rng.randrange(8)
        if kind < 3:
            return heard(sec, said, ("hold", "resumed", "called_off")[kind])
        if kind == 3:
            return pulse("clock", "stopped", {}, at(said))
        if kind == 4:
            return pulse("clock", "moving", {"restarted_at": iso(at(said))}, at(sec))
        if kind == 5:
            return card(said)
        if kind == 6:
            return hold_status(said)
        return slow_yes(said)

    for _ in range(3000):
        decider, feed = watching()
        sec = 0
        for _ in range(rng.randrange(2, 9)):
            sec += rng.choice([1, 3, 7, 15, 35])
            feed(one(sec))  # no TreeError
        # a hold signal that the count answered never gives a hold call again
        held = [c.at for c in decider.calls if c.kind == "hold"]
        assert held == sorted(set(held))
