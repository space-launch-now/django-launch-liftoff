"""Tests of the decider (build plan U10).

Every fixture is hand-written; shape only. The trees here are small test trees: the real
``COUNTDOWN`` tree is another unit, so no rule of the design is tested here, only the decider.
"""

from __future__ import annotations

import ast
import datetime as datetime_module
import logging
import random
import time
from pathlib import Path

import pytest

import launch_liftoff.engine.decider as decider_module
from launch_liftoff.engine.actions import Call, EndWatch, EnterMode
from launch_liftoff.engine.decider import (
    LATE_LIMIT_S,
    Decider,
    ModeState,
    TreeError,
)
from launch_liftoff.engine.modes import (
    COUNTDOWN,
    DEFAULT_ROWS,
    ENDED,
    HOLD,
    LIFTOFF_CONFIRMED,
    PRE_LAUNCH,
    ModeError,
    ModeExit,
    ModeRow,
)
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from tests.engine.builders import look, pulse, script
from tests.helpers import at

PARAMS = EngineParams()


def looks(window):
    return [e for e in window if e.pulse.kind == "look"]


def two_looks_tree(window, mode, params):
    """Test tree: two looks in a row that say yes are a liftoff (the rule of P4, simplified).

    "In a row" means next to each other in the window and not more than 1.5 steps apart.
    """
    row = looks(window)
    for first, second in zip(row, row[1:], strict=False):
        gap = (second.pulse.frame_at - first.pulse.frame_at).total_seconds()
        if (
            first.pulse.value["yes"]
            and second.pulse.value["yes"]
            and gap <= 1.5 * params.look_frame_step_s
        ):
            return [
                Call("liftoff", second.pulse.frame_at, ("look",)),
                EnterMode(LIFTOFF_CONFIRMED),
            ]
    return []


def idle(window, mode, params):
    return []


def make_registry(**trees):
    registry = TreeRegistry()
    for name in ("pre_launch", "countdown", "hold"):
        registry.register(name, trees.get(name, idle))
    return registry


def make_decider(start=COUNTDOWN, rows=DEFAULT_ROWS, **trees):
    registry = make_registry(**trees)
    return Decider(ModeTable(rows, registry, start=start), registry, PARAMS)


def liftoff_decider():
    return make_decider(countdown=two_looks_tree)


def run(decider, events):
    """Feed the events in the order given; give every action returned, in order."""
    actions = []
    for event in events:
        actions.extend(decider.feed(event))
    return actions


def calls_of(actions):
    return [a for a in actions if isinstance(a, Call)]


# -- Done when: the two-looks rule, in order and swapped ------------------------------------


def test_two_looks_in_order_make_one_call_at_the_second_frame():
    # hand-written; shape only
    actions = run(liftoff_decider(), script((10, False), (11, True), (12, True), (13, False)))
    assert calls_of(actions) == [Call("liftoff", at(12), ("look",))]


def test_a_swap_of_two_answers_gives_the_same_call():
    # hand-written; shape only: answers 12 and 13 come back swapped (the shape of Tasks#1865)
    in_order = [look(10, False), look(11, True), look(12, True), look(13, True)]
    swapped = [look(10, False), look(11, True), look(13, True), look(12, True)]
    first = run(liftoff_decider(), script(*in_order))
    second = run(liftoff_decider(), script(*swapped))
    assert calls_of(first) == calls_of(second) == [Call("liftoff", at(12), ("look",))]


def test_one_yes_alone_never_decides():
    assert run(liftoff_decider(), script((10, False), (11, True), (12, False))) == []


def test_yes_that_arrives_late_still_completes_the_pair():
    # 11 and 12 say yes; 12 arrives first, then 11 (late, but inside the window)
    decider = liftoff_decider()
    assert run(decider, script((10, False), (12, True))) == []
    actions = run(decider, script((11, True), first_seq=3))
    assert calls_of(actions) == [Call("liftoff", at(12), ("look",))]


# -- Done when: 200 shuffled arrival orders ---------------------------------------------------

# hand-written; shape only: a first yes, one lone yes, and one pair of yes in a row
SHUFFLE_ANSWERS = [
    (0, False),
    (1, False),
    (2, False),
    (3, True),
    (4, True),
    (5, False),
    (6, False),
    (7, True),
    (8, False),
    (9, False),
    (10, False),
    (11, False),
]


def test_200_seeded_shuffles_give_the_same_call_list():
    rng = random.Random(1876)
    pulses = [look(sec, yes) for sec, yes in SHUFFLE_ANSWERS]
    orders = set()
    results = []
    for _ in range(200):
        arrival = pulses[:]
        rng.shuffle(arrival)
        orders.add(tuple(p.frame_at for p in arrival))
        decider = liftoff_decider()
        results.append(calls_of(run(decider, script(*arrival))))
        assert decider.mode == LIFTOFF_CONFIRMED
    assert len(orders) >= 190, "the shuffles must be different orders"
    assert results[0] == [Call("liftoff", at(4), ("look",))]
    assert all(result == results[0] for result in results)


def test_the_same_events_in_seq_order_give_the_same_actions_twice():
    # This is the test of "the same result live and in replay": a replay feeds the events of a
    # live run in seq order, and a new decider must give the same actions, in the same order.
    arrival = [look(3, True), look(0, False), look(4, True), look(2, False), look(1, False)]
    events = script(*arrival)
    live = run(liftoff_decider(), events)
    replay = run(liftoff_decider(), sorted(events, key=lambda e: e.seq))
    assert live == replay
    assert calls_of(live) == [Call("liftoff", at(4), ("look",))]


# -- Done when: a late "no" never undoes a call; equal frame times order by seq --------------


def test_a_late_no_never_undoes_a_call():
    # The tree keeps no mode change, so it keeps asking; the call stays and is not repeated.
    def tree(window, mode, params):
        row = looks(window)
        if len(row) >= 2 and all(e.pulse.value["yes"] for e in row[-2:]):
            return [Call("liftoff", row[-1].pulse.frame_at, ("look",))]
        return []

    decider = make_decider(countdown=tree)
    actions = run(decider, script((10, True), (12, True)))
    assert calls_of(actions) == [Call("liftoff", at(12), ("look",))]
    # a "no" for frame 11 arrives late; the tree no longer sees two yes in a row
    late = run(decider, script((11, False), first_seq=3))
    assert late == []
    assert decider.calls == (Call("liftoff", at(12), ("look",)),)
    assert decider.mode == COUNTDOWN


def test_a_late_no_after_the_final_mode_changes_nothing():
    decider = liftoff_decider()
    run(decider, script((10, True), (11, True)))
    assert decider.done
    assert run(decider, script((10.5, False), first_seq=3)) == []
    assert decider.calls == (Call("liftoff", at(11), ("look",)),)


def test_equal_frame_times_order_by_seq():
    seen = []

    def tree(window, mode, params):
        seen.append([(e.pulse.witness, e.seq) for e in window])
        return []

    decider = make_decider(countdown=tree)
    first, second, third = script(
        pulse("a", "x", frame_at=at(5)),
        pulse("b", "x", frame_at=at(5)),
        pulse("c", "x", frame_at=at(5)),
    )
    # arrival order differs from seq order
    for event in (third, first, second):
        decider.feed(event)
    assert seen[-1] == [("a", 1), ("b", 2), ("c", 3)]
    assert [e.seq for e in decider.window] == [1, 2, 3]


def test_frame_time_comes_before_seq():
    decider = make_decider()
    early, late = script(pulse(frame_at=at(5)), pulse(frame_at=at(6)))  # seq 1 and 2
    decider.feed(late)
    decider.feed(early)
    assert [e.pulse.frame_at for e in decider.window] == [at(5), at(6)]


# -- Done when: no clock ------------------------------------------------------------------


def test_the_decider_runs_with_every_clock_call_patched_to_raise(monkeypatch):
    events = script(look(1, True), look(2, True))

    def boom(*args, **kwargs):
        raise AssertionError("the decider read the clock")

    class NoNow(datetime_module.datetime):
        now = classmethod(boom)
        utcnow = classmethod(boom)
        today = classmethod(boom)

    for name in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "sleep"):
        monkeypatch.setattr(time, name, boom)
    monkeypatch.setattr(datetime_module, "datetime", NoNow)
    monkeypatch.setattr(decider_module, "datetime", NoNow)
    actions = run(liftoff_decider(), events)
    assert calls_of(actions) == [Call("liftoff", at(2), ("look",))]


def test_the_source_has_no_clock_thread_database_or_django():
    tree = ast.parse(Path(decider_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"time", "threading", "django", "asyncio", "sched", "socket"}
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not called & {"now", "utcnow", "today", "time", "monotonic", "sleep", "perf_counter"}


# -- Late limit, window ------------------------------------------------------------------------


def test_an_event_more_than_30_s_behind_the_newest_is_dropped_and_noted(caplog):
    decider = liftoff_decider()
    run(decider, script((100, False)))
    stale = script((69.9, True), first_seq=2)[0]
    with caplog.at_level(logging.WARNING, logger=decider_module.__name__):
        assert decider.feed(stale) == []
    assert decider.dropped == (stale,)
    assert decider.dropped_count == 1
    assert stale not in decider.window
    assert "seq=2" in caplog.text and "lag=30.1s" in caplog.text


def test_an_event_exactly_30_s_behind_is_kept():
    decider = liftoff_decider()
    run(decider, script((100, False)))
    decider.feed(script((70, True), first_seq=2)[0])
    assert decider.dropped_count == 0
    assert [e.pulse.frame_at for e in decider.window] == [at(70), at(100)]


def test_the_limit_is_a_named_value_of_30_s():
    assert LATE_LIMIT_S == 30.0


def test_the_late_limit_can_be_set():
    registry = make_registry()
    decider = Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, late_limit_s=5)
    run(decider, script((20, False), (14.9, False)))
    assert decider.dropped_count == 1


@pytest.mark.parametrize("bad", [0, -1, True, "30", None])
def test_a_bad_late_limit_is_refused(bad):
    registry = make_registry()
    with pytest.raises(ValueError, match="late_limit_s"):
        Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, late_limit_s=bad)


def test_old_events_leave_the_window():
    decider = make_decider()
    run(decider, script((0, False), (10, False), (45, False)))
    assert [e.pulse.frame_at for e in decider.window] == [at(45)]


def test_keep_latest_keeps_the_newest_event_of_a_kind_past_the_limit():
    registry = make_registry()
    decider = Decider(
        ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=["record.net"]
    )

    def net(sec, tag):
        return pulse("record", "record.net", {"net": tag}, at(sec))

    run(decider, script(net(0, "a"), net(5, "b"), look(100, False)))
    kept = [(e.pulse.kind, e.pulse.value) for e in decider.window]
    assert kept == [("record.net", {"net": "b"}), ("look", {"yes": False})]
    run(decider, script(net(101, "c"), first_seq=4))
    assert [e.pulse.value for e in decider.window if e.pulse.kind == "record.net"] == [{"net": "c"}]


def test_without_keep_latest_a_quiet_kind_is_forgotten():
    decider = make_decider()
    run(decider, script(pulse("record", "record.net", {}, at(0)), look(100, False)))
    assert [e.pulse.kind for e in decider.window] == ["look"]


# -- What a tree gets and may return -----------------------------------------------------------


def test_a_tree_gets_a_tuple_the_mode_state_and_the_params():
    got = []

    def tree(window, mode, params):
        got.append((window, mode, params))
        return []

    decider = make_decider(countdown=tree)
    run(decider, script((1, False)))
    window, mode, params = got[0]
    assert isinstance(window, tuple) and len(window) == 1
    assert mode == ModeState(COUNTDOWN, None)
    assert params is PARAMS


def test_the_tree_of_the_current_mode_is_the_one_that_runs():
    ran = []
    decider = make_decider(
        start=PRE_LAUNCH,
        pre_launch=lambda w, m, p: ran.append("pre_launch") or [],
        countdown=lambda w, m, p: ran.append("countdown") or [],
    )
    decider.feed(script((1, False))[0])
    assert ran == ["pre_launch"]


def test_a_tree_may_return_any_iterable():
    decider = make_decider(countdown=lambda w, m, p: (a for a in [Call("hold", at(1), ("x",))]))
    assert calls_of(run(decider, script((1, False)))) == [Call("hold", at(1), ("x",))]


@pytest.mark.parametrize("bad", [None, "EnterMode", [object()], [("x",)]])
def test_a_tree_that_returns_something_else_raises(bad):
    decider = make_decider(countdown=lambda w, m, p: bad)
    with pytest.raises(TreeError):
        decider.feed(script((1, False))[0])


def test_the_same_call_is_returned_once():
    decider = make_decider(countdown=lambda w, m, p: [Call("hold", at(1), ("x",), {"n": 1})])
    first = run(decider, script((1, False), (2, False)))
    assert first == [Call("hold", at(1), ("x",), {"n": 1})]
    assert run(decider, script((3, False), first_seq=3)) == []
    assert len(decider.calls) == 1


def test_two_calls_that_differ_are_both_returned():
    def tree(window, mode, params):
        return [Call("hold", e.pulse.frame_at, ("x",)) for e in window]

    decider = make_decider(countdown=tree)
    actions = run(decider, script((1, False), (2, False)))
    assert [c.at for c in calls_of(actions)] == [at(1), at(2)]


# -- Mode changes ------------------------------------------------------------------------------


def test_a_mode_change_runs_the_new_tree_on_the_same_window_at_once():
    seen = []

    def pre_launch(window, mode, params):
        return [EnterMode(COUNTDOWN)] if window else []

    def countdown(window, mode, params):
        seen.append((mode, [e.seq for e in window]))
        return [Call("hold", at(2), ("clock",)), EnterMode(HOLD)]

    decider = make_decider(start=PRE_LAUNCH, pre_launch=pre_launch, countdown=countdown)
    actions = run(decider, script((2, False)))
    # one event brought both moves and the call, in order
    assert actions == [
        EnterMode(COUNTDOWN),
        Call("hold", at(2), ("clock",)),
        EnterMode(HOLD),
    ]
    assert seen == [(ModeState(COUNTDOWN, at(2), came_from=PRE_LAUNCH), [1])]
    assert decider.mode == HOLD


def test_entered_at_is_the_frame_time_of_the_event_that_moved_the_watch():
    got = []

    def countdown(window, mode, params):
        got.append(mode)
        return []

    decider = make_decider(
        start=PRE_LAUNCH,
        pre_launch=lambda w, m, p: [EnterMode(COUNTDOWN)] if len(w) == 2 else [],
        countdown=countdown,
    )
    run(decider, script((1, False), (7, False)))
    assert got == [ModeState(COUNTDOWN, at(7), came_from=PRE_LAUNCH)]
    run(decider, script((8, False), first_seq=3))
    assert got[-1] == ModeState(COUNTDOWN, at(7), came_from=PRE_LAUNCH)


def test_end_watch_enters_ended_and_stops_the_decider():
    decider = make_decider(countdown=lambda w, m, p: [EndWatch("stream_ended")])
    assert run(decider, script((1, False))) == [EndWatch("stream_ended")]
    assert decider.mode == ENDED and decider.done
    assert run(decider, script((2, False), first_seq=2)) == []
    assert len(decider.window) == 1, "a decider that is done takes no more events"


def test_a_move_the_table_does_not_allow_raises_and_changes_nothing():
    decider = make_decider(
        countdown=lambda w, m, p: [
            Call("hold", at(1), ("x",)),
            EnterMode(HOLD),
            EnterMode(PRE_LAUNCH),
        ]
    )
    with pytest.raises(TreeError, match="no exit"):
        decider.feed(script((1, False))[0])
    assert decider.mode == COUNTDOWN
    assert decider.calls == ()


def test_a_move_to_the_same_mode_raises():
    decider = make_decider(countdown=lambda w, m, p: [EnterMode(COUNTDOWN)])
    with pytest.raises(TreeError):
        decider.feed(script((1, False))[0])


def test_a_loop_of_mode_changes_inside_one_event_raises():
    decider = make_decider(
        start=PRE_LAUNCH,
        pre_launch=lambda w, m, p: [EnterMode(COUNTDOWN)],
        countdown=lambda w, m, p: [EnterMode(PRE_LAUNCH)],
    )
    with pytest.raises(TreeError, match="loop"):
        decider.feed(script((1, False))[0])
    assert decider.mode == PRE_LAUNCH


def test_a_mode_may_be_entered_again_on_a_later_event():
    def pre_launch(window, mode, params):
        return [EnterMode(COUNTDOWN)] if len(window) % 2 else []

    def countdown(window, mode, params):
        return [EnterMode(PRE_LAUNCH)] if len(window) % 2 == 0 else []

    decider = make_decider(start=PRE_LAUNCH, pre_launch=pre_launch, countdown=countdown)
    actions = run(decider, script((1, False), (2, False), (3, False)))
    assert actions == [EnterMode(COUNTDOWN), EnterMode(PRE_LAUNCH), EnterMode(COUNTDOWN)]


# -- Construction ------------------------------------------------------------------------------


def test_a_row_whose_tree_is_not_registered_is_refused():
    full = make_registry()
    table = ModeTable(DEFAULT_ROWS, full)
    empty = TreeRegistry()
    empty.register("pre_launch", idle)
    with pytest.raises(ModeError, match="countdown"):
        Decider(table, empty, PARAMS)


def test_the_decider_starts_in_the_start_mode():
    assert make_decider(start=PRE_LAUNCH).mode == PRE_LAUNCH
    assert make_decider(start=COUNTDOWN).mode == COUNTDOWN


def test_a_custom_table_works():
    rows = (
        ModeRow("A", (), "pre_launch", (ModeExit("Z"),)),
        ModeRow("Z", (), None, (), final=True),
    )
    registry = make_registry(pre_launch=lambda w, m, p: [EnterMode("Z")])
    decider = Decider(ModeTable(rows, registry, start="A"), registry, PARAMS)
    assert run(decider, script((1, False))) == [EnterMode("Z")]
    assert decider.done
