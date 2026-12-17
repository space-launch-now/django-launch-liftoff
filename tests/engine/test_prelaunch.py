"""Tests of the ``PRE_LAUNCH`` tree (build plan U16).

Each test runs a real ``Decider`` with the real mode table. Fixtures are hand-written; shape only.
The ``COUNTDOWN`` and ``HOLD`` trees are other units, so here they are idle stubs.
"""

from __future__ import annotations

import ast
from pathlib import Path

import launch_liftoff.engine.trees.prelaunch as prelaunch_module
from launch_liftoff.engine.actions import Call, EnterMode
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, HOLD, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees.prelaunch import (
    KEEP_LATEST,
    TREE_NAME,
    compose,
    latest_net,
    now_of,
    register,
    time_rule,
)
from launch_liftoff.timeutil import iso
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


def idle(window, mode, params):
    return []


def make_decider(rules=(), keep_latest=KEEP_LATEST):
    registry = TreeRegistry()
    register(registry, rules)
    registry.register("countdown", idle)
    registry.register("hold", idle)
    return Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=keep_latest)


def tick(sec):
    return pulse("tick", "tick", {"second": int(sec)}, at(sec))


def baseline(net_sec, frame_sec=-200):
    value = {"status": "Go", "net": iso(at(net_sec)), "open": True}
    return pulse("record", "record.baseline", value, at(frame_sec))


def net_move(old_sec, new_sec, frame_sec):
    value = {
        "old": iso(at(old_sec)),
        "new": iso(at(new_sec)),
        "delta_s": float(new_sec - old_sec),
    }
    return pulse("record", "record.net", value, at(frame_sec))


def look_yes(sec):
    return pulse("look", "look", {"yes": True}, at(sec))


def run(decider, rows):
    actions = []
    for event in script(*rows):
        actions.extend(decider.feed(event))
    return actions


def ticks(start, stop):
    return [tick(s) for s in range(start, stop + 1)]


# -- Done when: ticks at NET - 31 s and NET - 30 s -------------------------------------------


def test_tick_at_net_minus_31_does_not_open_and_minus_30_opens_once():
    decider = make_decider()
    assert run(decider, [baseline(0), tick(-32), tick(-31)]) == []
    assert decider.mode == PRE_LAUNCH
    assert run(decider, [tick(-30)]) == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN
    assert decider.window[-1].pulse.frame_at == at(-30)


def test_entry_is_stamped_at_the_second_of_the_tick():
    decider = make_decider()
    run(decider, [baseline(0), *ticks(-35, -30)])
    # the decider records the frame time of the event that opened the mode (ModeState.entered_at)
    assert decider._mode.entered_at == at(-30)


def test_later_ticks_open_nothing_more():
    decider = make_decider()
    actions = run(decider, [baseline(0), *ticks(-35, 10)])
    assert actions == [EnterMode(COUNTDOWN)]


def test_a_tick_after_the_net_opens_until_climb_after_s():
    assert run(make_decider(), [baseline(0), tick(5)]) == [EnterMode(COUNTDOWN)]
    assert run(make_decider(), [baseline(0), tick(119)]) == [EnterMode(COUNTDOWN)]
    late = make_decider()
    assert run(late, [baseline(0), tick(120)]) == []
    assert late.mode == PRE_LAUNCH


def countdown_exit(window, mode, params):
    """Stand-in for the U15 exit: back to PRE_LAUNCH when now - net >= climb_after_s."""
    now, net = now_of(window), latest_net(window)
    if now is not None and net is not None and (now - net).total_seconds() >= params.climb_after_s:
        return [EnterMode(PRE_LAUNCH)]
    return []


def test_the_two_trees_do_not_loop_and_a_later_net_opens_again():
    registry = TreeRegistry()
    register(registry)
    registry.register("countdown", countdown_exit)
    registry.register("hold", idle)
    decider = Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=KEEP_LATEST)
    actions = run(decider, [baseline(0), *ticks(-31, 180)])
    assert actions == [EnterMode(COUNTDOWN), EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH
    assert run(decider, [net_move(0, 400, 181), tick(182)]) == []
    assert run(decider, ticks(183, 369)) == []
    assert run(decider, [tick(370)]) == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


def test_the_opening_is_a_number_of_the_params():
    registry = TreeRegistry()
    register(registry)
    registry.register("countdown", idle)
    registry.register("hold", idle)
    decider = Decider(
        ModeTable(DEFAULT_ROWS, registry),
        registry,
        EngineParams(countdown_opens_s=45.0),
        keep_latest=KEEP_LATEST,
    )
    assert run(decider, [baseline(0), tick(-46)]) == []
    assert run(decider, [tick(-45)]) == [EnterMode(COUNTDOWN)]


# -- Done when: a record pulse that moves the NET moves the opening ---------------------------


def test_a_net_moved_later_moves_the_opening_later():
    decider = make_decider()
    rows = [baseline(0), tick(-50), net_move(0, 60, -45), tick(-31), tick(-30), tick(29)]
    assert run(decider, rows) == []
    assert run(decider, [tick(30)]) == [EnterMode(COUNTDOWN)]


def test_a_net_moved_earlier_moves_the_opening_earlier():
    decider = make_decider()
    rows = [baseline(0), tick(-90), net_move(0, -40, -80), tick(-71)]
    assert run(decider, rows) == []
    assert run(decider, [tick(-70)]) == [EnterMode(COUNTDOWN)]


def test_a_net_moved_far_away_just_before_the_opening_stops_it():
    decider = make_decider()
    assert run(decider, [baseline(0), tick(-31), net_move(0, 250, -31), tick(-30)]) == []
    assert decider.mode == PRE_LAUNCH


def test_a_net_pulse_that_arrives_late_still_counts_in_frame_order():
    decider = make_decider()
    # the move has a frame time (-55) before the newest tick (-50) but arrives after it
    assert run(decider, [baseline(0), tick(-60), tick(-50), net_move(0, 200, -55)]) == []


def test_the_net_pulse_is_kept_past_the_late_limit():
    decider = make_decider()
    # the NET pulse is 70 s older than the tick that opens: far past the 30 s late limit
    assert run(decider, [baseline(0), *ticks(-100, -30)]) == [EnterMode(COUNTDOWN)]
    # the record pulses only on a change, so without keep_latest the NET is gone and nothing opens
    bare = make_decider(keep_latest=())
    assert run(bare, [baseline(0), *ticks(-100, -30)]) == []
    assert bare.mode == PRE_LAUNCH


def test_a_net_move_is_kept_past_the_late_limit_too():
    decider = make_decider()
    rows = [baseline(0), net_move(0, 200, -100), *ticks(-99, 169)]
    assert run(decider, rows) == []
    assert run(decider, [tick(170)]) == [EnterMode(COUNTDOWN)]


# -- no signal, no opening ---------------------------------------------------------------------


def test_no_record_pulse_gives_no_opening():
    assert run(make_decider(), ticks(-40, 100)) == []


def test_no_tick_gives_no_opening():
    decider = make_decider()
    assert run(decider, [baseline(0), look_yes(-10), net_move(0, -5, -9)]) == []


def test_now_is_the_newest_tick_and_no_other_pulse():
    decider = make_decider()
    assert run(decider, [baseline(0), tick(-31), look_yes(-29)]) == []
    assert run(decider, [tick(-30)]) == [EnterMode(COUNTDOWN)]


def test_a_net_that_cannot_be_read_gives_no_opening():
    bad = pulse("record", "record.net", {"old": "x", "new": "not a time"}, at(-40))
    naive = pulse("record", "record.net", {"old": "x", "new": "2026-12-20T14:00:00"}, at(-40))
    missing = pulse("record", "record.net", {"old": "x"}, at(-40))
    for broken in (bad, naive, missing):
        assert run(make_decider(), [baseline(0), broken, tick(-30)]) == []


# -- Done when: a sequence that looks like a climb gives no call ------------------------------


def test_a_climb_in_pre_launch_gives_no_call():
    decider = make_decider()
    rows = [baseline(0, -300)]
    for sec in range(-300, -60):
        rows += [tick(sec), look_yes(sec)]
    actions = run(decider, rows)
    assert actions == []
    assert decider.calls == ()
    assert decider.mode == PRE_LAUNCH


def test_a_climb_as_the_mode_opens_gives_no_call_from_this_tree():
    decider = make_decider()
    rows = [baseline(0), look_yes(-31), look_yes(-30), tick(-30), look_yes(-29), tick(-29)]
    actions = run(decider, rows)
    assert actions == [EnterMode(COUNTDOWN)]
    assert not any(isinstance(a, Call) for a in actions)


def test_the_bare_tree_returns_no_call_on_any_window():
    window = tuple(script(baseline(0), *[look_yes(s) for s in range(-5, 5)], tick(0)))
    mode = make_decider()._mode
    assert not any(isinstance(a, Call) for a in time_rule(window, mode, PARAMS))


# -- the table, the registry and the join -------------------------------------------------------


def test_the_tree_name_is_the_one_the_mode_table_uses():
    row = next(r for r in DEFAULT_ROWS if r.name == PRE_LAUNCH)
    assert row.tree == TREE_NAME


def test_register_puts_the_tree_in_the_registry_once():
    registry = TreeRegistry()
    register(registry)
    assert TREE_NAME in registry
    assert registry.names() == (TREE_NAME,)


def test_keep_latest_names_the_pulse_kinds_that_carry_a_net_or_a_status():
    # The status is read for the late look (Tasks#2022); the record pulses it only on a change.
    assert set(KEEP_LATEST) == {"record.baseline", "record.net", "record.status"}


def test_a_rule_that_runs_first_and_moves_the_mode_ends_the_run():
    def hold_rule(window, mode, params):
        return [EnterMode(HOLD)] if any(e.pulse.kind == "hold" for e in window) else []

    decider = make_decider(rules=[hold_rule])
    rows = [baseline(0), pulse("clock", "hold", {}, at(-30)), tick(-30)]
    assert run(decider, rows) == [EnterMode(HOLD)]
    assert decider.mode == HOLD


def test_a_rule_that_does_not_move_lets_the_time_rule_run():
    def quiet(window, mode, params):
        return []

    decider = make_decider(rules=[quiet])
    assert run(decider, [baseline(0), tick(-30)]) == [EnterMode(COUNTDOWN)]


def test_compose_keeps_the_calls_of_a_rule_that_does_not_move_the_mode():
    def note(window, mode, params):
        return [Call("note", at(0), ("x",))]

    tree = compose(note, time_rule)
    window = tuple(script(baseline(0), tick(-30)))
    actions = tree(window, make_decider()._mode, PARAMS)
    assert actions == [Call("note", at(0), ("x",)), EnterMode(COUNTDOWN)]


def test_helpers_read_the_newest_pulse():
    window = tuple(script(baseline(0), net_move(0, 90, -50), tick(-60), tick(-55)))
    assert now_of(window) == at(-55)
    assert latest_net(window) == at(90)
    assert now_of(()) is None
    assert latest_net(()) is None


def test_the_tree_does_not_change_the_window():
    window = tuple(script(baseline(0), *ticks(-35, -30)))
    before = repr(window)
    time_rule(window, make_decider()._mode, PARAMS)
    assert repr(window) == before


def test_the_module_imports_no_django_clock_thread_or_log():
    tree = ast.parse(Path(prelaunch_module.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert not names & {"django", "time", "threading", "logging", "random", "sqlite3"}
    assert not any(
        isinstance(n, ast.Attribute) and n.attr in {"now", "utcnow", "today"}
        for n in ast.walk(tree)
    )


def test_the_trees_package_init_is_empty():
    init = Path(prelaunch_module.__file__).with_name("__init__.py")
    assert init.stat().st_size == 0
