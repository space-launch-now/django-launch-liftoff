"""A NET move while in ``PRE_LAUNCH`` (build plan U27, D32, P25, P30, guess G28).

Each test runs a real ``Decider`` with ``DEFAULT_ROWS`` and the real ``PRE_LAUNCH`` and
``COUNTDOWN`` trees. Fixtures are hand-written; shape only. No model call, no network call.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

import launch_liftoff.engine.trees.prelaunch as prelaunch_module
from launch_liftoff.engine.actions import EndWatch, EnterMode
from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, ENDED, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import countdown, prelaunch
from launch_liftoff.engine.trees.prelaunch import KEEP_LATEST
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import due_watches
from launch_liftoff.timeutil import iso
from launch_liftoff.types import StreamRef
from tests.engine.builders import pulse, script
from tests.helpers import at
from tests.scenario import NET, Rig, timeline

PARAMS = EngineParams()
TICK = -180  # the tick of the Done-when lines: three minutes before the old NET (second 0)


def idle(window, mode, params):
    return []


def make_decider(params=PARAMS):
    registry = TreeRegistry()
    prelaunch.register(registry)
    countdown.register(registry)
    registry.register("hold", idle)
    return Decider(ModeTable(DEFAULT_ROWS, registry), registry, params, keep_latest=KEEP_LATEST)


def tick(sec):
    return pulse("tick", "tick", {"second": int(sec)}, at(sec))


def baseline(net_sec, frame_sec=-300):
    value = {"status": "Go", "net": iso(at(net_sec)), "open": True}
    return pulse("record", "record.baseline", value, at(frame_sec))


def net_move(old_sec, new_sec, frame_sec):
    value = {
        "old": iso(at(old_sec)),
        "new": iso(at(new_sec)),
        "delta_s": float(new_sec - old_sec),
    }
    return pulse("record", "record.net", value, at(frame_sec))


def run(decider, rows):
    actions = []
    for event in script(*rows):
        actions.extend(decider.feed(event))
    return actions


def at_tick_minus_3_minutes():
    """A decider in PRE_LAUNCH at the tick of NET(old) - 3 minutes."""
    decider = make_decider()
    assert run(decider, [baseline(0), *[tick(s) for s in range(-200, TICK + 1)]]) == []
    assert decider.mode == PRE_LAUNCH
    return decider


# -- Done when: 301 s ends the watch, 300 s and 299 s do not ---------------------------------


def test_a_new_net_301_s_after_the_tick_ends_the_watch_with_net_moved():
    decider = at_tick_minus_3_minutes()
    assert run(decider, [net_move(0, TICK + 301, TICK)]) == [EndWatch("net_moved")]
    assert decider.mode == ENDED
    assert decider.done


@pytest.mark.parametrize("seconds", [300, 299])
def test_a_new_net_300_s_or_less_after_the_tick_keeps_the_watch(seconds):
    decider = at_tick_minus_3_minutes()
    assert run(decider, [net_move(0, TICK + seconds, TICK)]) == []
    assert decider.mode == PRE_LAUNCH
    assert not decider.done


def test_a_move_that_keeps_the_watch_moves_the_opening_with_it():
    decider = at_tick_minus_3_minutes()
    new = TICK + 299  # 119 s from second 0
    assert run(decider, [net_move(0, new, TICK)]) == []
    assert run(decider, [tick(s) for s in range(TICK + 1, new - 30)]) == []
    assert run(decider, [tick(new - 30)]) == [EnterMode(COUNTDOWN)]


def test_the_distance_counts_from_the_tick_and_not_from_the_old_net():
    # G28. Old NET at second 0, tick at -180: the new NET at +400 is 400 s from the old NET
    # but 580 s from the tick: it ends. A new NET at -100 moves 100 s only: it stays.
    assert run(at_tick_minus_3_minutes(), [net_move(0, 400, TICK)]) == [EndWatch("net_moved")]
    far_from_old_near_tick = at_tick_minus_3_minutes()
    assert run(far_from_old_near_tick, [net_move(0, TICK + 250, TICK)]) == []


def test_the_limit_is_a_number_of_the_params():
    decider = make_decider(replace(PARAMS, prelaunch_net_move_end_s=60.0))
    run(decider, [baseline(0), *[tick(s) for s in range(-200, TICK + 1)]])
    assert run(decider, [net_move(0, TICK + 61, TICK)]) == [EndWatch("net_moved")]
    other = make_decider(replace(PARAMS, prelaunch_net_move_end_s=60.0))
    run(other, [baseline(0), *[tick(s) for s in range(-200, TICK + 1)]])
    assert run(other, [net_move(0, TICK + 60, TICK)]) == []


def test_the_default_is_300_seconds():
    assert EngineParams().prelaunch_net_move_end_s == 300.0


# -- Done when: an earlier NET keeps PRE_LAUNCH and the time rule follows ---------------------


def test_a_new_net_earlier_than_the_old_one_10_s_after_the_tick_keeps_pre_launch():
    decider = at_tick_minus_3_minutes()
    actions = run(decider, [net_move(0, TICK + 10, TICK)])
    assert EndWatch("net_moved") not in actions
    # the new NET is already inside 30 s, so the time rule opens COUNTDOWN at once (NET - 30 s
    # is before the tick)
    assert actions == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


def test_a_new_net_earlier_than_the_old_one_opens_countdown_at_the_new_net_minus_30_s():
    decider = at_tick_minus_3_minutes()
    new = -60  # earlier than the old NET (0), 120 s after the tick
    assert run(decider, [net_move(0, new, TICK)]) == []
    assert decider.mode == PRE_LAUNCH
    assert run(decider, [tick(s) for s in range(TICK + 1, new - 30)]) == []
    assert run(decider, [tick(new - 31)]) == []
    assert run(decider, [tick(new - 30)]) == [EnterMode(COUNTDOWN)]
    assert decider.window[-1].pulse.frame_at == at(new - 30)


# -- Done when: COUNTDOWN still follows P15 --------------------------------------------------


def countdown_decider():
    decider = make_decider()
    assert run(decider, [baseline(0), *[tick(s) for s in range(-35, -29)]]) == [
        EnterMode(COUNTDOWN)
    ]
    return decider


def test_a_move_over_300_s_in_countdown_leaves_by_p15_and_ends_in_the_same_feed():
    decider = countdown_decider()
    actions = run(decider, [net_move(0, -30 + 301, -29)])
    assert actions == [EnterMode(PRE_LAUNCH), EndWatch("net_moved")]
    assert decider.mode == ENDED
    assert decider.done


def test_a_move_of_300_s_or_less_in_countdown_leaves_to_pre_launch_and_the_watch_stays():
    decider = countdown_decider()
    assert run(decider, [net_move(0, -30 + 300, -29)]) == [EnterMode(PRE_LAUNCH)]
    assert decider.mode == PRE_LAUNCH
    assert run(decider, [tick(s) for s in range(-29, 200)]) == []
    assert decider.mode == PRE_LAUNCH
    assert not decider.done


def test_a_move_of_100_s_in_countdown_leaves_to_pre_launch_and_the_watch_stays():
    decider = countdown_decider()
    assert run(decider, [net_move(0, -30 + 100, -29)]) == [EnterMode(PRE_LAUNCH)]
    assert run(decider, [tick(-29), tick(-28)]) == []
    assert decider.mode == PRE_LAUNCH


def test_a_move_inside_30_s_in_countdown_changes_nothing():
    decider = make_decider()
    run(decider, [baseline(0), *[tick(s) for s in range(-35, -29)]])
    assert run(decider, [net_move(0, -30 + 30, -30)]) == []
    assert decider.mode == COUNTDOWN


# -- The rule reads only a record move, never a baseline ---------------------------------------


def test_a_baseline_far_from_now_is_not_a_move():
    decider = make_decider()
    assert run(decider, [baseline(1000), tick(0), tick(1)]) == []
    assert decider.mode == PRE_LAUNCH


def test_no_tick_no_decision_and_the_next_tick_decides():
    decider = make_decider()
    assert run(decider, [baseline(0), net_move(0, 600, -200)]) == []
    assert run(decider, [tick(-199)]) == [EndWatch("net_moved")]


def test_an_unreadable_net_ends_nothing():
    decider = at_tick_minus_3_minutes()
    bad = pulse("record", "record.net", {"new": "not a time"}, at(TICK))
    assert run(decider, [bad]) == []
    assert decider.mode == PRE_LAUNCH


def test_a_look_never_ends_the_watch_and_no_call_comes_from_pre_launch():
    decider = at_tick_minus_3_minutes()
    assert run(decider, [pulse("look", "look", {"yes": True}, at(TICK))]) == []


# -- Joining the hold exits (U17) and the order -----------------------------------------------


def test_the_net_end_runs_before_the_time_rule():
    # one move that is both: too far away to open COUNTDOWN is trivially a non-open, so use rule
    # order directly: the net rule is first in the composed tree
    window = tuple(script(baseline(0), tick(TICK), net_move(0, TICK + 400, TICK)))
    from launch_liftoff.engine.decider import ModeState

    actions = prelaunch.compose(prelaunch.net_move_end_rule, prelaunch.time_rule)(
        window, ModeState(PRE_LAUNCH), PARAMS
    )
    assert actions == [EndWatch("net_moved")]


def test_register_still_takes_rules_that_run_before_the_net_end():
    seen = []

    def hold_rule(window, mode, params):
        seen.append(1)
        return [EnterMode(COUNTDOWN)]

    registry = TreeRegistry()
    prelaunch.register(registry, [hold_rule])
    registry.register("countdown", idle)
    registry.register("hold", idle)
    decider = Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=KEEP_LATEST)
    run(decider, [baseline(0), tick(TICK), net_move(0, TICK + 400, TICK)])
    assert seen
    assert decider.mode == COUNTDOWN  # the first rule that moves the mode wins


# -- Done when: after net_moved, due_watches allows a new watch at once ----------------------

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")


@pytest.mark.django_db
def test_after_net_moved_due_watches_allows_a_new_watch_for_a_go_status(liftoff_settings):
    LiftoffDetection.objects.create(
        launch_key="launch-1",
        attempt=1,
        state="done",
        outcome="net_moved",
        started_at=NET - timedelta(hours=1),
        ended_at=NET - timedelta(minutes=1),
    )
    moved = Rig(timeline()).spec(
        streams=(YT,), status="Go for Launch", net=NET + timedelta(minutes=4)
    )
    now = moved.net - timedelta(minutes=4, seconds=-1)  # 3 min 59 s before the new NET
    assert due_watches([moved], now, engine="modes") == [moved]


# -- Purity -----------------------------------------------------------------------------------


def test_the_module_imports_no_django_and_no_clock():
    tree = ast.parse(Path(prelaunch_module.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert "django" not in names
    assert not {"time", "threading", "logging"} & names
