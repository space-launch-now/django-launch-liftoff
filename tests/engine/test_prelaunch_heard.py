"""A heard countdown in ``PRE_LAUNCH`` (build plan U21, D13, D19).

Each test runs a real ``Decider`` with ``DEFAULT_ROWS`` and the real ``PRE_LAUNCH`` and
``COUNTDOWN`` trees. Fixtures are hand-written; shape only. No model call, no network call.
"""

from __future__ import annotations

from launch_liftoff.engine.actions import EndWatch, EnterMode
from launch_liftoff.engine.decider import Decider, ModeState
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS, HOLD, PRE_LAUNCH
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees import countdown, prelaunch
from launch_liftoff.engine.trees.prelaunch import KEEP_LATEST, heard_countdown_rule
from launch_liftoff.timeutil import iso
from tests.engine.builders import pulse, script
from tests.helpers import at

PARAMS = EngineParams()


def idle(window, mode, params):
    return []


def make_decider(rules=()):
    registry = TreeRegistry()
    prelaunch.register(registry, rules)
    countdown.register(registry)
    registry.register("hold", idle)
    return Decider(ModeTable(DEFAULT_ROWS, registry), registry, PARAMS, keep_latest=KEEP_LATEST)


def tick(sec):
    return pulse("tick", "tick", {"second": int(sec)}, at(sec))


def baseline(net_sec, frame_sec=-300, status="Go"):
    value = {"status": status, "net": iso(at(net_sec)), "open": True}
    return pulse("record", "record.baseline", value, at(frame_sec))


def heard(sec, witness="speech", kind="countdown"):
    value = {"numbers": [10, 9, 8], "quote": "ten nine eight"}
    return pulse(witness, kind, value, at(sec))


def run(decider, rows):
    actions = []
    for event in script(*rows):
        actions.extend(decider.feed(event))
    return actions


def test_a_heard_countdown_opens_countdown_before_the_time_rule():
    decider = make_decider()
    # The NET is 45 s away: the time rule (30 s) would not open yet.
    actions = run(decider, [baseline(0), tick(-45)])
    assert actions == [] and decider.mode == PRE_LAUNCH
    actions = run(decider, [heard(-44)])
    assert actions == [EnterMode(COUNTDOWN)]
    assert decider.mode == COUNTDOWN


def test_with_no_countdown_heard_the_time_rule_still_opens_at_30_s():
    decider = make_decider()
    assert run(decider, [baseline(0), tick(-31)]) == []
    assert run(decider, [tick(-30)]) == [EnterMode(COUNTDOWN)]


def test_the_heard_countdown_opens_once_and_the_time_rule_adds_nothing():
    decider = make_decider()
    actions = run(decider, [baseline(0), tick(-45), heard(-44), tick(-30), tick(-29)])
    assert actions == [EnterMode(COUNTDOWN)]


def test_only_a_speech_countdown_pulse_counts():
    decider = make_decider()
    rows = [
        baseline(0),
        tick(-45),
        heard(-44, witness="text"),  # another witness
        heard(-43, kind="read"),  # another kind of speech pulse
        heard(-42, kind="audio_error"),
    ]
    assert run(decider, rows) == []
    assert decider.mode == PRE_LAUNCH


def test_a_countdown_heard_with_no_record_pulse_still_opens():
    decider = make_decider()
    assert run(decider, [tick(-45), heard(-44)]) == [EnterMode(COUNTDOWN)]


def test_a_countdown_heard_before_the_entry_into_prelaunch_does_not_reopen():
    window = script(baseline(0), tick(-20), heard(-25))
    # The watch came back to PRE_LAUNCH at -22 s (a P15 exit): the count at -25 s is old.
    assert heard_countdown_rule(tuple(window), ModeState(PRE_LAUNCH, at(-22)), PARAMS) == []
    assert heard_countdown_rule(tuple(window), ModeState(PRE_LAUNCH, at(-26)), PARAMS) == [
        EnterMode(COUNTDOWN)
    ]
    assert heard_countdown_rule(tuple(window), ModeState(PRE_LAUNCH, None), PARAMS) == [
        EnterMode(COUNTDOWN)
    ]


def test_a_countdown_heard_past_the_climb_span_opens_only_with_status_go():
    # Tasks#2022: past NET + 120 s with status Go the watch is in the late state, and a heard
    # count opens COUNTDOWN, whose two minutes then count from the entry (no loop). With any other
    # status it opens nothing, as before.
    decider = make_decider()
    assert run(decider, [baseline(0), tick(120), heard(121)]) == [EnterMode(COUNTDOWN)]
    assert run(decider, [tick(122), tick(240)]) == []
    assert decider.mode == COUNTDOWN  # the entry was at 121: it closes at 241
    assert run(decider, [tick(241)]) == [EnterMode(PRE_LAUNCH)]
    held = make_decider()
    rows = [baseline(0, status="In Flight"), tick(120), heard(121)]
    assert run(held, rows) == []
    assert held.mode == PRE_LAUNCH
    other = make_decider()
    assert run(other, [baseline(0), tick(119), heard(119.5)]) == [EnterMode(COUNTDOWN)]


def pre_launch_tree(rules=()):
    registry = TreeRegistry()
    prelaunch.register(registry, rules)
    return registry.get(prelaunch.TREE_NAME)


def test_a_hold_rule_wins_over_a_heard_countdown():
    def hold_rule(window, mode, params):
        return [EnterMode(HOLD)] if any(e.pulse.kind == "stopped" for e in window) else []

    window = tuple(
        script(baseline(0), tick(-45), heard(-44), pulse("clock", "stopped", {}, at(-43)))
    )
    tree = pre_launch_tree([hold_rule])
    assert tree(window, ModeState(PRE_LAUNCH), PARAMS) == [EnterMode(HOLD)]


def test_a_net_move_that_ends_the_watch_wins_over_a_heard_countdown():
    far = pulse(
        "record",
        "record.net",
        {"old": iso(at(0)), "new": iso(at(600)), "delta_s": 600.0},
        at(-43),
    )
    window = tuple(script(baseline(0), tick(-45), heard(-44), far))
    assert pre_launch_tree()(window, ModeState(PRE_LAUNCH), PARAMS) == [EndWatch("net_moved")]
