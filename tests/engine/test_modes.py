from dataclasses import replace
from datetime import timedelta

import pytest

from launch_liftoff.engine.actions import Call, EndWatch, EnterMode
from launch_liftoff.engine.modes import (
    COUNTDOWN,
    DEFAULT_ROWS,
    ENDED,
    HOLD,
    LIFTOFF_CONFIRMED,
    PRE_LAUNCH,
    SCRUBBED,
    ModeError,
    ModeExit,
    ModeRow,
)
from launch_liftoff.engine.table import ModeSwitcher, ModeTable, TreeRegistry
from tests.engine.builders import BASE

TREES = ("pre_launch", "countdown", "hold")


class FakeGroup:
    """Stands in for the thread group of unit U6: it only records the two calls."""

    def __init__(self):
        self.running: set[str] = set()
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def start(self, names):
        self.calls.append(("start", tuple(names)))
        assert not self.running & set(names), "a running witness was started again"
        self.running |= set(names)

    def stop(self, names):
        self.calls.append(("stop", tuple(names)))
        assert set(names) <= self.running, "a witness that does not run was stopped"
        self.running -= set(names)


def make_table(rows=DEFAULT_ROWS, trees=TREES, **kwargs) -> ModeTable:
    return ModeTable(rows, trees=set(trees), **kwargs)


def make_switcher() -> tuple[ModeSwitcher, FakeGroup]:
    group = FakeGroup()
    return ModeSwitcher(make_table(), group), group


# --- the six rows -----------------------------------------------------------------------


def test_six_names_are_spelled_as_in_d11_and_d24():
    assert [row.name for row in DEFAULT_ROWS] == [
        "PRE_LAUNCH",
        "COUNTDOWN",
        "HOLD",
        "LIFTOFF_CONFIRMED",
        "SCRUBBED",
        "ENDED",
    ]
    assert (PRE_LAUNCH, COUNTDOWN, HOLD) == ("PRE_LAUNCH", "COUNTDOWN", "HOLD")
    assert (LIFTOFF_CONFIRMED, SCRUBBED, ENDED) == ("LIFTOFF_CONFIRMED", "SCRUBBED", "ENDED")


def test_witnesses_by_mode():
    table = make_table()
    assert table.row(PRE_LAUNCH).witnesses == ("stream_live", "speech", "clock")
    assert table.row(COUNTDOWN).witnesses == ("look", "light", "motion", "clock", "speech")
    # Tasks#1862: the live check also runs in HOLD (the broadcast that ends is a second signal).
    assert table.row(HOLD).witnesses == ("look_slow", "clock", "speech", "text", "stream_live")
    for name in (LIFTOFF_CONFIRMED, SCRUBBED, ENDED):
        assert table.row(name).witnesses == ()


def test_exits_follow_the_map_of_the_design():
    table = make_table()
    targets = {row.name: {exit.to for exit in row.exits} for row in table.rows}
    assert targets == {
        PRE_LAUNCH: {COUNTDOWN, HOLD, ENDED},
        COUNTDOWN: {PRE_LAUNCH, HOLD, LIFTOFF_CONFIRMED, ENDED},
        # Tasks#1862: a liftoff is called from HOLD while a scrub is not confirmed.
        HOLD: {COUNTDOWN, SCRUBBED, LIFTOFF_CONFIRMED, ENDED},
        LIFTOFF_CONFIRMED: set(),
        SCRUBBED: set(),
        ENDED: set(),
    }
    # P34: no liftoff call in PRE_LAUNCH; D18: a scrub only from HOLD.
    assert not table.allows(PRE_LAUNCH, LIFTOFF_CONFIRMED)
    assert not table.allows(COUNTDOWN, SCRUBBED)


def test_every_exit_names_its_design_tag():
    for row in DEFAULT_ROWS:
        for exit in row.exits:
            assert exit.design, f"{row.name} -> {exit.to} has no design tag"


def test_final_modes_have_no_exits_and_no_tree():
    table = make_table()
    for name in (LIFTOFF_CONFIRMED, SCRUBBED, ENDED):
        row = table.row(name)
        assert row.final
        assert row.exits == ()
        assert row.tree is None
    for name in (PRE_LAUNCH, COUNTDOWN, HOLD):
        assert not table.row(name).final
        assert table.row(name).tree in TREES


def test_a_final_row_with_an_exit_is_refused():
    with pytest.raises(ModeError, match="final"):
        ModeRow("DONE", (), None, (ModeExit(ENDED, ("D24",)),), final=True)


def test_a_row_that_is_not_final_needs_a_tree():
    with pytest.raises(ModeError, match="tree"):
        ModeRow("X", ("clock",), None, (), final=False)


def test_row_rejects_bad_fields():
    with pytest.raises(ValueError):
        ModeRow("", (), None, (), final=True)
    with pytest.raises(ModeError, match="twice"):
        ModeRow("X", ("clock", "clock"), "t", (), final=False)
    with pytest.raises(ValueError):
        ModeRow("X", ("",), "t", (), final=False)
    with pytest.raises(ModeError, match="itself"):
        ModeRow("X", (), "t", (ModeExit("X", ("D1",)),), final=False)


def test_row_keeps_tuples_even_when_given_lists():
    row = ModeRow("X", ["a", "b"], "t", [ModeExit(ENDED, ["P30"])], final=False)
    assert row.witnesses == ("a", "b")
    assert row.exits[0].design == ("P30",)


# --- load checks ------------------------------------------------------------------------


def test_a_row_with_an_unknown_tree_name_fails_at_load():
    rows = (*DEFAULT_ROWS[:2], replace(DEFAULT_ROWS[2], tree="nope"), *DEFAULT_ROWS[3:])
    with pytest.raises(ModeError, match="nope"):
        make_table(rows)


def test_a_missing_tree_registration_fails_at_load():
    with pytest.raises(ModeError, match="countdown"):
        make_table(trees=("pre_launch", "hold"))


def test_an_exit_to_an_unknown_mode_fails_at_load():
    bad = replace(DEFAULT_ROWS[0], exits=(ModeExit("NOWHERE", ("D13",)),))
    with pytest.raises(ModeError, match="NOWHERE"):
        make_table((bad, *DEFAULT_ROWS[1:]))


def test_a_repeated_row_name_fails_at_load():
    with pytest.raises(ModeError, match="twice"):
        make_table((*DEFAULT_ROWS, DEFAULT_ROWS[0]))


def test_unknown_start_mode_fails_at_load():
    with pytest.raises(ModeError, match="start"):
        make_table(start="NOWHERE")


def test_a_final_start_mode_fails_at_load():
    with pytest.raises(ModeError, match="start"):
        make_table(start=ENDED)


def test_unknown_row_lookup_raises_mode_error():
    with pytest.raises(ModeError):
        make_table().row("NOWHERE")


def test_table_does_not_import_the_trees():
    import ast
    from pathlib import Path

    import launch_liftoff.engine as engine

    for name in ("modes.py", "table.py", "actions.py"):
        tree = ast.parse((Path(engine.__file__).parent / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module or ""]
            else:
                continue
            assert not any("trees" in module for module in imported), (name, imported)


# --- a seventh row ----------------------------------------------------------------------


def test_a_seventh_row_loads_from_data_alone():
    in_flight = ModeRow(
        "IN_FLIGHT",
        ("clock",),
        "hold",
        (ModeExit(ENDED, ("P30",)),),
        final=False,
    )
    table = make_table((*DEFAULT_ROWS, in_flight))
    assert len(table.rows) == 7
    assert table.row("IN_FLIGHT") is in_flight


def test_in_flight_can_follow_liftoff_with_data_changes_only():
    # P12 / D12: LIFTOFF_CONFIRMED stops being final; IN_FLIGHT is one new row.
    liftoff = next(row for row in DEFAULT_ROWS if row.name == LIFTOFF_CONFIRMED)
    open_liftoff = replace(
        liftoff,
        witnesses=("clock",),
        tree="hold",
        exits=(ModeExit("IN_FLIGHT", ("D12",)),),
        final=False,
    )
    in_flight = ModeRow("IN_FLIGHT", ("clock",), "hold", (ModeExit(ENDED, ("P30",)),), final=False)
    rows = tuple(open_liftoff if row.name == LIFTOFF_CONFIRMED else row for row in DEFAULT_ROWS)
    group = FakeGroup()
    switcher = ModeSwitcher(make_table((*rows, in_flight)), group)
    switcher.enter(PRE_LAUNCH)
    switcher.enter(COUNTDOWN)
    switcher.enter(LIFTOFF_CONFIRMED)
    assert group.running == {"clock"}
    switcher.enter("IN_FLIGHT")
    assert switcher.current == "IN_FLIGHT"
    assert group.running == {"clock"}
    switcher.enter(ENDED)
    assert group.running == set()


# --- the tree registry ------------------------------------------------------------------


def test_trees_register_by_name():
    registry = TreeRegistry()
    marker = object()
    assert "countdown" not in registry
    registry.register("countdown", marker)
    assert "countdown" in registry
    assert registry.get("countdown") is marker
    assert registry.names() == ("countdown",)


def test_registry_works_as_a_decorator_and_refuses_a_repeat():
    registry = TreeRegistry()

    @registry.register("hold")
    def hold_tree(window, mode):
        return []

    assert registry.get("hold") is hold_tree
    with pytest.raises(ModeError, match="twice"):
        registry.register("hold", hold_tree)
    with pytest.raises(ModeError):
        registry.get("missing")
    with pytest.raises(ValueError):
        registry.register("", hold_tree)


def test_table_loads_against_a_registry():
    registry = TreeRegistry()
    for name in TREES:
        registry.register(name, object())
    assert ModeTable(DEFAULT_ROWS, trees=registry).row(HOLD).tree == "hold"


# --- mode switching ---------------------------------------------------------------------


def test_entering_a_mode_starts_exactly_its_witnesses():
    switcher, group = make_switcher()
    switcher.enter(PRE_LAUNCH)
    assert group.running == {"stream_live", "speech", "clock"}
    assert switcher.running == frozenset(group.running)
    assert switcher.current == PRE_LAUNCH


def test_entering_a_mode_stops_the_others_and_keeps_the_shared_ones():
    switcher, group = make_switcher()
    switcher.enter(PRE_LAUNCH)
    group.calls.clear()
    switcher.enter(COUNTDOWN)
    assert group.running == {"look", "light", "motion", "clock", "speech"}
    # clock and speech run in both modes: they are neither stopped nor started again.
    assert group.calls == [
        ("stop", ("stream_live",)),
        ("start", ("look", "light", "motion")),
    ]
    switcher.enter(HOLD)
    assert group.running == {"look_slow", "clock", "speech", "text", "stream_live"}
    switcher.enter(COUNTDOWN)
    assert group.running == {"look", "light", "motion", "clock", "speech"}


def test_a_final_mode_stops_every_witness_and_cannot_be_left():
    switcher, group = make_switcher()
    switcher.enter(PRE_LAUNCH)
    switcher.enter(COUNTDOWN)
    switcher.enter(LIFTOFF_CONFIRMED)
    assert group.running == set()
    assert switcher.running == frozenset()
    calls = list(group.calls)
    for target in (PRE_LAUNCH, COUNTDOWN, HOLD, ENDED, LIFTOFF_CONFIRMED):
        with pytest.raises(ModeError):
            switcher.enter(target)
    assert switcher.current == LIFTOFF_CONFIRMED
    assert group.calls == calls


def test_a_move_that_is_not_an_exit_is_refused_and_changes_nothing():
    switcher, group = make_switcher()
    switcher.enter(PRE_LAUNCH)
    calls = list(group.calls)
    with pytest.raises(ModeError, match="LIFTOFF_CONFIRMED"):
        switcher.enter(LIFTOFF_CONFIRMED)
    with pytest.raises(ModeError):
        switcher.enter("NOWHERE")
    assert switcher.current == PRE_LAUNCH
    assert group.running == {"stream_live", "speech", "clock"}
    assert group.calls == calls


def test_the_first_entry_must_be_the_start_mode():
    switcher, group = make_switcher()
    assert switcher.current is None
    with pytest.raises(ModeError, match="start"):
        switcher.enter(COUNTDOWN)
    assert group.calls == []
    switcher.enter(PRE_LAUNCH)
    assert switcher.current == PRE_LAUNCH


def test_hold_to_scrubbed_and_hold_to_ended():
    for final in (SCRUBBED, ENDED):
        switcher, group = make_switcher()
        for step in (PRE_LAUNCH, COUNTDOWN, HOLD, final):
            switcher.enter(step)
        assert group.running == set()


def test_actions_drive_the_switcher():
    switcher, group = make_switcher()
    switcher.enter(PRE_LAUNCH)
    assert switcher.apply(EnterMode(COUNTDOWN)) == COUNTDOWN
    assert switcher.current == COUNTDOWN
    with pytest.raises(TypeError):  # a call goes to the record, not to the switcher
        switcher.apply(Call("liftoff", BASE, ("look",), {}, False))
    assert switcher.current == COUNTDOWN
    assert switcher.apply(EndWatch("time limit")) == ENDED  # P30
    assert group.running == set()


def test_end_watch_from_hold_ends_in_ended():
    switcher, _ = make_switcher()
    for step in (PRE_LAUNCH, COUNTDOWN, HOLD):
        switcher.enter(step)
    assert switcher.apply(EndWatch("net moved")) == ENDED  # D22, P30


def test_end_watch_is_refused_in_a_final_mode():
    switcher, _ = make_switcher()
    for step in (PRE_LAUNCH, COUNTDOWN, LIFTOFF_CONFIRMED):
        switcher.enter(step)
    with pytest.raises(ModeError):
        switcher.apply(EndWatch("late"))


def test_apply_refuses_what_is_not_an_action():
    switcher, _ = make_switcher()
    with pytest.raises(TypeError):
        switcher.apply("COUNTDOWN")


def test_a_failing_group_leaves_the_state_as_it_ran():
    class Broken(FakeGroup):
        def start(self, names):
            raise RuntimeError("no thread")

    switcher = ModeSwitcher(make_table(), Broken())
    with pytest.raises(RuntimeError):
        switcher.enter(PRE_LAUNCH)
    assert switcher.current is None
    assert switcher.running == frozenset()


# --- actions ----------------------------------------------------------------------------


def test_enter_mode_needs_a_name():
    assert EnterMode(HOLD).mode == HOLD
    with pytest.raises(ValueError):
        EnterMode("")


def test_end_watch_keeps_its_reason():
    assert EndWatch("stream ended").reason == "stream ended"
    with pytest.raises(ValueError):
        EndWatch("")


def test_call_fields_and_defaults():
    call = Call(
        kind="hold",
        at=BASE,
        signals=["clock"],
        detail={"n": [1, 2]},
        from_record=True,
    )
    assert call.kind == "hold"
    assert call.at == BASE
    assert call.signals == ("clock",)
    assert call.detail == {"n": [1, 2]}
    assert call.from_record is True  # P28
    plain = Call("liftoff", BASE, ("look", "look"))
    assert plain.detail == {}
    assert plain.from_record is False


def test_call_time_is_aware_and_kept_in_utc():
    from datetime import datetime, timezone

    naive = datetime(2026, 12, 12, 1, 2, 3)
    with pytest.raises(ValueError):
        Call("liftoff", naive, ())
    plus_two = timezone(timedelta(hours=2))
    call = Call("liftoff", BASE.astimezone(plus_two), ())
    assert call.at == BASE
    assert call.at.utcoffset() == timedelta(0)


def test_call_detail_is_a_copy_and_must_be_json_safe():
    detail = {"k": [1]}
    call = Call("scrub", BASE, ("speech",), detail)
    detail["k"].append(2)
    assert call.detail == {"k": [1]}
    with pytest.raises(ValueError):
        Call("scrub", BASE, (), {"bad": object()})
    with pytest.raises(ValueError):
        Call("", BASE, ())
    with pytest.raises(ValueError):
        Call("scrub", BASE, ("",))
    with pytest.raises(TypeError):
        Call("scrub", BASE, (), "text")
    with pytest.raises(TypeError):
        Call("scrub", BASE, (), from_record=1)
