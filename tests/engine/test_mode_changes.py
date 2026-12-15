"""The mode changes of a watch are kept for the notice and the event log (Tasks#1974).

A hold run: ``PRE_LAUNCH -> COUNTDOWN`` (the clock nears the NET), ``COUNTDOWN -> HOLD`` (the
launch record says Hold), ``HOLD -> COUNTDOWN`` (a slow look says the count is on). The witnesses
are scripted, the trees are the real ones.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import pytest

from launch_liftoff import mode_changes
from launch_liftoff.engine import hook
from launch_liftoff.engine.eventlog import read_events, replay_calls
from launch_liftoff.engine.persist import stored_events
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.engine.runner import Witnesses, engine_parts
from launch_liftoff.engine.witness import Witness
from launch_liftoff.models import LiftoffDetection, LiftoffEvent, LiftoffWitnessEvent
from launch_liftoff.notify import detection_notification, event_notification
from tests.engine.test_runner import Harness, sec

pytestmark = pytest.mark.django_db(transaction=True)

HOLD_AT, RESUME_AT = -25, -15


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


class HoldHarness(Harness):
    """The record says Hold from ``HOLD_AT`` on; at ``RESUME_AT`` a slow look says yes."""

    def __init__(self, start_s=-60, **kw):
        def spec_over(spec, now):
            return replace(spec, status="Hold") if now >= sec(HOLD_AT) else spec

        super().__init__(start_s, spec_over=spec_over, **kw)
        self.resumed = False
        self.emit = None

    def witnesses(self, ctx):
        base = super().witnesses(ctx)
        harness = self

        class Slow(Witness):
            name = "look_slow"

            def run(self, emit, stop):
                harness.emit = emit
                stop.wait(5.0)

        return Witnesses({**base.factories, "look_slow": Slow})

    def sleep(self, seconds):
        super().sleep(seconds)
        if self.emit is not None and not self.resumed and self.now >= sec(RESUME_AT):
            self.resumed = True
            self.emit(
                Pulse(
                    "look",
                    "look",
                    {"yes": True, "confidence": 0.9, "why": "", "slow": True},
                    sec(RESUME_AT),
                    sec(RESUME_AT),
                )
            )


def moves(changes):
    return [(c["from"], c["to"], c["by"]) for c in changes]


EXPECTED = [
    ("PRE_LAUNCH", "COUNTDOWN", "tick/tick"),
    ("COUNTDOWN", "HOLD", "record/record.status"),
    ("HOLD", "COUNTDOWN", "look/look"),
]


def test_a_hold_watch_keeps_each_mode_change_in_order_on_the_row(live):
    harness = HoldHarness(stop_after=60)
    harness.run()

    saved = harness.row().progress["extra"]["engine"]["mode_changes"]
    assert moves(saved) == EXPECTED
    assert [c["cause"] for c in saved][1] == "launch record status changed"
    assert saved[1]["at"] == sec(HOLD_AT).isoformat()
    assert saved[2]["at"] == sec(RESUME_AT).isoformat()


def test_each_mode_change_is_one_stored_event_in_seq_order(live):
    harness = HoldHarness(stop_after=60)
    harness.run()

    rows = list(
        LiftoffWitnessEvent.objects.filter(
            detection=harness.row(), witness="engine", kind="mode"
        ).order_by("seq")
    )
    assert [(r.value["from"], r.value["to"], r.value["by"]) for r in rows] == EXPECTED
    assert [r.frame_at for r in rows] == [datetime.fromisoformat(r.value["at"]) for r in rows]
    assert len({r.seq for r in rows}) == 3  # each one has its own number


def test_the_hold_notice_names_the_move_into_hold(live):
    harness = HoldHarness(stop_after=60)
    harness.run()

    hold = next(n for n in harness.sent if n.kind == "hold")
    assert hold.mode_changes[-1].endswith("COUNTDOWN -> HOLD (launch record status changed)")
    assert len(hold.mode_changes) == 2
    event = LiftoffEvent.objects.get(detection=harness.row(), kind="hold")
    # A retry reads the row as it is now: it shows the later move out of the hold as well.
    assert event_notification(event).mode_changes[:2] == hold.mode_changes
    assert len(event_notification(event).mode_changes) == 3


def test_the_final_notice_carries_the_list(live):
    harness = HoldHarness(stop_after=60)
    harness.run()
    row = harness.row()

    note = detection_notification(row, "no_result")

    assert len(note.mode_changes) == 3
    assert note.mode_changes[0].endswith("PRE_LAUNCH -> COUNTDOWN (tick tick)")


def test_a_replay_with_no_stored_events_still_carries_the_list(live):
    harness = HoldHarness(stop_after=60)
    harness.run(store_events=False, replay=True)

    assert LiftoffWitnessEvent.objects.count() == 0
    saved = harness.row().progress["extra"]["engine"]["mode_changes"]
    assert moves(saved) == EXPECTED
    hold = next(n for n in harness.sent if n.kind == "hold")
    assert len(hold.mode_changes) == 2 and hold.replay is True


def test_the_event_file_holds_the_same_events_and_replay_skips_them(live, tmp_path):
    path = tmp_path / "events.jsonl"
    harness = HoldHarness(stop_after=60)
    harness.run(event_path=path)

    events = read_events(path).events
    kept = [e for e in events if e.pulse.witness == "engine"]
    assert [(e.pulse.value["from"], e.pulse.value["to"]) for e in kept] == [
        (a, b) for a, b, _ in EXPECTED
    ]
    assert stored_events(harness.row().pk) == events  # table and file: the same, field for field
    # The decider never reads them: the calls of a replay are the same with or without them.
    with_them = [c.kind for _, c in replay_calls(events, engine_parts().decider())]
    without = [
        c.kind
        for _, c in replay_calls(
            [e for e in events if e.pulse.witness != "engine"], engine_parts().decider()
        )
    ]
    assert with_them == without == ["hold"]


def test_a_resume_keeps_the_list_and_adds_no_false_change(live, tmp_path):
    first = HoldHarness(stop_after=40)  # stops in the middle: after the hold, before the resume
    first.run(event_path=tmp_path / "a.jsonl")
    row = first.row()
    assert row.state == "watching"
    before = row.progress["extra"]["engine"]["mode_changes"]
    assert moves(before) == EXPECTED[:2]
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = HoldHarness(start_s=HOLD_AT + 1, stop_after=3)
    second.run(event_path=tmp_path / "a.jsonl")

    after = second.row().progress["extra"]["engine"]["mode_changes"]
    assert after == before  # nothing lost, nothing added by the restart itself


def test_a_resume_goes_on_with_the_saved_list(live, tmp_path):
    first = HoldHarness(stop_after=40)
    first.run(event_path=tmp_path / "a.jsonl")
    LiftoffDetection.objects.update(lease_until=None)

    second = HoldHarness(start_s=HOLD_AT + 1, stop_after=60)
    second.run(event_path=tmp_path / "a.jsonl")

    assert moves(second.row().progress["extra"]["engine"]["mode_changes"]) == EXPECTED


def test_the_list_keeps_only_the_newest_changes():
    changes: list[dict[str, str]] = []
    for number in range(mode_changes.MODE_CHANGES_KEEP + 5):
        change = mode_changes.make_change("2026-12-14T10:00:00+00:00", "A", f"B{number}", "w", "k")
        mode_changes.append_change(changes, change)

    assert len(changes) == mode_changes.MODE_CHANGES_KEEP
    assert (
        changes[0]["to"] == "B5" and changes[-1]["to"] == f"B{mode_changes.MODE_CHANGES_KEEP + 4}"
    )


def test_a_saved_list_that_is_damaged_is_cleaned_not_trusted():
    good = mode_changes.make_change("2026-12-14T10:00:00+00:00", "A", "B", "w", "k")

    assert mode_changes.saved_changes([good, {"from": 1}, "text", None]) == [good]
    assert mode_changes.saved_changes("text") == [] and mode_changes.saved_changes(None) == []
    too_many = [good] * (mode_changes.MODE_CHANGES_KEEP + 3)
    assert len(mode_changes.saved_changes(too_many)) == mode_changes.MODE_CHANGES_KEEP


def test_the_lines_read_in_time_and_causes_in_plain_words():
    net = mode_changes.make_change(
        "2026-12-14T10:05:09+00:00", "COUNTDOWN", "ENDED", "record", "record.net"
    )

    assert mode_changes.format_change(net) == "10:05:09 COUNTDOWN -> ENDED (NET moved)"
    assert mode_changes.mode_change_lines({"mode_changes": [net]}) == (
        "10:05:09 COUNTDOWN -> ENDED (NET moved)",
    )
    assert mode_changes.mode_change_lines(None) == mode_changes.mode_change_lines({}) == ()
    assert mode_changes.format_change({**net, "at": "not a time"}).startswith("--:--:-- ")


def test_a_row_with_no_list_gives_a_notification_with_none(live):
    row = LiftoffDetection.objects.create(
        launch_key="k", attempt=1, state="done", started_at=sec(0), progress={}
    )

    assert detection_notification(row, "no_result").mode_changes == ()


def test_a_watch_that_never_moves_has_no_list(live):
    harness = Harness(-300, stop_after=3)
    harness.run()

    assert "mode_changes" not in harness.row().progress["extra"]["engine"]
    assert not LiftoffWitnessEvent.objects.filter(witness="engine").exists()


def test_replay_never_feeds_a_mode_change_to_the_decider():
    seen = []

    class Spy:
        def feed(self, event):
            seen.append(event.pulse.witness)
            return []

    change = mode_changes.make_change(sec(0).isoformat(), "A", "B", "tick", "tick")
    events = [
        Event(Pulse("tick", "tick", {"second": 1}, sec(0), sec(0)), 1),
        Event(Pulse("engine", "mode", change, sec(0), sec(0)), 2),
        Event(Pulse("tick", "tick", {"second": 2}, sec(1), sec(1)), 3),
    ]

    assert list(replay_calls(events, Spy())) == []
    assert seen == ["tick", "tick"]
