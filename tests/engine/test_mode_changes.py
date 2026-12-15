"""The mode changes of a watch are kept for the notice and the event log (Tasks#1974).

A hold run: ``PRE_LAUNCH -> COUNTDOWN`` (the clock nears the NET), ``COUNTDOWN -> HOLD`` (the
launch record says Hold), ``HOLD -> COUNTDOWN`` (a slow look says the count is on). The witnesses
are scripted, the trees are the real ones.
"""

from __future__ import annotations

import logging
import threading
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
from tests.engine.test_runner import Harness, looks, sec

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
    def calls(stream):
        return [
            (c.kind, c.at, c.signals, c.from_record, c.detail)
            for _, c in replay_calls(stream, engine_parts().decider())
        ]

    with_them = calls(events)
    without = calls([e for e in events if e.pulse.witness != "engine"])
    assert [c[0] for c in with_them] == ["hold"]
    assert with_them == without  # kinds, times, signals and detail, field for field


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


def test_a_move_with_the_same_from_and_to_as_the_last_one_is_a_repeat():
    first = mode_changes.make_change("2026-12-14T10:00:00+00:00", "A", "B", "w", "k")
    later = mode_changes.make_change("2026-12-14T10:00:01+00:00", "A", "B", "w", "k")
    back = mode_changes.make_change("2026-12-14T10:00:02+00:00", "B", "A", "w", "k")

    assert not mode_changes.is_repeat([], first)
    assert mode_changes.is_repeat([first], later)  # the time is not compared
    assert not mode_changes.is_repeat([first], back)
    assert not mode_changes.is_repeat([first, back], later)  # only the last entry counts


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


# --- Evidence never stops a watch ---------------------------------------------------------------


def liftoff_harness():
    return Harness(-60, rows=looks((-5, False), (1, True), (2, True)))


def test_a_failing_mode_note_still_gives_the_liftoff_notice(live, monkeypatch):
    from launch_liftoff.engine import runner

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "make_change", broken)
    harness = liftoff_harness()

    result = harness.run()

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]
    assert harness.sent[0].mode_changes == ()


@pytest.mark.parametrize("which", ["file", "table"])
def test_a_writer_that_raises_on_a_mode_event_still_gives_the_liftoff_notice(
    live, monkeypatch, tmp_path, which
):
    from launch_liftoff.engine import eventlog

    cls = eventlog.EventWriter if which == "file" else eventlog.StoredEventWriter
    real = cls.put

    def put(self, event):
        if event.pulse.witness == "engine":
            raise OSError("disk")
        return real(self, event)

    monkeypatch.setattr(cls, "put", put)
    harness = liftoff_harness()

    result = harness.run(event_path=tmp_path / "e.jsonl")

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]


def test_many_failed_mode_notes_log_one_warning(live, monkeypatch, caplog):
    from launch_liftoff.engine import runner

    def broken(*args, **kwargs):
        raise RuntimeError("secret text of a pulse")

    monkeypatch.setattr(runner, "make_change", broken)
    harness = HoldHarness(stop_after=60)  # three moves: three failures

    with caplog.at_level(logging.WARNING):
        harness.run()

    warned = [r for r in caplog.records if "mode change could not be kept" in r.getMessage()]
    assert len(warned) == 1
    assert "secret text" not in caplog.text  # the type only, never the message
    assert [n.kind for n in harness.sent] == ["hold"]  # the hold call still went out


# --- A hold notice needs no write of its own ----------------------------------------------------


def test_the_hold_notice_gets_the_list_from_open_hold_and_no_checkpoint_comes_before_it(
    live, monkeypatch
):
    from launch_liftoff.engine.persist import WatchRow

    order = []
    harness = HoldHarness(stop_after=40)
    real_hold, real_cp = WatchRow.open_hold, WatchRow.checkpoint

    def hold(self, call, evidence=None, mode_changes=None):
        order.append(("hold", mode_changes, harness.now))
        try:
            return real_hold(self, call, evidence, mode_changes)
        finally:
            order.append(("notice", None, harness.now))  # the notice is sent (or has failed) by now

    def cp(self, *a, **kw):
        order.append(("cp", None, harness.now))
        return real_cp(self, *a, **kw)

    monkeypatch.setattr(WatchRow, "open_hold", hold)
    monkeypatch.setattr(WatchRow, "checkpoint", cp)

    harness.run()

    at = next(i for i, entry in enumerate(order) if entry[0] == "hold")
    assert order[at][1][-1]["to"] == "HOLD"  # the list goes with the call
    # No checkpoint between the start of the hold call and its notice: it writes no row of its
    # own (the one after a mode change comes after the whole batch).
    assert order[at + 1][0] == "notice"
    # No checkpoint in the same step before the hold call either (the clock is the step).
    assert [e for e in order[:at] if e[0] == "cp" and e[2] == order[at][2]] == []
    notice = next(n for n in harness.sent if n.kind == "hold")
    assert notice.mode_changes[-1].endswith("COUNTDOWN -> HOLD (launch record status changed)")


def test_a_watch_that_dies_before_the_hold_notice_makes_the_call_again_on_resume(live, monkeypatch):
    from launch_liftoff import notify

    class Crash(BaseException):
        pass

    def die(*args, **kwargs):
        raise Crash

    first = HoldHarness(stop_after=40)
    with monkeypatch.context() as patch:
        patch.setattr(notify, "_claim_and_send", die)  # the signals are stored, nothing is sent
        with pytest.raises(Crash):
            first.run()
    assert first.sent == []
    saved = first.row().progress["extra"]
    assert saved["engine"]["mode"] != "HOLD"  # the saved mode is still the older one
    assert saved["hold_signals"]  # the hold signals were stored
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = HoldHarness(start_s=HOLD_AT + 1, stop_after=10)
    second.run()

    holds = [n for n in second.sent if n.kind == "hold"]
    assert len(holds) == 1
    assert " COUNTDOWN -> HOLD (launch record" in holds[0].mode_changes[-1]
    # The resume derived the move again one second later: it is listed and logged once.
    assert len([ln for ln in holds[0].mode_changes if "COUNTDOWN -> HOLD" in ln]) == 1
    row_list = second.row().progress["extra"]["engine"]["mode_changes"]
    assert [(c["from"], c["to"]) for c in row_list].count(("COUNTDOWN", "HOLD")) == 1
    logged = LiftoffWitnessEvent.objects.filter(
        detection=second.row(), witness="engine", value__from="COUNTDOWN", value__to="HOLD"
    )
    assert logged.count() == 1


# --- Resume and bound at the runner -------------------------------------------------------------


def test_a_resume_after_a_mode_event_numbers_after_it(live):
    first = HoldHarness(stop_after=40)
    first.run()
    row = first.row()
    last_mode = (
        LiftoffWitnessEvent.objects.filter(detection=row, witness="engine").order_by("-seq").first()
    )
    # The table ends with the mode event; the row saved no number.
    LiftoffWitnessEvent.objects.filter(detection=row, seq__gt=last_mode.seq).delete()
    row.progress["extra"]["engine"]["seq"] = 0  # only the table knows the newest number
    row.lease_until = None
    row.save()

    second = HoldHarness(start_s=HOLD_AT + 1, stop_after=60)
    second.run()

    seqs = list(
        LiftoffWitnessEvent.objects.filter(detection=row)
        .order_by("seq")
        .values_list("seq", flat=True)
    )
    assert seqs == sorted(set(seqs))  # no repeat
    assert seqs == list(range(1, len(seqs) + 1))  # no gap: the run went on after the mode event
    assert max(seqs) > last_mode.seq
    assert (
        LiftoffWitnessEvent.objects.filter(detection=row, witness="engine").count() == 3
    )  # two before the restart, the move out of the hold after it


class CycleHarness(HoldHarness):
    """The record says Hold at each even second from -28 on and Go at each odd one; each odd
    second a slow look says yes, so the watch moves in and out of ``HOLD`` all through."""

    def __init__(self, **kw):
        def spec_over(spec, now):
            offset = int((now - sec(0)).total_seconds())
            return replace(spec, status="Hold") if offset >= -28 and offset % 2 == 0 else spec

        Harness.__init__(self, -60, spec_over=spec_over, **kw)
        self.ready = threading.Event()
        self.emit = None

    def witnesses(self, ctx):
        base = Harness.witnesses(self, ctx)
        harness = self

        class Slow(Witness):
            name = "look_slow"

            def __init__(self):
                harness.ready.clear()

            def run(self, emit, stop):
                harness.emit = emit
                harness.ready.set()
                stop.wait(5.0)

        return Witnesses({**base.factories, "look_slow": Slow})

    def sleep(self, seconds):
        Harness.sleep(self, seconds)
        offset = int((self.now - sec(0)).total_seconds())
        if offset % 2 != 0 and offset > -28 and self.ready.wait(1.0):
            self.ready.clear()
            self.emit(
                Pulse(
                    "look",
                    "look",
                    {"yes": True, "confidence": 0.9, "why": "", "slow": True},
                    self.now,
                    self.now,
                )
            )


def test_a_watch_with_many_mode_changes_keeps_the_newest_twenty_on_the_row(live, tmp_path):
    # No stored writer thread: it would fight the loop for the test database.
    path = tmp_path / "events.jsonl"
    harness = CycleHarness(stop_after=56)

    harness.run(event_path=path, store_events=False)

    in_file = [e for e in read_events(path).events if e.pulse.witness == "engine"]
    saved = harness.row().progress["extra"]["engine"]["mode_changes"]
    assert len(in_file) > mode_changes.MODE_CHANGES_KEEP  # the log keeps all of them
    assert len(saved) == mode_changes.MODE_CHANGES_KEEP  # the row keeps the newest 20
    assert [c["at"] for c in saved] == [e.pulse.value["at"] for e in in_file][-20:]


def test_a_hold_before_the_first_checkpoint_keeps_the_list_on_resume(live, monkeypatch):
    from launch_liftoff import notify

    class Crash(BaseException):
        pass

    def die(*args, **kwargs):
        raise Crash

    first = HoldHarness(start_s=HOLD_AT, stop_after=10)  # the record says Hold from the start
    with monkeypatch.context() as patch:
        patch.setattr(notify, "_claim_and_send", die)
        with pytest.raises(Crash):
            first.run()
    engine = first.row().progress["extra"]["engine"]
    assert "name" not in engine  # no checkpoint came before the hold: only the list is saved
    before = engine["mode_changes"]
    assert before
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = HoldHarness(start_s=HOLD_AT + 1, stop_after=10)
    second.run()

    holds = [n for n in second.sent if n.kind == "hold"]
    assert len(holds) == 1
    kept = second.row().progress["extra"]["engine"]["mode_changes"]
    # The saved list is kept with its first times; the resume adds only the real move out of the
    # hold (the record's hold ends), and derives the move into HOLD again as no second entry.
    assert kept[: len(before)] == before
    assert [(c["from"], c["to"]) for c in kept[len(before) :]] == [("HOLD", "COUNTDOWN")]
    assert [(c["from"], c["to"]) for c in kept].count(("PRE_LAUNCH", "HOLD")) == 1
