"""Tests of the stored event log and the stored calls (build plan U32).

Every pulse here is hand-written from builders; shape only. The writer thread has a database
connection of its own, so the tests that store rows use ``transaction=True`` (rows made inside a
test transaction are not visible to another connection). A blocked database is a ``store``
function that waits on a ``threading.Event``. No test waits on real time for more than a
fraction of a second.
"""

from __future__ import annotations

import logging
import threading
from datetime import timedelta

import pytest
from django.db import DatabaseError, IntegrityError

from launch_liftoff.engine import persist
from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.eventlog import (
    STORE_THREAD_NAME,
    StoredEventWriter,
    replay_calls,
)
from launch_liftoff.engine.persist import EventStore, prune_event_log, stored_events
from launch_liftoff.models import (
    CallKind,
    LiftoffCall,
    LiftoffDetection,
    LiftoffEvent,
    LiftoffWitnessEvent,
)
from tests.engine.builders import pulse, script
from tests.engine.test_eventlog import ROWS, small_engine, wait_for
from tests.helpers import NET, at

WAIT_S = 5.0


@pytest.fixture
def detection(db):
    return LiftoffDetection.objects.create(launch_key="launch-1", started_at=NET)


@pytest.fixture
def liftoff_threads_gone():
    """No writer thread is left behind."""
    yield
    left = [t.name for t in threading.enumerate() if t.name == STORE_THREAD_NAME]
    assert left == []


def stored_writer(detection, **kw):
    return StoredEventWriter(
        EventStore(detection.pk), on_end=EventStore.close_connection, **kw
    ).start()


# -- Done when 1: N events give N rows, seq 1 to N, and a repeated seq is refused ---------------


@pytest.mark.django_db(transaction=True)
def test_n_events_give_n_rows_with_seq_1_to_n(detection, liftoff_threads_gone):
    events = script(*[(i, i % 2 == 0) for i in range(250)])
    writer = stored_writer(detection, linger_s=0.05)
    for event in events:
        assert writer.put(event)
    assert writer.close(WAIT_S)

    rows = list(LiftoffWitnessEvent.objects.filter(detection=detection).order_by("seq"))
    assert [r.seq for r in rows] == list(range(1, 251))
    assert writer.written == 250 and writer.lost == 0 and writer.dropped == 0
    first = rows[0]
    assert (first.witness, first.kind, first.value) == ("look", "look", {"yes": True})
    assert first.frame_at == events[0].pulse.frame_at
    assert first.arrived_at == events[0].pulse.arrived_at


@pytest.mark.django_db(transaction=True)
def test_a_second_write_of_the_same_seq_is_refused_by_the_unique_constraint(detection):
    def row():
        return LiftoffWitnessEvent(
            detection=detection,
            seq=1,
            witness="look",
            kind="look",
            value={},
            frame_at=NET,
            arrived_at=NET,
        )

    row().save()
    with pytest.raises(IntegrityError):
        row().save()
    assert LiftoffWitnessEvent.objects.count() == 1


@pytest.mark.django_db(transaction=True)
def test_the_writer_skips_a_repeated_seq_and_keeps_the_rest_of_its_batch(detection):
    events = script((1, True), (2, True), (3, True))
    EventStore(detection.pk)(events[:2])
    EventStore(detection.pk)(events)  # a restart repeats seq 1 and 2

    assert list(LiftoffWitnessEvent.objects.order_by("seq").values_list("seq", flat=True)) == [
        1,
        2,
        3,
    ]


# -- The batch: up to 100 events or 2 s ----------------------------------------------------------


def test_a_batch_holds_at_most_100_events():
    batches = []
    writer = StoredEventWriter(batches.append, linger_s=0.0).start()
    for event in script(*[(i, True) for i in range(250)]):
        writer.put(event)
    assert writer.close(WAIT_S)
    assert sum(len(b) for b in batches) == 250
    assert max(len(b) for b in batches) <= 100


def test_a_lone_event_is_stored_when_the_linger_time_ends_with_no_close():
    batches = []
    writer = StoredEventWriter(batches.append, linger_s=0.1).start()
    try:
        writer.put(script((1, True))[0])
        assert wait_for(lambda: len(batches) == 1)
    finally:
        assert writer.close(WAIT_S)


def test_the_default_batch_is_100_events_or_2_seconds():
    writer = StoredEventWriter(lambda batch: None)
    assert writer._batch_max == 100 and writer._linger_s == 2.0


# -- Done when 2: a blocked database does not delay the loop -------------------------------------


def test_a_writer_whose_database_call_blocks_does_not_delay_puts_or_calls():
    entered, release = threading.Event(), threading.Event()
    kept = []

    def blocked_store(batch):
        entered.set()
        release.wait(WAIT_S)
        kept.extend(batch)

    writer = StoredEventWriter(blocked_store, max_queue=4, batch_max=1, linger_s=0.0).start()
    events = script(*ROWS, *[(20 + i, False) for i in range(16)])
    decider = small_engine().decider()
    calls = []

    def loop():  # the loop thread: put and feed, no wait allowed
        for event in events:
            writer.put(event)
            calls.extend(a for a in decider.feed(event) if isinstance(a, Call))

    thread = threading.Thread(target=loop)
    thread.start()
    thread.join(WAIT_S)
    try:
        assert not thread.is_alive(), "the loop thread waited on the blocked database"
        assert calls == [Call("liftoff", at(12), ("look",))]
        assert entered.wait(WAIT_S)
        assert 15 <= writer.dropped <= 16
    finally:
        release.set()
    assert writer.close(WAIT_S)
    assert writer.written + writer.dropped == len(events)
    assert len(kept) == writer.written


# -- A database fault never stops the watch ------------------------------------------------------


def test_a_database_fault_is_logged_by_class_counted_and_the_writer_goes_on(caplog):
    secret = "words from a webcast"
    tries = []

    def failing_store(batch):
        tries.append(len(batch))
        raise DatabaseError(f"cannot store {secret}")

    caplog.set_level(logging.DEBUG)
    writer = StoredEventWriter(failing_store, batch_max=1, attempts=2).start()
    events = script((1, True), (2, True))
    events[0] = events[0].__class__(pulse("look", "look", {"why": secret}, at(1)), 1)
    for event in events:
        assert writer.put(event) is True  # the loop meets no error
    assert writer.close(WAIT_S)

    assert writer.lost == 2 and writer.written == 0
    assert tries == [1, 1, 1, 1]  # two tries for each batch
    assert "DatabaseError" in caplog.text
    assert secret not in caplog.text


def test_a_batch_that_fails_once_is_stored_on_the_second_try():
    tries = []

    def flaky(batch):
        tries.append(len(batch))
        if len(tries) == 1:
            raise DatabaseError("locked")

    writer = StoredEventWriter(flaky, batch_max=10, linger_s=0.0, attempts=3).start()
    writer.put(script((1, True))[0])
    assert writer.close(WAIT_S)
    assert tries == [1, 1] and writer.written == 1 and writer.lost == 0


# -- The thread and its connection ---------------------------------------------------------------


def test_the_writer_thread_has_the_name_the_guard_allows_and_ends_its_connection():
    seen = {}
    ended = []

    def store(batch):
        seen["thread"] = threading.current_thread().name

    writer = StoredEventWriter(
        store, on_end=lambda: ended.append(threading.current_thread().name), linger_s=0.0
    ).start()
    writer.put(script((1, True))[0])
    assert writer.close(WAIT_S)
    assert seen["thread"] == STORE_THREAD_NAME == "liftoff-eventstore"
    assert ended == [STORE_THREAD_NAME]  # ended on its own thread, as the writer ends


def test_a_fault_while_closing_the_connection_does_not_stop_the_thread(caplog):
    def broken_end():
        raise DatabaseError("gone")

    writer = StoredEventWriter(lambda batch: None, on_end=broken_end, linger_s=0.0).start()
    assert writer.close(WAIT_S)


def test_the_event_store_closes_the_connections_of_the_thread_that_calls_it(monkeypatch):
    closed = []

    class Connections:
        @staticmethod
        def close_all():
            closed.append(threading.current_thread().name)

    monkeypatch.setattr(persist, "connections", Connections)
    thread = threading.Thread(target=EventStore.close_connection, name="some-thread")
    thread.start()
    thread.join(WAIT_S)
    assert closed == ["some-thread"]


# -- Done when 3: a replay from the stored rows gives the live calls -----------------------------


@pytest.mark.django_db(transaction=True)
def test_a_replay_from_the_stored_rows_gives_the_calls_of_the_live_run(detection):
    events = script(*ROWS)
    live = []
    live_decider = small_engine().decider()
    writer = stored_writer(detection, linger_s=0.05)
    for event in events:
        writer.put(event)
        live.extend(a for a in live_decider.feed(event) if isinstance(a, Call))
    assert writer.close(WAIT_S)
    assert live == [Call("liftoff", at(12), ("look",))]

    rows = stored_events(detection.pk)

    assert rows == tuple(events)  # the round trip keeps every field
    assert [c for _, c in replay_calls(rows, small_engine().decider())] == live


@pytest.mark.django_db(transaction=True)
def test_stored_events_come_in_seq_order_not_frame_order(detection):
    events = script((5, True), (1, True), (3, True))
    EventStore(detection.pk)(events)
    assert [e.seq for e in stored_events(detection.pk)] == [1, 2, 3]


# -- Done when 4: the clean-up -------------------------------------------------------------------


def _event_at(detection, seq, age_days, now):
    return LiftoffWitnessEvent.objects.create(
        detection=detection,
        seq=seq,
        witness="look",
        kind="look",
        value={},
        frame_at=now - timedelta(days=age_days),
        arrived_at=now - timedelta(days=age_days),
    )


@pytest.mark.django_db
def test_prune_removes_a_row_of_91_days_keeps_one_of_89_and_touches_no_call(
    detection, liftoff_settings
):
    now = NET
    _event_at(detection, 1, 91, now)
    keep = _event_at(detection, 2, 89, now)
    call = LiftoffCall.objects.create(
        detection=detection,
        decider="modes",
        kind=CallKind.LIFTOFF,
        called_at=now - timedelta(days=200),
        decided_at=now - timedelta(days=200),
        decided_seq=1,
        live=True,
    )

    assert prune_event_log(now) == 1

    assert list(LiftoffWitnessEvent.objects.all()) == [keep]
    assert list(LiftoffCall.objects.all()) == [call]


@pytest.mark.django_db
def test_prune_reads_the_days_from_the_setting(detection, liftoff_settings):
    liftoff_settings(EVENT_LOG_DAYS=10)
    _event_at(detection, 1, 11, NET)
    _event_at(detection, 2, 9, NET)

    assert prune_event_log(NET) == 1
    assert list(LiftoffWitnessEvent.objects.values_list("seq", flat=True)) == [2]


@pytest.mark.django_db
def test_prune_with_nothing_old_removes_nothing(detection, liftoff_settings):
    _event_at(detection, 1, 1, NET)
    assert prune_event_log(NET) == 0


# -- Done when 5, the call row, on its own (the runner tests hold the live path) ---------------


@pytest.mark.django_db
def test_a_hold_event_row_deleted_leaves_its_call_row(detection):
    hold = LiftoffEvent.objects.create(detection=detection, kind="hold", first_seen_at=at(5))
    call = LiftoffCall.objects.create(
        detection=detection,
        decider="modes",
        kind=CallKind.HOLD,
        called_at=at(5),
        decided_at=at(5),
        decided_seq=3,
        live=True,
        event=hold,
    )
    hold.delete()
    call.refresh_from_db()
    assert call.event is None
