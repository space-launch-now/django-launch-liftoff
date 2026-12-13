"""Tests of the witness group, the intake and the registry (build plan U6).

Every wait has a time limit. No test waits on real time for more than about a second.
"""

import threading
import time
from datetime import timedelta

import pytest
from django.db import connection, connections
from django.db.backends import utils as db_utils

from launch_liftoff.engine.eventlog import STORE_THREAD_NAME
from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.registry import REGISTRY, WitnessRegistry
from launch_liftoff.engine.witness import ERROR_KIND, Witness, WitnessGroup
from tests.engine.builders import BASE, look, pulse

WAIT = 5.0


class Scripted(Witness):
    """Hand-written; shape only. Emits its rows, then waits for the stop."""

    def __init__(self, name, rows):
        self.name = name
        self.rows = rows
        self.done = threading.Event()

    def run(self, emit, stop):
        for row in self.rows:
            emit(row)
        self.done.set()
        stop.wait(WAIT)


class Raising(Witness):
    def __init__(self, name, after=()):
        self.name = name
        self.after = after

    def run(self, emit, stop):
        for row in self.after:
            emit(row)
        raise RuntimeError("boom")


class Stuck(Witness):
    """Ignores the stop until ``release`` is set."""

    name = "stuck"

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()

    def run(self, emit, stop):
        self.started.set()
        self.release.wait(WAIT)


def make_group(**witnesses):
    """A group over a private registry. Each keyword is a witness name and its instance."""
    registry = WitnessRegistry()
    for name, witness in witnesses.items():
        registry.register(name, lambda w=witness: w)
    intake = Intake()
    return WitnessGroup(intake, registry, now=lambda: BASE), intake, registry


def collect(intake, count):
    events = []
    for _ in range(count):
        event = intake.get(timeout=WAIT)
        assert event is not None, f"only {len(events)} of {count} events arrived"
        events.append(event)
    return events


@pytest.fixture
def threads_before():
    before = set(threading.enumerate())
    yield before
    # Each test that starts witnesses ends them; no thread of ours may be left.
    assert set(threading.enumerate()) == before


def test_scripted_pulses_reach_intake_in_order_with_rising_seq(threads_before):
    rows = [look(i, i % 2 == 0) for i in range(50)]
    group, intake, _ = make_group(look=Scripted("look", rows))
    assert group.start(["look"]) == ["look"]
    events = collect(intake, 50)
    assert group.stop_all() == []
    assert [e.seq for e in events] == list(range(1, 51))
    assert [e.pulse for e in events] == rows
    assert intake.last_seq == 50


def test_two_witnesses_share_one_numbering_and_keep_their_own_order(threads_before):
    a_rows = [pulse("a", "tick", {"i": i}, BASE + timedelta(seconds=i)) for i in range(100)]
    b_rows = [pulse("b", "tick", {"i": i}, BASE + timedelta(seconds=i)) for i in range(100)]
    group, intake, _ = make_group(a=Scripted("a", a_rows), b=Scripted("b", b_rows))
    group.start(["a", "b"])
    events = collect(intake, 200)
    group.stop_all()
    assert [e.seq for e in events] == list(range(1, 201))
    for who in ("a", "b"):
        assert [e.pulse.value["i"] for e in events if e.pulse.witness == who] == list(range(100))


def test_stop_all_is_fast_and_leaves_no_thread(threads_before):
    group, intake, _ = make_group(a=Scripted("a", []), b=Scripted("b", []), c=Scripted("c", []))
    group.start(["a", "b", "c"])
    assert sorted(group.running()) == ["a", "b", "c"]
    began = time.monotonic()
    assert group.stop_all() == []
    assert time.monotonic() - began < 1.0
    assert group.running() == ()


def test_raising_witness_gives_one_error_pulse_and_the_others_continue(threads_before):
    registry = WitnessRegistry()
    gate = threading.Event()

    class Gated(Witness):
        name = "good"

        def run(self, emit, stop):
            emit(pulse("good", "before"))
            gate.wait(WAIT)  # opens after the error pulse is seen
            emit(pulse("good", "after"))
            stop.wait(WAIT)

    registry.register("bad", lambda: Raising("bad", after=[pulse("bad", "look")]))
    registry.register("good", Gated)
    intake = Intake()
    group = WitnessGroup(intake, registry, now=lambda: BASE)
    group.start(["bad", "good"])
    first = collect(intake, 3)
    assert sorted((e.pulse.witness, e.pulse.kind) for e in first) == [
        ("bad", "error"),
        ("bad", "look"),
        ("good", "before"),
    ]
    error = next(e.pulse for e in first if e.pulse.kind == ERROR_KIND)
    assert error.value == {"error": "RuntimeError", "message": "boom"}
    gate.set()
    assert collect(intake, 1)[0].pulse.kind == "after"
    assert intake.drain() == []  # exactly one error pulse
    group.stop_all()


def test_a_failed_witness_can_be_started_again(threads_before):
    group, intake, registry = make_group(bad=Raising("bad"))
    group.start("bad")
    collect(intake, 1)
    deadline = time.monotonic() + WAIT
    while group.running() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert group.start("bad") == ["bad"]
    assert collect(intake, 1)[0].pulse.kind == ERROR_KIND
    group.stop_all()


def test_factory_that_raises_gives_an_error_pulse_and_the_others_start(threads_before):
    registry = WitnessRegistry()

    def broken():
        raise ValueError("no model file")

    registry.register("broken", broken)
    registry.register("ok", lambda: Scripted("ok", [pulse("ok", "look")]))
    intake = Intake()
    group = WitnessGroup(intake, registry, now=lambda: BASE)
    assert group.start(["broken", "ok"]) == ["ok"]
    events = collect(intake, 2)
    group.stop_all()
    by_witness = {e.pulse.witness: e.pulse for e in events}
    assert by_witness["broken"].kind == ERROR_KIND
    assert by_witness["broken"].value["error"] == "ValueError"
    assert by_witness["ok"].kind == "look"


def test_starting_a_running_witness_twice_does_nothing(threads_before):
    calls = []
    registry = WitnessRegistry()

    def factory():
        calls.append(1)
        return Scripted("look", [look(1, True)])

    registry.register("look", factory)
    intake = Intake()
    group = WitnessGroup(intake, registry)
    assert group.start(["look"]) == ["look"]
    assert group.start(["look", "look"]) == []
    collect(intake, 1)
    group.stop_all()
    assert len(calls) == 1
    assert intake.drain() == []  # the second start gave no second pulse


def test_name_without_factory_is_skipped_and_noted(threads_before, caplog):
    group, intake, _ = make_group(look=Scripted("look", [look(1, True)]))
    assert group.start(["speech", "look", "speech"]) == ["look"]
    assert group.skipped == ("speech",)
    assert caplog.text.count("no witness factory for 'speech'") == 1
    collect(intake, 1)
    group.stop_all()


def test_stop_by_name_stops_only_those(threads_before):
    group, _, _ = make_group(a=Scripted("a", []), b=Scripted("b", []))
    group.start(["a", "b"])
    assert group.stop(["a", "nope"]) == []
    assert group.running() == ("b",)
    group.stop_all()


def test_witness_that_ignores_stop_is_reported_and_cannot_hold_the_caller(threads_before):
    stuck = Stuck()
    registry = WitnessRegistry()
    registry.register("stuck", lambda: stuck)
    group = WitnessGroup(Intake(), registry, join_timeout=0.1)
    group.start("stuck")
    assert stuck.started.wait(WAIT)
    began = time.monotonic()
    assert group.stop_all() == ["stuck"]
    assert time.monotonic() - began < 1.0
    assert group.start("stuck") == []  # still alive: no second copy
    stuck.release.set()
    assert group.stop_all() == []


def test_intake_refuses_a_non_pulse():
    with pytest.raises(TypeError, match="Pulse"):
        Intake().put({"kind": "look"})


def test_intake_drain_and_empty_get():
    intake = Intake()
    assert intake.get(timeout=0) is None
    assert intake.drain() == []
    first = intake.put(look(1, True))
    second = intake.put(look(2, False))
    assert (first.seq, second.seq) == (1, 2)
    assert intake.drain() == [first, second]


def test_registry_refuses_a_second_factory_for_a_name_unless_replaced():
    registry = WitnessRegistry()
    registry.register("look", lambda: Scripted("look", []))
    with pytest.raises(ValueError, match="already registered"):
        registry.register("look", lambda: Scripted("look", []))
    other = lambda: Scripted("look", [])  # noqa: E731
    registry.register("look", other, replace=True)
    assert registry.get("look") is other
    assert registry.get("clock") is None
    assert registry.names() == ("look",)
    with pytest.raises(ValueError):
        registry.register("", other)


def test_default_registry_is_empty_here():
    assert REGISTRY.names() == ()


# --- No query on a witness thread -------------------------------------------------------


@pytest.fixture
def query_guard(monkeypatch):
    """Make a cursor ``execute`` off the main thread raise, and keep a note of each try."""
    attempts = []
    real_execute = db_utils.CursorWrapper.execute

    def execute(self, sql, params=None):
        name = threading.current_thread().name
        # The stored event writer (U32) is the one thread besides the loop thread that may query.
        if threading.current_thread() is not threading.main_thread() and name != STORE_THREAD_NAME:
            attempts.append(name)
            raise AssertionError("database query on a witness thread")
        return real_execute(self, sql, params)

    monkeypatch.setattr(db_utils.CursorWrapper, "execute", execute)
    return attempts


class Querying(Witness):
    name = "querying"

    def run(self, emit, stop):
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")


@pytest.mark.django_db
def test_query_guard_catches_a_witness_that_queries(query_guard, threads_before):
    group, intake, _ = make_group(querying=Querying())
    group.start("querying")
    event = collect(intake, 1)[0]
    group.stop_all()
    assert query_guard == ["liftoff-witness-querying"]
    assert event.pulse.kind == ERROR_KIND
    assert event.pulse.value["error"] == "AssertionError"


@pytest.mark.django_db
def test_group_and_intake_run_no_query_on_any_witness_thread(query_guard, threads_before):
    rows = [look(i, True) for i in range(20)]
    group, intake, _ = make_group(
        look=Scripted("look", rows), bad=Raising("bad"), other=Scripted("other", [])
    )
    group.start(["look", "bad", "other", "missing"])
    collect(intake, 21)
    group.stop_all()
    assert query_guard == []


def _query_on_thread(name):
    """Run ``SELECT 1`` on a thread of this name; return the exception it met, or None."""
    met = []

    def run():
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
        except AssertionError as exc:
            met.append(exc)
        finally:
            connections.close_all()

    thread = threading.Thread(target=run, name=name)
    thread.start()
    thread.join(5.0)
    return met[0] if met else None


@pytest.mark.django_db(transaction=True)
def test_query_guard_allows_the_stored_event_writer_by_name_and_no_other_thread(query_guard):
    assert _query_on_thread(STORE_THREAD_NAME) is None
    assert query_guard == []
    assert _query_on_thread("liftoff-eventstore-2") is not None
    assert _query_on_thread("liftoff-witness-look") is not None
    assert query_guard == ["liftoff-eventstore-2", "liftoff-witness-look"]


def test_the_stored_event_writer_thread_has_the_allowed_name():
    from launch_liftoff.engine.eventlog import StoredEventWriter

    writer = StoredEventWriter(lambda batch: None).start()
    try:
        assert writer._thread.name == STORE_THREAD_NAME
    finally:
        writer.close()
