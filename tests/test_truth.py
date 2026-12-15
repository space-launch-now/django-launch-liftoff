"""The truth tracker (U33): hand-written reader snapshots, no recorded data."""

import ast
import inspect
from datetime import timedelta

import pytest

from launch_liftoff import truth
from launch_liftoff.models import LiftoffTruth
from launch_liftoff.truth import TruthTracker
from tests.helpers import NET, at, spec

pytestmark = pytest.mark.django_db

KEY = "k"


def snap(status="Go", edit=-600, net=NET):
    return spec(status=status, net=net, ll_updated_at=at(edit))


def test_go_then_hold_with_a_later_edit_gives_one_status_row():
    tracker = TruthTracker()
    assert tracker.observe(snap("Go", -600), at(-300)) == []
    rows = tracker.observe(snap("Hold", -120), at(-118.4))
    assert len(rows) == 1
    row = LiftoffTruth.objects.get()
    assert (row.kind, row.status_id, row.status_name, row.prev_status_id) == (
        "status",
        5,
        "Hold",
        1,
    )
    assert row.ll_updated_at == at(-120)
    assert row.prev_ll_updated_at == at(-600)
    assert row.seen_at == at(-119)  # the clock of the read, to the second
    assert (row.source, row.launch_key, row.net) == ("host_model", KEY, None)


def test_the_same_snapshot_read_twice_gives_one_row():
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    tracker.observe(snap("Hold", -120), at(-118))
    assert tracker.observe(snap("Hold", -120), at(-117)) == []
    assert LiftoffTruth.objects.count() == 1


def test_a_second_tracker_that_reads_the_same_change_makes_no_second_row():
    for _ in range(2):
        tracker = TruthTracker()
        tracker.observe(snap("Go", -600), at(-300))
        tracker.observe(snap("Hold", -120), at(-118))
    assert LiftoffTruth.objects.count() == 1


def test_the_first_read_gives_no_row():
    assert TruthTracker().observe(snap("Hold", -120), at(-100)) == []
    assert LiftoffTruth.objects.count() == 0


def test_a_net_move_gives_one_net_row_with_both_nets():
    tracker = TruthTracker()
    tracker.observe(snap(edit=-600), at(-300))
    moved = NET + timedelta(minutes=5)
    tracker.observe(snap(edit=-200, net=moved), at(-198))
    row = LiftoffTruth.objects.get()
    assert (row.kind, row.net, row.prev_net) == ("net", moved, NET)
    assert (row.status_id, row.prev_status_id) == (None, None)
    assert row.ll_updated_at == at(-200)
    assert row.prev_ll_updated_at == at(-600)


def test_a_status_and_a_net_change_in_one_snapshot_give_two_rows():
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    rows = tracker.observe(snap("Hold", -100, net=NET + timedelta(hours=1)), at(-99))
    assert sorted(r.kind for r in rows) == ["net", "status"]


def test_a_later_save_with_no_change_gives_no_row_and_leaves_the_stored_row():
    """The NROL-53 shape: an edit of another field 45 s after liftoff is not a change."""
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    tracker.observe(snap("In Flight", -2), at(-1))
    stored = LiftoffTruth.objects.get()
    assert tracker.observe(snap("In Flight", 45), at(46)) == []
    assert LiftoffTruth.objects.count() == 1
    stored.refresh_from_db()
    assert stored.ll_updated_at == at(-2)
    assert stored.prev_ll_updated_at == at(-600)


def test_a_status_change_that_carries_a_later_save_keeps_the_interval():
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    tracker.observe(snap("Go", -200), at(-199))  # another field saved between
    tracker.observe(snap("Hold", -20), at(-18))
    row = LiftoffTruth.objects.get()
    assert row.prev_ll_updated_at == at(-200)
    assert row.ll_updated_at == at(-20)
    assert row.prev_ll_updated_at != row.ll_updated_at  # the row is an interval


def test_a_status_the_engine_does_not_know_keeps_its_name_and_dedupes():
    for _ in range(2):
        tracker = TruthTracker()
        tracker.observe(snap("In Flight", -600), at(-300))
        tracker.observe(snap("Payload Deployed", -100), at(-99))
    row = LiftoffTruth.objects.get()
    assert (row.status_id, row.status_name) == (9, "Payload Deployed")


def test_a_status_with_no_id_is_stored_with_a_null_id_once():
    for _ in range(2):
        tracker = TruthTracker()
        tracker.observe(snap("Go", -600), at(-300))
        tracker.observe(snap("Something New", -100), at(-99))
    row = LiftoffTruth.objects.get()
    assert (row.status_id, row.status_name) == (None, "Something New")


def test_a_spec_without_an_edit_time_is_skipped():
    tracker = TruthTracker()
    tracker.observe(spec(status="Go"), at(-300))
    assert tracker.observe(spec(status="Hold"), at(-299)) == []
    assert LiftoffTruth.objects.count() == 0


def test_the_open_detection_goes_on_the_row():
    from launch_liftoff.models import LiftoffDetection

    detection = LiftoffDetection.objects.create(launch_key=KEY, attempt=1, started_at=at(-700))
    tracker = TruthTracker(detection=detection)
    tracker.observe(snap("Go", -600), at(-300))
    tracker.observe(snap("Hold", -100), at(-99))
    assert LiftoffTruth.objects.get().detection == detection


def test_a_naive_clock_is_refused():
    with pytest.raises(ValueError):
        TruthTracker().observe(snap(), at(0).replace(tzinfo=None))


# --- the tail after a liftoff call ----------------------------------------------------------


def reader(*specs):
    """A reader that gives the snapshots in order, then the last one for ever."""
    items = list(specs)

    def read():
        item = items.pop(0) if len(items) > 1 else items[0]
        if isinstance(item, Exception):
            raise item
        return item

    return read


def test_the_tail_is_closed_until_it_is_started():
    assert TruthTracker().tail_open(at(0)) is False


def test_the_tail_ends_at_the_matching_change():
    tracker = TruthTracker(truth_tail_s=600)
    tracker.observe(snap("Go", -600), at(-300))
    tracker.start_tail(at(0))
    assert tracker.tail_open(at(1)) is True
    tracker.poll(reader(snap("Go", -500)), at(1))
    assert tracker.tail_open(at(2)) is True  # a save with no change does not end it
    tracker.poll(reader(snap("In Flight", 20)), at(21))
    assert tracker.tail_open(at(22)) is False
    assert LiftoffTruth.objects.get().status_name == "In Flight"


def test_a_change_that_does_not_match_leaves_the_tail_open():
    tracker = TruthTracker(truth_tail_s=600)
    tracker.observe(snap("Go", -600), at(-300))
    tracker.start_tail(at(0))
    tracker.poll(reader(snap("Hold", 5)), at(6))
    assert tracker.tail_open(at(7)) is True


def test_the_tail_ends_at_truth_tail_s():
    tracker = TruthTracker(truth_tail_s=600)
    tracker.start_tail(at(0))
    assert tracker.tail_open(at(599)) is True
    assert tracker.tail_open(at(600)) is False


def test_the_tail_reads_the_setting_when_no_length_is_given(monkeypatch):
    from launch_liftoff import conf

    monkeypatch.setattr(conf, "get", lambda name: 30.0 if name == "TRUTH_TAIL_S" else None)
    tracker = TruthTracker()
    tracker.start_tail(at(0))
    assert tracker.tail_open(at(29)) is True
    assert tracker.tail_open(at(30)) is False


def test_a_tail_that_matched_before_it_started_is_not_matched_by_the_old_row():
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    tracker.observe(snap("In Flight", -10), at(-9))
    tracker.start_tail(at(0))
    assert tracker.tail_open(at(1)) is True


# --- a reader that raises --------------------------------------------------------------------


def test_a_reader_that_raises_gives_one_truth_error_note_and_tracking_goes_on():
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))
    read = reader(RuntimeError("secret detail"), snap("Hold", -50))
    assert tracker.poll(read, at(-60)) == []
    notes = tracker.take_notes()
    assert [(n.kind, n.detail) for n in notes] == [("truth_error", "RuntimeError")]
    assert tracker.take_notes() == []
    assert len(tracker.poll(read, at(-49))) == 1  # the next read still works


def test_poll_gives_the_rows_of_the_read():
    tracker = TruthTracker()
    tracker.poll(reader(snap("Go", -600)), at(-300))
    rows = tracker.poll(reader(snap("Hold", -100)), at(-99))
    assert [r.status_name for r in rows] == ["Hold"]


def test_a_reader_that_gives_nothing_is_not_an_error():
    tracker = TruthTracker()
    assert tracker.poll(lambda: None, at(0)) == []
    assert tracker.take_notes() == []


def test_a_database_error_is_a_note_too(monkeypatch):
    tracker = TruthTracker()
    tracker.observe(snap("Go", -600), at(-300))

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(truth.LiftoffTruth.objects, "get_or_create", boom)
    assert tracker.poll(reader(snap("Hold", -50)), at(-49)) == []
    assert [n.kind for n in tracker.take_notes()] == ["truth_error"]


# --- the module's imports --------------------------------------------------------------------


def test_the_module_imports_nothing_from_a_host():
    tree = ast.parse(inspect.getsource(truth))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(("." * node.level) + (node.module or ""))
    roots = {n.split(".")[0] for n in names}
    assert not roots & {"ll_api", "terminus", "api", "config"}
    allowed = {
        "launch_liftoff",
        "django",
        "__future__",
        "logging",
        "dataclasses",
        "datetime",
        "collections",
    }
    assert roots <= allowed, roots - allowed
    assert not any(n.startswith(".") for n in names)
    assert not any("ll_api" in n or "terminus" in n.lower() for n in names)


# --- a reader that keeps failing -------------------------------------------------------------


def test_a_reader_that_fails_through_the_tail_logs_one_line_a_minute_with_a_count(caplog):
    tracker = TruthTracker()
    failing = reader(RuntimeError("x"))
    with caplog.at_level("WARNING", logger="launch_liftoff.truth"):
        for second in range(600):  # one poll a second, for the whole 600 s tail
            tracker.poll(failing, at(second))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 10
    assert lines[0] == "truth tracker read failed: RuntimeError"
    assert lines[1] == "truth tracker read failed: RuntimeError x60"
    notes = tracker.take_notes()
    assert [n.detail for n in notes] == ["RuntimeError"] + ["RuntimeError x60"] * 9


def test_a_read_that_works_ends_the_run_of_faults(caplog):
    tracker = TruthTracker()
    with caplog.at_level("WARNING", logger="launch_liftoff.truth"):
        tracker.poll(reader(RuntimeError("x")), at(0))
        tracker.poll(lambda: None, at(1))
        tracker.poll(reader(RuntimeError("x")), at(2))
    assert len(caplog.records) == 2  # the second fault is a first fault again


# --- the status ids ---------------------------------------------------------------------------


def test_the_status_ids_live_beside_the_status_names():
    from launch_liftoff.engine import statuses

    assert truth.STATUS_IDS is statuses.STATUS_IDS  # one map; the host's import still works
    assert statuses.STATUS_IDS == {
        "Go for Launch": 1,
        "TBD": 2,
        "Success": 3,
        "Failure": 4,
        "Hold": 5,
        "In Flight": 6,
        "Partial Failure": 7,
        "TBC": 8,
        "Payload Deployed": 9,
    }
    assert set(statuses.LAUNCH_STATUSES) <= set(statuses.STATUS_IDS)


def test_the_first_fault_after_a_good_read_is_plain_not_a_continued_count(caplog):
    tracker = TruthTracker()
    failing = reader(RuntimeError("x"))
    with caplog.at_level("WARNING", logger="launch_liftoff.truth"):
        for second in (0, 1, 2):
            tracker.poll(failing, at(second))
        tracker.poll(lambda: None, at(3))
        tracker.poll(failing, at(4))
    assert [n.detail for n in tracker.take_notes()] == ["RuntimeError", "RuntimeError"]
    assert [r.getMessage() for r in caplog.records] == [
        "truth tracker read failed: RuntimeError"
    ] * 2
