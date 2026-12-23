from datetime import UTC, datetime, timedelta

import pytest

from launch_liftoff.models import LiftoffCall, LiftoffDetection, LiftoffScore, LiftoffTruth
from launch_liftoff.scorer import score_detection

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)
RULE = "v1"

pytestmark = pytest.mark.django_db


def at(s):
    return T0 + timedelta(seconds=s)


@pytest.fixture
def det():
    return LiftoffDetection.objects.create(launch_key="k1", started_at=at(-300))


_seq = iter(range(1, 10_000))


def call(det, kind, s, decider="d1", from_record=False):
    return LiftoffCall.objects.create(
        detection=det,
        decider=decider,
        kind=kind,
        called_at=at(s),
        decided_at=at(s + 1),
        decided_seq=next(_seq),
        from_record=from_record,
        live=True,
    )


def status(det, name, s, prev=None, sid=None):
    return LiftoffTruth.objects.create(
        launch_key=det.launch_key,
        detection=det,
        kind="status",
        status_id=sid if sid is not None else next(_seq),
        status_name=name,
        ll_updated_at=at(s),
        prev_ll_updated_at=at(prev) if prev is not None else None,
        seen_at=at(s + 2),
        source="host_model",
    )


def net_move(det, s, net_s=3600):
    return LiftoffTruth.objects.create(
        launch_key=det.launch_key,
        detection=det,
        kind="net",
        net=at(net_s),
        prev_net=at(0),
        ll_updated_at=at(s),
        seen_at=at(s + 2),
        source="host_model",
    )


def labels(det, rule=RULE):
    return sorted(
        (s.decider, s.kind, s.label, s.gap_s)
        for s in LiftoffScore.objects.filter(detection=det, rule=rule)
    )


def test_call_before_in_flight_matches_with_negative_gap(det):
    status(det, "Launch in Flight", 100, prev=90)
    c = call(det, "liftoff", 97)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.gap_s, row.gap_from_prev_s, row.call) == ("matched", -3.0, 7.0, c)


def test_call_after_in_flight_gives_positive_gap(det):
    status(det, "Launch in Flight", 100)
    call(det, "liftoff", 120)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.gap_s, row.gap_from_prev_s) == ("matched", 20.0, None)


def test_hold_call_with_no_hold_change_is_not_matched(det):
    call(det, "hold", 50)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.truth, row.gap_s) == ("not_matched", None, None)


def test_liftoff_call_with_no_in_flight_is_false(det):
    status(det, "Go for Launch", 10)
    call(det, "liftoff", 100)
    (row,) = score_detection(det, RULE)
    assert row.label == "false"


def test_in_flight_with_no_call_is_missed_for_each_named_decider(det):
    t = status(det, "Launch in Flight", 100)
    (row,) = score_detection(det, RULE, deciders=["d1"])
    assert (row.label, row.call, row.truth, row.decider) == ("missed", None, t, "d1")


def test_hold_set_by_the_record_is_from_record(det):
    t = status(det, "On Hold", 40)
    call(det, "hold", 41, from_record=True)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.truth, row.gap_s) == ("from_record", t, 1.0)


def test_record_hold_claims_its_truth_before_a_detector_hold(det):
    rec = status(det, "On Hold", 40)
    mine = call(det, "hold", 38)
    call(det, "hold", 41, from_record=True)
    rows = {r.call.from_record: r for r in score_detection(det, RULE)}
    assert rows[True].truth == rec
    assert (rows[False].call, rows[False].label) == (mine, "not_matched")


def test_detector_hold_matches_hold_status(det):
    status(det, "On Hold", 60)
    call(det, "hold", 55)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.gap_s) == ("matched", -5.0)


def test_unseen_hold_status_is_missed(det):
    status(det, "On Hold", 60)
    call(det, "liftoff", 500)
    assert ("d1", "hold", "missed", None) in labels_after(det)


def labels_after(det):
    score_detection(det, RULE)
    return labels(det)


def test_scrub_pairs_with_first_of_net_move_and_tbd(det):
    status(det, "To Be Determined", 130)
    net_move(det, 160)
    call(det, "scrub", 100)
    rows = {r.kind + r.label: r for r in score_detection(det, RULE)}
    assert rows["scrubmatched"].gap_s == -30.0
    assert rows["scrubmatched"].truth.kind == "status"


def test_scrub_pairs_with_net_move_when_it_comes_first(det):
    status(det, "To Be Confirmed", 300)
    n = net_move(det, 120)
    call(det, "scrub", 100)
    matched = [r for r in score_detection(det, RULE) if r.label == "matched"]
    assert [r.truth for r in matched] == [n]


def test_scrub_with_no_change_is_not_matched(det):
    call(det, "scrub", 100)
    (row,) = score_detection(det, RULE)
    assert row.label == "not_matched"


def test_other_status_changes_are_ignored(det):
    status(det, "Launch Successful", 200)
    status(det, "Go for Launch", 10)
    assert score_detection(det, RULE, deciders=["d1"]) == []


def test_rerun_gives_same_rows_and_new_rule_adds_rows(det):
    status(det, "Launch in Flight", 100)
    status(det, "On Hold", 50)
    call(det, "liftoff", 103)
    first = labels_after(det)
    assert first == labels_after(det)
    assert LiftoffScore.objects.count() == 2
    v1_ids = set(LiftoffScore.objects.values_list("pk", flat=True))
    score_detection(det, "v2")
    assert LiftoffScore.objects.count() == 4
    assert set(LiftoffScore.objects.filter(rule=RULE).values_list("pk", flat=True)) == v1_ids
    assert labels(det, "v2") == first


def test_rerun_after_a_call_arrives_replaces_the_missed_row(det):
    status(det, "Launch in Flight", 100)
    score_detection(det, RULE, deciders=["d1"])
    call(det, "liftoff", 101)
    score_detection(det, RULE)
    assert labels(det) == [("d1", "liftoff", "matched", 1.0)]


def test_deciders_are_scored_apart(det):
    status(det, "Launch in Flight", 100)
    call(det, "liftoff", 98, decider="a")
    call(det, "liftoff", 130, decider="b")
    assert labels_after(det) == [
        ("a", "liftoff", "matched", -2.0),
        ("b", "liftoff", "matched", 30.0),
    ]


def test_second_liftoff_call_is_not_matched(det):
    status(det, "Launch in Flight", 100)
    call(det, "liftoff", 101)
    call(det, "liftoff", 140)
    assert sorted(r.label for r in score_detection(det, RULE)) == ["matched", "not_matched"]


def test_other_detection_is_not_read(det):
    other = LiftoffDetection.objects.create(launch_key="k2", started_at=at(-300))
    status(other, "Launch in Flight", 100)
    call(det, "liftoff", 100)
    (row,) = score_detection(det, RULE)
    assert row.label == "false"


def test_scrub_after_the_change_pairs_with_the_latest_earlier_one(det):
    n = net_move(det, 90)
    call(det, "scrub", 100)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.truth, row.gap_s) == ("matched", n, 10.0)


def test_scrub_at_the_same_second_as_the_change_counts_as_next(det):
    n = net_move(det, 100)
    net_move(det, 150, net_s=7200)
    call(det, "scrub", 100)
    matched = [r for r in score_detection(det, RULE) if r.label == "matched"]
    assert [(r.truth, r.gap_s) for r in matched] == [(n, 0.0)]


# --- Tasks#2176: an early call is false; a NET move in the edit of In Flight is no scrub -----


def test_a_call_252_s_before_in_flight_is_false_not_matched(det):
    status(det, "Launch in Flight", 252, prev=240)
    c = call(det, "liftoff", 0)
    rows = score_detection(det, RULE)
    assert [(r.kind, r.label, r.gap_s, r.call) for r in rows] == [
        ("liftoff", "false", -252.0, c),
        ("liftoff", "missed", None, None),
    ]
    assert rows[1].truth is not None  # the In Flight change that no call matched


def test_a_call_inside_the_limit_still_matches(det):
    status(det, "Launch in Flight", 179)
    c = call(det, "liftoff", 0)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.gap_s, row.call) == ("matched", -179.0, c)


def test_a_call_exactly_at_the_limit_matches(det):
    status(det, "Launch in Flight", 180)
    call(det, "liftoff", 0)
    (row,) = score_detection(det, RULE)
    assert (row.label, row.gap_s) == ("matched", -180.0)


def test_an_early_false_call_and_a_later_call_in_time_give_false_and_matched(det):
    status(det, "Launch in Flight", 300)
    early = call(det, "liftoff", 0)
    later = call(det, "liftoff", 290)
    rows = score_detection(det, RULE)
    assert sorted((r.label, r.call.pk) for r in rows) == sorted(
        [("false", early.pk), ("matched", later.pk)]
    )


def test_in_flight_with_a_net_move_in_the_same_edit_gives_no_scrub_row(det):
    status(det, "Launch in Flight", 200, prev=190)
    net_move(det, 200, net_s=200)
    call(det, "liftoff", 198)
    rows = score_detection(det, RULE)
    assert [(r.kind, r.label) for r in rows] == [("liftoff", "matched")]


def test_a_net_move_a_few_seconds_apart_from_in_flight_is_the_same_edit(det):
    status(det, "Launch in Flight", 200)
    net_move(det, 203, net_s=200)
    call(det, "liftoff", 198)
    assert [(r.kind, r.label) for r in score_detection(det, RULE)] == [("liftoff", "matched")]


def test_a_net_move_minutes_before_in_flight_is_still_a_scrub_change(det):
    status(det, "Launch in Flight", 600)
    net_move(det, 300, net_s=3600)
    call(det, "scrub", 290)
    call(det, "liftoff", 598)
    assert sorted((r.kind, r.label) for r in score_detection(det, RULE)) == [
        ("liftoff", "matched"),
        ("scrub", "matched"),
    ]


def test_a_net_move_with_no_in_flight_is_still_missed_without_a_scrub_call(det):
    net_move(det, 300)
    assert [(r.kind, r.label) for r in score_detection(det, RULE, deciders=["d1"])] == [
        ("scrub", "missed")
    ]
