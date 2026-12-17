import dataclasses
from datetime import UTC, datetime

import pytest

from launch_liftoff import errors, types
from launch_liftoff.types import (
    ClockReading,
    Frame,
    LiveCheck,
    Notification,
    Progress,
    notification_kind_for,
)

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


def test_errors_share_a_base():
    for exc in (
        errors.StreamRefused,
        errors.StreamEnded,
        errors.NotLive,
        errors.StreamError,
        errors.VisionError,
        errors.BudgetExceeded,
    ):
        assert issubclass(exc, errors.LiftoffError)


def test_stream_refused_carries_site_and_reason():
    exc = errors.StreamRefused(site="youtube", reason="HTTP 429")
    assert exc.site == "youtube"
    assert exc.reason == "HTTP 429"
    assert "429" in str(exc)


def test_types_reexports_errors():
    assert types.StreamRefused is errors.StreamRefused
    assert types.VisionError is errors.VisionError


def test_notification_kinds_include_hold():
    kinds = types.NotificationKind.__args__
    # ``scrub_pending`` and ``count_resumed`` (Tasks#1862) are notice forms of a hold row.
    assert set(kinds) == {
        "liftoff",
        "scrub",
        "hold",
        "no_result",
        "scrub_pending",
        "count_resumed",
    }


def test_notification_kind_for_outcomes():
    assert notification_kind_for("liftoff") == "liftoff"
    assert notification_kind_for("scrub") == "scrub"
    for outcome in (
        "window_closed",
        "budget",
        "timeout",
        "vision_failed",
        "stream_ended",
        "stream_refused",
    ):
        assert notification_kind_for(outcome) == "no_result"
    for outcome in ("not_live", "net_moved", "host_closed", "disabled", None):
        assert notification_kind_for(outcome) is None


def test_no_outcome_is_hold():
    assert "hold" not in types.OUTCOMES


def test_clock_reading_sign():
    assert ClockReading(seconds=5, text="T+00:00:05").is_plus
    assert ClockReading(seconds=-192, text="T-00:03:12").is_minus
    assert ClockReading(seconds=0, text="T+00:00:00").is_plus


def test_progress_round_trip():
    progress = Progress(mode="close", signals=["scrub_card"], hold={"clock_text": "T-00:03:12"})
    again = Progress.from_dict(progress.to_dict())
    assert again == progress


def test_progress_round_trip_keeps_hold_cards_and_liftoff_calls():
    progress = Progress(
        hold_cards=["2026-12-20T14:00:00+00:00"],
        liftoff_calls=[{"t": "2026-12-20T14:00:05+00:00", "quote": "and liftoff"}],
        hold={"clock_text": "", "since": "2026-12-20T14:00:00+00:00", "quote": "hold"},
    )
    assert Progress.from_dict(progress.to_dict()) == progress
    old = Progress.from_dict({"mode": "close", "tiles": []})  # a row saved before these keys
    assert old.hold_cards == [] and old.liftoff_calls == []


def test_speech_call_defaults():
    call = types.SpeechCall()
    assert not (call.called_off or call.hold or call.resumed or call.lifted_off)


def test_progress_from_empty_and_unknown_keys():
    assert Progress.from_dict(None) == Progress()
    assert Progress.from_dict({"mode": "close", "future_key": 1}).mode == "close"


def test_frames_and_notification_are_plain_data():
    frame = Frame(jpeg=b"x", taken_at=T0)
    assert frame.jpeg == b"x"
    note = Notification(
        kind="hold",
        launch_key="k",
        launch_name="n",
        attempt=1,
        confidence=None,
        event_seen_at=T0,
        stream_kind="youtube",
        lag_note="",
        detail="T-00:03:12",
    )
    assert note.sheet is None
    assert note.detail == "T-00:03:12"
    # The fields of Tasks#1957 come last and have defaults, so a host on the old shape works.
    assert note.reasons == () and note.replay is False
    assert (note.heard, note.speech_verdict, note.speech_note) == ((), "", "")
    assert note.mode_changes == ()  # Tasks#1974: last, with a default
    assert [f.name for f in dataclasses.fields(Notification)][-6:] == [
        "reasons",
        "replay",
        "heard",
        "speech_verdict",
        "speech_note",
        "mode_changes",
    ]


def test_launch_spec_status_is_optional():
    args = {"key": "k", "name": "n", "net": T0, "window_start": T0, "window_end": T0, "open": True}
    assert types.LaunchSpec(**args).status is None  # old callers build without it
    assert types.LaunchSpec(**args, status="Go for Launch").status == "Go for Launch"


def test_live_check_defaults_to_live():
    assert LiveCheck(live=True).status == "live"
    with pytest.raises(AttributeError):
        LiveCheck(live=True).live = False  # frozen
