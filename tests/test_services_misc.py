"""due_watches, purge_evidence, streams_from_vid_urls, lag_note and the transcript path."""

from datetime import timedelta

import pytest

from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import (
    disable_launch,
    due_watches,
    lag_note,
    purge_evidence,
    streams_from_vid_urls,
)
from launch_liftoff.testing import FakeTranscriber
from launch_liftoff.types import AudioClip, Segment, StreamRef
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

YT = StreamRef(kind="youtube", url="https://example.invalid/yt")
X = StreamRef(kind="x", url="https://x.com/i/broadcasts/1")


def spec(**over):
    return Rig(timeline()).spec(**{"streams": (YT,), **over})


def row(key="launch-1", attempt=1, **over):
    fields = {
        "launch_key": key,
        "attempt": attempt,
        "state": "done",
        "started_at": NET - timedelta(hours=2),
        "ended_at": NET - timedelta(hours=1),
    }
    fields.update(over)
    return LiftoffDetection.objects.create(**fields)


NOW = NET - timedelta(minutes=10)


def test_due_when_on_and_inside_the_window(liftoff_settings):
    s = spec()
    assert due_watches([s], NOW) == [s]
    assert due_watches([s], NET - timedelta(minutes=31)) == []  # before LEAD
    assert due_watches([s], NET - timedelta(minutes=30)) == [s]
    assert due_watches([s], s.window_end + timedelta(minutes=30)) == [s]
    assert due_watches([s], s.window_end + timedelta(minutes=31)) == []  # after GRACE


def test_not_due_when_the_module_is_off(liftoff_settings):
    liftoff_settings(ENABLED=False)
    assert due_watches([spec()], NOW) == []


@pytest.mark.parametrize(
    "over",
    [{"open": False}, {"enabled": False}, {"streams": ()}, {"streams": (StreamRef("x", "u"),)}],
)
def test_not_due_for_a_closed_disabled_or_streamless_spec(liftoff_settings, over):
    if over.get("streams") and over["streams"][0].kind == "x":
        liftoff_settings(SITES=["youtube"])  # a site not in SITES is never read
    assert due_watches([spec(**over)], NOW) == []


def test_not_due_for_a_launch_switched_off(liftoff_settings):
    disable_launch("launch-1", "no", "me")
    assert due_watches([spec()], NOW) == []


def test_a_live_lease_blocks_and_an_old_lease_does_not(liftoff_settings):
    s = spec()
    row(state="watching", ended_at=None, lease_until=NOW + timedelta(minutes=2))
    assert due_watches([s], NOW) == []
    assert due_watches([s], NOW + timedelta(minutes=3)) == [s]  # the watch resumes


def test_a_liftoff_row_blocks_every_later_attempt(liftoff_settings):
    row(outcome="liftoff")
    row(attempt=2, outcome="scrub", ended_at=NET - timedelta(days=2))
    assert due_watches([spec()], NOW) == []


@pytest.mark.parametrize(
    "outcome",
    [
        "scrub",
        "net_moved",
        "window_closed",
        "stream_refused",
        "stream_ended",
        "not_live",
        "vision_failed",
        "budget",
        "timeout",
    ],
)
def test_new_attempt_rule_for_each_retryable_outcome(liftoff_settings, outcome):
    s = spec()
    row(outcome=outcome, ended_at=NET - timedelta(minutes=14))
    assert due_watches([s], NOW) == []  # NET is 14 minutes after the row ended
    LiftoffDetection.objects.update(ended_at=NET - timedelta(minutes=15))
    assert due_watches([s], NOW) == [s]


def test_a_row_that_ended_disabled_or_host_closed_allows_a_new_attempt(liftoff_settings):
    row(outcome="disabled", ended_at=NET - timedelta(minutes=1))
    assert due_watches([spec()], NOW) == [spec()]


def test_due_watches_makes_no_stream_call_and_no_row(liftoff_settings):
    due_watches([spec()], NOW)
    assert LiftoffDetection.objects.count() == 0


# --- purge_evidence -------------------------------------------------


def test_purge_evidence_clears_only_old_sheets(liftoff_settings):
    old = row(ended_at=NET - timedelta(days=40), evidence_sheet=b"\xff\xd8old")
    recent = row(key="k2", ended_at=NET - timedelta(days=2), evidence_sheet=b"\xff\xd8new")
    assert purge_evidence(NET - timedelta(days=30)) == 1
    old.refresh_from_db()
    recent.refresh_from_db()
    assert old.evidence_sheet is None
    assert bytes(recent.evidence_sheet) == b"\xff\xd8new"
    assert purge_evidence(timedelta(days=30), now=NET) == 0
    assert purge_evidence(timedelta(days=1), now=NET) == 1


# --- streams_from_vid_urls ------------------------------------------


def test_streams_from_vid_urls_sorts_youtube_first_and_drops_the_rest():
    items = [
        {"url": "https://x.com/i/broadcasts/1yKJdNVQmAPxb", "priority": 1, "title": "X"},
        {"url": "https://www.youtube.com/watch?v=abc", "priority": 2},
        "https://youtu.be/def",
        {"vid_url": "https://twitter.com/spacex/status/123"},
        {"url": "https://x.com/spacex"},  # a profile, not a broadcast
        {"url": "https://example.com/stream"},
        {"url": ""},
        {"title": "no url"},
        None,
        "https://www.youtube.com/watch?v=abc",  # a repeat
        "ftp://youtube.com/x",
    ]
    refs = streams_from_vid_urls(items)
    assert [(r.kind, r.url) for r in refs] == [
        ("youtube", "https://www.youtube.com/watch?v=abc"),
        ("youtube", "https://youtu.be/def"),
        ("x", "https://x.com/i/broadcasts/1yKJdNVQmAPxb"),
        ("x", "https://twitter.com/spacex/status/123"),
    ]
    assert streams_from_vid_urls([]) == []


def test_lag_note_never_gives_a_liftoff_time_to_the_second():
    text = lag_note(NET)
    assert text == "seen on the stream at 14:00:00 UTC; the stream runs behind real time"
    assert "measured lag 25 s" in lag_note(NET, 25.0)
    assert "behind real time" in lag_note(None)


# --- The spoken call (plan 9.1 S3) ----------------------------------


def clip():
    return AudioClip(data=b"RIFF", started_at=NET, duration_s=30.0)


def test_a_scrub_phrase_asks_the_strong_model_and_a_call_with_a_card_gives_a_scrub(
    liftoff_settings,
):
    # The pad shows a scrub card; the speaker says the launch is called off: two signals.
    look = timeline(never_lifts=True, scrub_after=30)
    transcriber = FakeTranscriber([[Segment(0, 5, "we are scrubbing today, stand down")]])
    rig = Rig(look, start_s=-30, end_s=2000, transcriber=transcriber)
    rig.vision.transcript_reply = '{"called_off": true, "quote": "we are scrubbing today"}'
    stream_audio = clip()
    original_open = rig.source.open

    def open_with_audio(ref):
        stream = original_open(ref)
        stream.audio = lambda seconds: stream_audio
        return stream

    rig.source.open = open_with_audio
    result = rig.watch()

    assert result.outcome == "scrub"
    row_ = LiftoffDetection.objects.get()
    assert row_.confidence == "high"
    assert any("called off" in s for s in rig.sent[0].signals)
    assert ("strong", 0) in rig.vision.calls  # the transcript prompt carries no image


def test_a_hypothetical_scrub_phrase_is_not_a_signal(liftoff_settings):
    look = timeline(never_lifts=True)
    transcriber = FakeTranscriber([[Segment(0, 5, "a scrub is possible if the weather turns")]])
    rig = Rig(look, start_s=-30, end_s=200, transcriber=transcriber)
    rig.vision.transcript_reply = '{"called_off": false, "quote": ""}'
    original_open = rig.source.open

    def open_with_audio(ref):
        stream = original_open(ref)
        stream.audio = lambda seconds: clip()
        return stream

    rig.source.open = open_with_audio
    rig.watch()
    assert LiftoffDetection.objects.get().outcome != "scrub"
    assert "scrub" not in rig.kinds
