"""purge_evidence, streams_from_vid_urls, lag_note and model_price. ``due_watches`` is tested in
``test_due_watches_modes.py``."""

from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff.models import LiftoffDetection
from launch_liftoff.services import lag_note, model_price, purge_evidence, streams_from_vid_urls
from launch_liftoff.types import VisionReply
from tests.helpers import NET

pytestmark = pytest.mark.django_db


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


# --- model_price (the cost of a reply: the shared meter of the modes engine) ------------------


def test_model_price_is_usd_per_million_tokens_by_model_name(liftoff_settings):
    reply = VisionReply("x", 1_000_000, 1_000_000, "claude-haiku-5-5")
    assert model_price(reply) == Decimal("0.60")  # 0.10 in + 0.50 out
    assert model_price(VisionReply("x", 1000, 100, "claude-sonnet-5-5")) == Decimal("0.003")


def test_model_price_matches_a_dated_model_name_by_its_longest_prefix(liftoff_settings):
    reply = VisionReply("x", 1_000_000, 0, "claude-haiku-5-5-20261201")
    assert model_price(reply) == Decimal("0.10")


def test_model_price_of_an_unknown_model_is_zero(liftoff_settings):
    assert model_price(VisionReply("x", 5000, 5000, "other-model")) == Decimal(0)
