"""The picture and the reasons of a call, and the replay mark, through the real runner (Tasks#1957).

The scripted launches of ``test_end_to_end.py`` run with a frame feed of stub frames, so a call
has frames to show. The notifier is a stub list. No model call, no network call, no real frame.
"""

from __future__ import annotations

import io
import logging
import re

import pytest
from PIL import Image

from launch_liftoff.engine import runner
from launch_liftoff.engine.evidence import HOLD_SHEET_MAX_BYTES
from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.runner import Witnesses, run_modes_watch
from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.notify import is_replay, retry_event_notification, retry_notification
from launch_liftoff.testing import stub_frame
from tests.engine.test_end_to_end import Launch, called_off, look, scrub_card, sec, stopped

pytestmark = pytest.mark.django_db

STRIP_WIDTH = 4 * 480  # eight frames: two rows of four, 480 pixels each


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


class FedLaunch(Launch):
    """A ``Launch`` whose stream has a frame feed: a frame each second, from 90 s before the
    start on, and a new frame at each step of the clock."""

    def __init__(self, *args, replay=False, end_feed_after=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.replay = replay
        self.end_feed_after = end_feed_after
        self.feed = FrameFeed(keep_s=10_000)
        start = int((self.now - sec(0)).total_seconds())
        for second in range(start - 90, start + 1):
            self.feed.push(stub_frame(sec(second)))

    def sleep(self, seconds):
        super().sleep(seconds)
        self.feed.push(stub_frame(self.now))
        if self.end_feed_after is not None and self.sleeps >= self.end_feed_after:
            self.feed.finish()

    def witnesses(self, ctx):
        return Witnesses(super().witnesses(ctx).factories, self.feed)

    def run(self):
        return run_modes_watch(
            self.spec,
            self.deps,
            clock=lambda: self.now,
            sleep=self.sleep,
            stop=self.stop,
            witnesses=self.witnesses,
            replay=self.replay,
        )


def size_of(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.format == "JPEG"
        return image.size


def liftoff_launch(**kwargs):
    return FedLaunch(-60, {"look": [look(1, True), look(2, True)]}, **kwargs)


# --- The liftoff notice -------------------------------------------------------------------------


def test_a_liftoff_notice_has_the_picture_and_the_reason_of_each_yes_look(live):
    launch = liftoff_launch()

    launch.run()

    (notice,) = launch.sent
    assert size_of(notice.sheet)[0] == STRIP_WIDTH
    assert notice.reasons == ("14:00:01 look yes 0.90", "14:00:02 look yes 0.90")
    assert notice.signals == ("look",)
    assert notice.replay is False
    row = launch.row()
    assert bytes(row.evidence_sheet) == notice.sheet
    assert row.progress["extra"]["reasons"] == list(notice.reasons)


def test_a_retry_of_the_liftoff_notice_sends_the_same_picture_and_lines(live):
    launch = liftoff_launch()
    launch.run()

    assert retry_notification(launch.row().pk, launch.deps) is True

    first, second = launch.sent
    assert second.sheet == first.sheet and second.reasons == first.reasons


def test_a_liftoff_with_no_frame_feed_still_sends_the_lines(live):
    launch = Launch(-60, {"look": [look(1, True), look(2, True)]})  # its stream has no feed

    launch.run()

    (notice,) = launch.sent
    assert notice.sheet is None
    assert notice.reasons == ("14:00:01 look yes 0.90", "14:00:02 look yes 0.90")
    assert launch.row().evidence_sheet is None


def test_a_fault_in_the_evidence_never_stops_the_notice(live, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("no picture today")

    monkeypatch.setattr(runner, "gather", broken)
    launch = liftoff_launch()

    with caplog.at_level(logging.WARNING):
        result = launch.run()

    assert result.outcome == "liftoff"
    (notice,) = launch.sent
    assert notice.sheet is None and notice.reasons == ()
    assert "the evidence of a call was not made: RuntimeError" in caplog.text
    assert "no picture today" not in caplog.text


# --- The replay mark ----------------------------------------------------------------------------


def test_a_replay_marks_the_row_and_every_notice_says_replay(live):
    launch = liftoff_launch(replay=True)

    launch.run()

    row = launch.row()
    assert row.progress["extra"]["replay"] is True
    assert is_replay(row)
    assert [n.replay for n in launch.sent] == [True]
    assert LiftoffDetection.objects.count() == 1


def test_a_live_watch_is_not_marked(live):
    launch = liftoff_launch()

    launch.run()

    assert "replay" not in launch.row().progress["extra"]
    assert not is_replay(launch.row())


# --- The hold and the scrub notice --------------------------------------------------------------


def test_a_hold_notice_has_the_frame_and_the_lines_and_a_retry_sends_the_same(live):
    launch = FedLaunch(-60, {"clock": [stopped(-40)]}, stop_after=25, replay=True)

    launch.run()

    (notice,) = launch.sent
    assert notice.kind == "hold" and notice.replay is True
    assert notice.signals == ("clock",)
    assert notice.reasons == ("13:59:20 clock stopped (the reading is not kept)",)
    assert size_of(notice.sheet)[0] == STRIP_WIDTH
    event = LiftoffEvent.objects.get()

    assert retry_event_notification(event.pk, launch.deps) is True

    again = launch.sent[1]
    assert again.sheet == notice.sheet and again.reasons == notice.reasons
    assert again.replay is True


def test_a_hold_from_the_record_says_so_and_has_a_frame(live):
    from dataclasses import replace

    def spec_over(spec, now):
        return replace(spec, status="Hold") if now >= sec(-20) else spec

    launch = FedLaunch(-60, {}, stop_after=60, spec_over=spec_over)

    launch.run()

    (notice,) = launch.sent
    assert notice.signals == ("from the record",)
    assert len(notice.reasons) == 1
    assert notice.reasons[0].endswith("(from the Launch Library record; no witness saw it)")
    assert notice.sheet is not None


def test_a_scrub_notice_has_the_called_off_words_and_the_card(live):
    script = {"clock": [stopped(-40)], "speech": [called_off(-20)], "text": [scrub_card(-21)]}
    launch = FedLaunch(-60, script)

    launch.run()

    # Tasks#1862: the words give the notice "scrub called, not confirmed"; the card in the same
    # minute is the second signal that makes it final. Both carry the same two lines.
    pending, scrub = launch.sent[1], launch.sent[2]
    assert (pending.kind, scrub.kind) == ("scrub_pending", "scrub")
    assert pending.reasons == ("13:59:40 speech called off",)  # the heard words only
    assert scrub.reasons == ("13:59:39 on-screen scrub card", "13:59:40 speech called off")
    assert size_of(scrub.sheet)[0] == STRIP_WIDTH
    assert bytes(launch.row().evidence_sheet) == scrub.sheet


def test_only_the_newest_hold_keeps_its_picture_on_the_row(live):
    # four holds, each after a count that ran for 25 s: a shorter run is the same hold
    script = {"clock": [stopped(-110), (-105, "moving", {}), stopped(-80), (-75, "moving", {})]}
    script["clock"] += [stopped(-50), (-45, "moving", {}), stopped(-20), (-15, "moving", {})]
    launch = FedLaunch(-120, script, stop_after=120)

    launch.run()

    assert [n.kind for n in launch.sent] == ["hold"] * 4
    extra = launch.row().progress["extra"]
    assert len(extra["hold_sheets"]) == 1  # only the newest hold keeps its picture
    assert len(extra["hold_reasons"]) == 4  # the lines of an old hold stay: they are small


@pytest.fixture
def byte_limits(monkeypatch):
    limits = []
    real = runner.gather

    def spy(*args, **kwargs):
        limits.append(kwargs.get("max_bytes"))
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "gather", spy)
    return limits


def test_a_hold_strip_is_built_under_the_small_bound(live, byte_limits):
    FedLaunch(-60, {"clock": [stopped(-40)]}, stop_after=25).run()

    assert byte_limits == [HOLD_SHEET_MAX_BYTES] and HOLD_SHEET_MAX_BYTES == 200_000


def test_a_liftoff_strip_is_built_under_the_default_bound(live, byte_limits):
    liftoff_launch().run()

    assert byte_limits == [None]  # ``evidence.SHEET_MAX_BYTES``, 900 000 bytes


# --- A notice with no call ----------------------------------------------------------------------


def test_a_no_result_notice_shows_the_last_looks_and_the_newest_frame(live):
    looks = [look(offset, False) for offset in range(-20, -5)]
    launch = FedLaunch(-60, {"look": looks}, end_feed_after=52)

    result = launch.run()

    assert result.outcome == "stream_ended"
    (notice,) = launch.sent
    assert notice.kind == "no_result"
    assert notice.reasons == (
        "13:59:50 look no 0.90",
        "13:59:51 look no 0.90",
        "13:59:52 look no 0.90",  # queued when the limit saw the lost stream, and still taken
    )
    assert size_of(notice.sheet)[0] == STRIP_WIDTH


def test_an_end_that_sends_no_notice_keeps_no_picture(live):
    launch = FedLaunch(-60, {}, stop_after=5)

    launch.run()

    assert launch.sent == []
    assert launch.row().evidence_sheet is None


# --- The log ------------------------------------------------------------------------------------


def test_the_log_tells_the_watch_the_modes_the_call_and_the_end(live, caplog):
    launch = liftoff_launch()

    with caplog.at_level(logging.INFO, logger=runner.__name__):
        launch.run()

    lines = [r.getMessage() for r in caplog.records if r.name == runner.__name__]
    assert "watch start: launch launch-1 attempt 1 in mode PRE_LAUNCH" in lines
    assert any(
        re.fullmatch(
            r"stream bound: launch launch-1 attempt 1, youtube stream, "
            r"witnesses clock,speech,stream_live",
            m,
        )
        for m in lines
    )
    assert any(m.startswith("mode COUNTDOWN from PRE_LAUNCH, cause ") and "/" in m for m in lines)
    assert any(
        m.startswith("mode LIFTOFF_CONFIRMED from COUNTDOWN, cause look/look at ") for m in lines
    )
    assert "mode COUNTDOWN: witnesses running clock,look,speech" in lines
    assert "call liftoff at 2026-12-20T14:00:02+00:00 signals=look" in lines
    (end,) = [m for m in lines if m.startswith("watch end:")]
    assert "launch launch-1 attempt 1 outcome liftoff" in end
    assert re.search(r"\d+ frames, 1 calls, 0 model calls", end)


def test_no_log_line_holds_the_stream_address_or_the_launch_name(live, caplog):
    launch = liftoff_launch()

    with caplog.at_level(logging.DEBUG):
        launch.run()

    assert "example.invalid" not in caplog.text
    assert "Test Launch" not in caplog.text


def test_an_end_reason_with_an_address_is_logged_without_it():
    assert runner._log_text("https://example.invalid/live?x=1 now") == "<address>"
    assert len(runner._log_text("x" * 500)) == runner._LOG_DETAIL_CHARS


def test_a_bare_video_id_in_an_end_reason_is_not_logged():
    secret = "dQw4w9WgXcQ"  # made up: the shape of a bare stream id
    assert secret not in runner._log_text(f"net_moved {secret} refused")
    assert runner._log_text("status_exit:scrubbed extra words") == "status_exit:scrubbed"
    assert runner._log_text("") == ""
