"""The audio line of a notice: say so when the speech gave no English commentary (Tasks#1973).

A reader must tell "the audio was not understood" (``no English commentary heard``) from "the
audio did not agree" (English words that name another event). All words here are made up.
"""

from datetime import UTC, datetime

import pytest

from launch_liftoff.models import LiftoffDetection, LiftoffEvent
from launch_liftoff.notify import detection_notification, event_notification
from launch_liftoff.phrases import has_english

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)
LINE = "no English commentary heard"

pytestmark = pytest.mark.django_db


def _row(speech, heard=()) -> LiftoffDetection:
    extra = {"svc": {"name": "Test Rocket"}, "speech": list(speech), "heard": list(heard)}
    return LiftoffDetection.objects.create(
        launch_key="k1",
        attempt=1,
        state="done",
        outcome="liftoff",
        started_at=T0,
        event_seen_at=T0,
        progress={"extra": extra},
    )


def _silent(heard):
    return _row(("silent", "heard 2 lines in the last 60 s, none with liftoff words"), heard)


def test_has_english_tells_made_up_english_from_other_text():
    assert has_english("the rocket is on the pad and we are waiting")
    assert has_english("Liftoff.")
    for count in ("10 9 8 7", "3 2 1", "T minus 10", "ignition", "ten, nine, eight"):
        assert has_english(count), count
    assert not has_english("zorp blim quax vrel")
    assert not has_english("абв где жзи клм")
    assert not has_english("")
    for other in ("vamos a la luna", "no hay problema", "Thank you.", "a no on in as"):
        assert not has_english(other), other


def test_speech_that_is_not_english_gives_the_line():
    note = detection_notification(
        _silent(['14:00:01 "абв где жзи"', '14:00:05 "zorp blim"']), "liftoff"
    )
    assert note.speech_verdict == "silent"
    assert note.speech_note.startswith(LINE)


def test_no_words_at_all_but_a_finished_listen_gives_the_line():
    row = _row(("silent", "no speech in the last 60 s"))
    note = detection_notification(row, "liftoff")
    assert note.speech_note.startswith(LINE)
    assert "no speech in the last 60 s" in note.speech_note


def test_english_speech_that_did_not_agree_does_not_give_the_line():
    heard = ['14:00:01 "the vehicle is on the pad and we are waiting for the call"']
    note = detection_notification(_silent(heard), "liftoff")
    assert note.speech_verdict == "silent"
    assert LINE not in note.speech_note
    assert note.speech_note == "heard 2 lines in the last 60 s, none with liftoff words"


def test_english_disagreement_keeps_its_own_note():
    row = _row(
        ("disagrees", "heard hold words 2 s after the frame of the call"), ['14:00:01 "hold"']
    )
    note = detection_notification(row, "liftoff")
    assert note.speech_verdict == "disagrees"
    assert LINE not in note.speech_note


@pytest.mark.parametrize(
    "speech", [("not_run", "the speech witness did not listen"), ("", ""), None]
)
def test_a_watch_with_no_audio_keeps_its_text(speech):
    row = _row(speech or ("", ""))
    note = detection_notification(row, "liftoff")
    assert LINE not in note.speech_note
    assert note.speech_note == (speech[1] if speech else "")
    assert note.speech_verdict == (speech[0] if speech else "")


def test_a_hold_notice_gives_the_line_too():
    detection = _row(("", ""))
    detection.progress["extra"]["hold_speech"] = {"7": ["silent", "no speech in the last 60 s"]}
    detection.progress["extra"]["hold_heard"] = {"7": ['14:00:01 "абв где"']}
    detection.save()
    event = LiftoffEvent.objects.create(
        pk=7, detection=detection, kind="hold", clock_value="T-00:03:12", first_seen_at=T0
    )
    assert event_notification(event).speech_note.startswith(LINE)
