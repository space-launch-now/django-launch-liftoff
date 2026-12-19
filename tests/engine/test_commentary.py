"""What the commentary said around a call, and whether the audio agrees (Tasks#1957).

Every line of speech is made up. A real speech witness runs with a fake transcriber, so the four
verdicts come from the witness's own words and phrase lists, and no model is called.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pytest

from launch_liftoff.engine import runner
from launch_liftoff.engine.commentary import (
    COUNT_AFTER_MARGIN_S,
    HEARD_BACK_S,
    HEARD_CHARS,
    HEARD_LINES,
    HeardLog,
    judge,
)
from launch_liftoff.engine.evidence import gather
from launch_liftoff.engine.pulses import Event, Pulse
from launch_liftoff.engine.speech_read import HeardWord
from launch_liftoff.engine.witnesses.speech import SpeechWitness
from launch_liftoff.testing import FakeLanguageTranscriber, FakeTranscriber, RecordedVision
from launch_liftoff.types import (
    LANGUAGE_ENGLISH,
    LANGUAGE_NOT_ENGLISH,
    AudioClip,
    Segment,
    SpokenLanguage,
)
from tests.engine.test_end_to_end import look
from tests.engine.test_runner_evidence import FedLaunch
from tests.helpers import NET, at


def say(text, start, gap=0.5):
    """Made-up words, one each ``gap`` seconds from ``start`` seconds after NET."""
    return [
        HeardWord(at(start + i * gap), at(start + i * gap + 0.4), word)
        for i, word in enumerate(text.split())
    ]


def speech_event(seq, kind, value, offset):
    return Event(Pulse("speech", kind, value, at(offset), at(offset)), seq)


# --- The verdicts -------------------------------------------------------------------------------


def test_liftoff_words_near_a_liftoff_agree():
    said = judge("liftoff", at(10), say("and liftoff of the rocket", 12), [], ran=True)

    assert said.verdict == "agrees"
    assert said.note == "heard liftoff words 2 s after the frame of the call"
    assert said.heard == ('14:00:12 "and liftoff of the rocket"',)


def test_hold_words_near_a_liftoff_disagree():
    said = judge("liftoff", at(10), say("we are in a hold", 8), [], ran=True)

    assert said.verdict == "disagrees"
    assert said.note == "heard hold words 2 s before the frame of the call, not liftoff words"


def test_the_newest_of_two_opposite_signals_wins():
    words = say("we are in a hold", 2) + say("and liftoff", 9)

    assert judge("liftoff", at(10), words, [], ran=True).verdict == "agrees"


def test_speech_that_names_nothing_about_the_call_is_silent():
    said = judge("liftoff", at(10), say("good evening everyone", 5), [], ran=True)

    assert said.verdict == "silent"
    assert said.note == "heard 1 lines in the last 60 s, none with liftoff words"
    assert judge("liftoff", at(10), [], [], ran=True).note == "no speech in the last 60 s"


def test_a_witness_that_never_listened_is_not_run():
    said = judge("liftoff", at(10), [], [], ran=False)

    assert said.verdict == "not_run" and said.heard == ()
    assert "recording with no sound" in said.note


def test_words_outside_the_window_do_not_count():
    assert judge("liftoff", at(40), say("and liftoff", 10), [], ran=True).verdict == "silent"
    assert judge("liftoff", at(10), say("and liftoff", 30), [], ran=True).verdict == "silent"


def test_a_hold_read_of_the_speech_witness_agrees_with_a_hold():
    read = speech_event(1, "read", {"hold": True, "quote": "x"}, 9)

    assert judge("hold", at(10), [], [read], ran=True).verdict == "agrees"


def test_liftoff_words_or_a_count_running_on_after_a_hold_disagree():
    liftoff = judge("hold", at(10), say("and liftoff", 11), [], ran=True)
    counting = judge("hold", at(10), [], [speech_event(1, "countdown", {}, 16)], ran=True)
    before = judge("hold", at(10), [], [speech_event(1, "countdown", {}, 7)], ran=True)

    assert liftoff.verdict == "disagrees"
    assert counting.verdict == "disagrees"
    assert counting.note == "heard a spoken count 6 s after the frame of the call, not hold words"
    assert before.verdict == "silent"  # a count before the hold is the count that stopped


def test_a_scrub_agrees_with_called_off_words_and_a_resume_disagrees():
    called = speech_event(1, "read", {"called_off": True, "quote": "x"}, 10)
    resumed = speech_event(1, "read", {"resumed": True, "quote": "x"}, 11)

    assert judge("scrub", at(10), say("we are standing down", 10), [], ran=True).verdict == "agrees"
    assert judge("scrub", at(10), [], [called], ran=True).verdict == "agrees"
    assert judge("scrub", at(10), [], [resumed], ran=True).verdict == "disagrees"


def test_a_notice_with_no_call_disagrees_when_the_commentary_names_an_event():
    named = judge(None, None, say("and liftoff", 100), [], ran=True)
    quiet = judge(None, None, say("good evening", 100), [], ran=True)

    assert named.verdict == "disagrees"
    assert named.note == "heard liftoff words at 14:01:40 but the watch made no call"
    assert quiet.verdict == "silent"
    assert judge(None, None, [], [], ran=False).verdict == "not_run"


def test_the_heard_lines_are_capped_in_count_age_and_length():
    words = []
    for n in range(10):  # ten lines, 2 s apart in time, a pause between each
        words += say(f"line number {n}", 0 + n * 3)
    words += say("old words " + "w" * 400, -200)
    words += say("x" * 400, 25)

    said = judge("liftoff", at(26), words, [], ran=True)

    assert len(said.heard) == HEARD_LINES
    assert all(len(line) <= HEARD_CHARS for line in said.heard)
    assert said.heard[-1].endswith('..."')
    assert not any("old words" in line for line in said.heard)
    assert at(26) - at(-200) > timedelta(seconds=HEARD_BACK_S)


# --- The truth table after the review (Tasks#1957, fix round) -------------------------------------


def test_a_listen_that_failed_is_not_run_and_says_so():
    errors = [speech_event(n, "audio_error", {"error": "OSError"}, n) for n in range(1, 4)]

    said = judge("liftoff", at(10), [], errors, ran=False)

    assert said.verdict == "not_run"
    assert said.note == "the speech witness's listen failed (an audio error)"


def test_an_error_after_a_good_listen_does_not_undo_it():
    errors = [speech_event(1, "audio_error", {"error": "OSError"}, 5)]

    assert judge("liftoff", at(10), [], errors, ran=True).verdict == "silent"


def test_a_later_resume_or_count_cancels_earlier_hold_words_for_a_liftoff():
    hold_words = say("we are in a hold", 0)
    resumed = [speech_event(1, "read", {"resumed": True, "quote": "x"}, 4)]
    counting = [speech_event(1, "countdown", {}, 4)]
    earlier_count = [speech_event(1, "countdown", {}, -2)]

    assert judge("liftoff", at(10), hold_words, resumed, ran=True).verdict == "silent"
    assert judge("liftoff", at(10), hold_words, counting, ran=True).verdict == "silent"
    assert judge("liftoff", at(10), hold_words, earlier_count, ran=True).verdict == "disagrees"
    assert judge("liftoff", at(10), say("scrub", 0), counting, ran=True).verdict == "silent"


def test_a_count_just_after_the_frame_of_a_hold_is_the_same_moment_heard_late():
    near = [speech_event(1, "countdown", {}, 11.5)]
    far = [speech_event(1, "countdown", {}, 10 + COUNT_AFTER_MARGIN_S)]

    assert judge("hold", at(10), [], near, ran=True).verdict == "silent"
    assert judge("hold", at(10), [], far, ran=True).verdict == "disagrees"
    assert COUNT_AFTER_MARGIN_S == 5.0


def test_scrub_words_during_a_hold_disagree():
    said = judge("hold", at(10), say("we are standing down", 10), [], ran=True)

    assert said.verdict == "disagrees"
    assert said.note == "heard scrub words at the frame of the call, not hold words"


def test_liftoff_words_four_seconds_either_side_of_the_frame_agree():
    for offset in (6, 14):
        said = judge("liftoff", at(10), say("and liftoff", offset), [], ran=True)
        assert said.verdict == "agrees", offset


def test_early_liftoff_talk_does_not_agree_but_talk_at_the_call_does():
    # The call is at offset 20. The words are made-up lines; "liftoff" is in a bare sentence.
    early = "ten seconds to liftoff, we are go"
    for offset, verdict in ((6, "silent"), (12, "silent"), (15, "agrees"), (23, "agrees")):
        said = judge("liftoff", at(20), say(early, offset), [], ran=True)
        assert said.verdict == verdict, offset
    both = say(early, 6) + say(early, 12)
    assert judge("liftoff", at(20), both, [], ran=True).verdict == "silent"


def test_early_words_still_disagree_over_the_longer_window():
    said = judge("liftoff", at(20), say("we are in a hold", 6), [], ran=True)  # 14 s before
    assert said.verdict == "disagrees"


@pytest.mark.parametrize(
    ("kind", "words"),
    [("hold", "we are in a hold"), ("scrub", "the launch is scrubbed")],
)
def test_the_short_agree_window_holds_for_hold_and_scrub_too(kind, words):
    assert judge(kind, at(20), say(words, 6), [], ran=True).verdict == "silent"  # 14 s before
    assert judge(kind, at(20), say(words, 15), [], ran=True).verdict == "agrees"  # 5 s before
    assert judge(kind, at(20), say(words, 23), [], ran=True).verdict == "agrees"  # 3 s after


# --- The log ------------------------------------------------------------------------------------


def test_the_log_merges_the_snapshots_and_tells_whether_the_witness_listened():
    log = HeardLog()
    assert log.snapshot() == ([], False, None)

    log.set([])  # a listen that heard nothing still counts as a listen
    assert log.snapshot() == ([], True, None)
    log.set(say("one to", 0))
    log.set(say("one two three", 0))  # a later snapshot replaces the span it covers

    words, ran, _ = log.snapshot()
    assert ran and [w.text for w in words] == ["one", "two", "three"]
    log.set(say("late", 10))
    assert [w.text for w in log.snapshot()[0]] == ["one", "two", "three", "late"]
    log.set(say("much later", 1000))
    assert [w.text for w in log.snapshot()[0]] == ["much", "later"]  # 150 s behind is gone


def test_the_log_keeps_the_newest_end_of_the_audio_heard():
    log = HeardLog()

    log.set([], at(20))
    log.set(say("one", 0), at(30))
    log.set([], at(25))  # an older end does not take the newer one back
    log.set([])

    assert log.snapshot()[2] == at(30)


# --- The silent note says what was heard (Tasks#2029) -------------------------------------------

NOT_HEARD = "the audio was not heard in the last 60 s"


def test_a_line_that_starts_before_and_ends_inside_the_last_minute_counts():
    words = say("good evening everyone from the pad tonight friends", -52, gap=0.9)

    said = judge("liftoff", at(10), words, [], ran=True)

    assert words[0].start < at(-50) < words[-1].end
    assert said.note == "heard 1 lines in the last 60 s, none with liftoff words"


def test_a_line_that_ends_before_the_last_minute_does_not_count():
    said = judge("liftoff", at(10), say("good evening", -55), [], ran=True)

    assert said.note == "no speech in the last 60 s"


@pytest.mark.parametrize("words", [[], say("good evening", 30)], ids=["no words", "old words"])
def test_audio_last_read_a_minute_before_the_call_is_not_no_speech(words):
    said = judge("liftoff", at(100), words, [], ran=True, heard_to=at(40))

    assert said.verdict == "silent"
    assert said.note == NOT_HEARD


@pytest.mark.parametrize(
    ("unheard", "note"),
    [
        (19, "no speech in the last 60 s"),
        (20, "no speech in the audio heard in the last 60 s; the last 20 s were not heard"),
        (59.6, "no speech in the audio heard in the last 60 s; the last 59 s were not heard"),
        (60, NOT_HEARD),
    ],
)
def test_the_silent_note_says_how_much_of_the_end_was_not_heard(unheard, note):
    said = judge("liftoff", at(100), [], [], ran=True, heard_to=at(100 - unheard))

    assert said.note == note


@pytest.mark.parametrize(("unheard", "suffix"), [(19, ""), (20, "; the last 20 s were not heard")])
def test_the_note_with_lines_says_how_much_of_the_end_was_not_heard(unheard, suffix):
    words = say("good evening", 60)

    said = judge("liftoff", at(100), words, [], ran=True, heard_to=at(100 - unheard))

    assert said.note == f"heard 1 lines in the last 60 s, none with liftoff words{suffix}"


@pytest.mark.parametrize(
    ("words", "heard_to", "note"),
    [
        (say("good evening", 0), 10, NOT_HEARD),
        ([], 10, NOT_HEARD),
        (
            say("good evening", 60),
            75,
            "heard 1 lines in the last 60 s, none about an event; the last 25 s were not heard",
        ),
        ([], 75, "no speech in the audio heard in the last 60 s; the last 25 s were not heard"),
        (say("good evening", 0), 99, "no speech in the last 60 s"),
    ],
)
def test_a_notice_with_no_call_measures_the_silent_note_from_now(words, heard_to, note):
    said = judge(None, None, words, [], ran=True, heard_to=at(heard_to), now=at(100))

    assert said.verdict == "silent"
    assert said.note == note


def test_gather_hands_the_end_of_the_audio_and_now_to_the_judge():
    call = gather("liftoff", at(100), ("look",), [], [], speech_ran=True, heard_to=at(30))
    end = gather(None, None, (), [], [], speech_ran=True, heard_to=at(30), now=at(100))

    assert call.speech_note == end.speech_note == NOT_HEARD


# --- The four verdicts with a real speech witness and a fake transcriber -------------------------


def listen(lines, *, audio=True):
    """Run one listen of a real ``SpeechWitness`` at NET and return its ``HeardLog`` and pulses."""
    log, out = HeardLog(), []
    clip = AudioClip(b"", NET - timedelta(seconds=30), 30.0, encoding="none")
    segments = [Segment(30 + start, 30 + start + 2, text) for start, text in lines]
    witness = SpeechWitness(
        (lambda seconds: clip) if audio else (lambda seconds: None),
        FakeTranscriber([segments]),
        RecordedVision(["not json"] * 5),
        now=lambda: NET,
        spawn=lambda task: task(),
        on_heard=log.set,
    )
    witness.step(out.append)
    return log, out


@pytest.mark.parametrize(
    ("lines", "audio", "verdict"),
    [
        ([(-3, "and we have liftoff")], True, "agrees"),
        ([(-12, "we are in a hold")], True, "disagrees"),
        ([(-12, "good evening from the pad")], True, "silent"),
        ([], False, "not_run"),
    ],
)
def test_the_four_verdicts_from_a_real_speech_witness(lines, audio, verdict):
    log, pulses = listen(lines, audio=audio)
    words, ran, _ = log.snapshot()

    said = judge("liftoff", NET, words, [Event(p, n + 1) for n, p in enumerate(pulses)], ran=ran)

    assert said.verdict == verdict
    assert bool(said.heard) == (verdict != "not_run")


# --- Through the runner -------------------------------------------------------------------------


class SpokenLaunch(FedLaunch):
    """A launch whose speech witness hands the log some made-up words."""

    def __init__(self, *args, words=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.words = words
        self.on_heard = None

    def witnesses(self, ctx):
        self.on_heard = ctx.on_heard
        return super().witnesses(ctx)

    def sleep(self, seconds):
        if self.words is not None and self.on_heard is not None:
            self.on_heard(self.words)
            self.words = None
        super().sleep(seconds)


def test_a_liftoff_notice_carries_the_commentary_and_a_retry_sends_the_same(liftoff_settings):
    from launch_liftoff.notify import retry_notification

    launch = SpokenLaunch(
        -60,
        {"look": [look(1, True), look(2, True)]},
        words=say("and liftoff of the rocket", 1),
    )

    launch.run()

    (notice,) = launch.sent
    assert notice.speech_verdict == "agrees"
    assert notice.speech_note == "heard liftoff words 1 s before the frame of the call"
    assert notice.heard == ('14:00:01 "and liftoff of the rocket"',)
    extra = launch.row().progress["extra"]
    assert extra["heard"] == list(notice.heard)
    assert extra["speech"] == [notice.speech_verdict, notice.speech_note]

    assert retry_notification(launch.row().pk, launch.deps) is True
    again = launch.sent[1]
    assert (again.heard, again.speech_verdict, again.speech_note) == (
        notice.heard,
        notice.speech_verdict,
        notice.speech_note,
    )


def test_a_watch_with_no_speech_witness_says_not_run_and_logs_one_verdict_line(
    liftoff_settings, caplog
):
    launch = FedLaunch(-60, {"look": [look(1, True), look(2, True)]})

    with caplog.at_level(logging.INFO, logger=runner.__name__):
        launch.run()

    (notice,) = launch.sent
    assert notice.speech_verdict == "not_run" and notice.heard == ()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("speech ")]
    assert len(lines) == 1 and lines[0].startswith("speech not_run at the liftoff: ")


def test_a_hold_notice_keeps_its_commentary_for_a_retry(liftoff_settings):
    from launch_liftoff.models import LiftoffEvent
    from launch_liftoff.notify import retry_event_notification

    launch = SpokenLaunch(
        -60,
        {"clock": [(-40, "stopped", {})]},
        words=say("we are in a hold", -41),
        stop_after=25,
    )

    launch.run()

    (notice,) = launch.sent
    assert notice.kind == "hold"
    assert notice.speech_verdict == "agrees"
    assert notice.heard == ('13:59:19 "we are in a hold"',)
    assert retry_event_notification(LiftoffEvent.objects.get().pk, launch.deps) is True
    assert launch.sent[1].heard == notice.heard
    assert launch.sent[1].speech_verdict == "agrees"


class DeafLaunch(SpokenLaunch):
    """A ``SpokenLaunch`` whose speech witness read its audio to ``heard_to`` and no further."""

    def __init__(self, *args, heard_to, **kwargs):
        super().__init__(*args, **kwargs)
        self.heard_to = heard_to

    def sleep(self, seconds):
        if self.words is not None and self.on_heard is not None:
            self.on_heard(self.words, self.heard_to)
            self.words = None
        FedLaunch.sleep(self, seconds)


def test_a_call_notice_says_that_the_audio_was_not_heard(liftoff_settings):
    launch = DeafLaunch(-60, {"look": [look(1, True), look(2, True)]}, words=[], heard_to=at(-70))

    launch.run()

    (notice,) = launch.sent
    assert notice.speech_note == NOT_HEARD


def test_a_no_result_notice_measures_the_audio_heard_from_now(liftoff_settings):
    # The newest word and the end of the audio are the same: only the clock of the end of the
    # watch shows that the audio stopped long before.
    words = say("good evening everyone", -80)
    launch = DeafLaunch(
        -60,
        {"look": [look(offset, False) for offset in range(-20, -5)]},
        words=words,
        heard_to=words[-1].end,
        end_feed_after=52,
    )

    launch.run()

    (notice,) = launch.sent
    assert notice.kind == "no_result"
    assert launch.now - words[-1].end >= timedelta(seconds=60)
    assert notice.speech_note == NOT_HEARD


def test_a_fault_in_on_heard_never_stops_the_listening(caplog):
    def broken(words, heard_to):
        raise RuntimeError("no log today")

    clip = AudioClip(b"", NET - timedelta(seconds=30), 30.0, encoding="none")
    witness = SpeechWitness(
        lambda seconds: clip,
        FakeTranscriber([[Segment(20, 22, "one two")]]),
        RecordedVision([]),
        now=lambda: NET,
        spawn=lambda task: task(),
        on_heard=broken,
    )
    out = []

    with caplog.at_level(logging.WARNING):
        witness.step(out.append)

    assert "speech on_heard failed: RuntimeError" in caplog.text
    assert "no log today" not in caplog.text


# --- The language of the commentary (Tasks#1973) ------------------------------------------------


class LanguageLaunch(SpokenLaunch):
    """A ``SpokenLaunch`` whose speech witness also reports a language verdict."""

    def __init__(self, *args, language=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.language = language
        self.on_language = None

    def witnesses(self, ctx):
        self.on_language = ctx.on_language
        return super().witnesses(ctx)

    def sleep(self, seconds):
        if self.language is not None and self.on_language is not None:
            self.on_language(self.language)
            self.language = None
        super().sleep(seconds)


NOT_ENGLISH = SpokenLanguage(LANGUAGE_NOT_ENGLISH, "zh")


def language_witness(transcriber, told):
    clip = AudioClip(b"", NET - timedelta(seconds=30), 30.0, encoding="none")
    return SpeechWitness(
        lambda seconds: clip,
        transcriber,
        RecordedVision([]),
        now=lambda: NET,
        spawn=lambda task: task(),
        on_language=told.append,
    )


def test_the_witness_reports_a_language_verdict_once_when_it_changes():
    told = []
    transcriber = FakeLanguageTranscriber(
        [[Segment(20, 22, "one two")]], [SpokenLanguage(), NOT_ENGLISH]
    )
    witness = language_witness(transcriber, told)

    witness.step(lambda pulse: None)
    assert told == []
    witness.step(lambda pulse: None)
    witness.step(lambda pulse: None)

    assert told == [NOT_ENGLISH]
    assert len(transcriber.asked) == 3


def test_a_transcriber_without_a_language_gives_unknown_and_no_log_line(caplog):
    told = []
    witness = language_witness(FakeTranscriber([[Segment(20, 22, "one two")]]), told)

    with caplog.at_level(logging.DEBUG):
        for _ in range(3):
            witness.step(lambda pulse: None)

    assert told == []
    assert [r for r in caplog.records if "language" in r.getMessage()] == []


def test_a_fault_in_the_language_verdict_never_stops_the_listening(caplog):
    class Broken(FakeTranscriber):
        def spoken_language(self, stream=None):
            raise RuntimeError("no verdict today")

    told, out = [], []
    witness = language_witness(Broken([[Segment(20, 22, "one two")]]), told)

    with caplog.at_level(logging.WARNING):
        witness.step(out.append)

    assert "speech language verdict failed: RuntimeError" in caplog.text
    assert "no verdict today" not in caplog.text and told == []


def test_a_silent_audio_verdict_with_another_language_says_so_in_the_notice(liftoff_settings):
    launch = LanguageLaunch(
        -60,
        {"look": [look(1, True), look(2, True)]},
        words=say("good evening everyone", 1),
        language=NOT_ENGLISH,
    )

    launch.run()

    (notice,) = launch.sent
    assert notice.speech_verdict == "silent"
    assert notice.speech_note == "commentary is not English (Chinese)"
    assert launch.row().progress["extra"]["speech"] == [
        "silent",
        "commentary is not English (Chinese)",
    ]


@pytest.mark.parametrize(
    ("words", "language", "verdict"),
    [
        (say("and liftoff of the rocket", 1), NOT_ENGLISH, "agrees"),
        (say("good evening everyone", 1), SpokenLanguage(LANGUAGE_ENGLISH, "en"), "silent"),
        (say("good evening everyone", 1), SpokenLanguage(), "silent"),
        (say("good evening everyone", 1), None, "silent"),
    ],
)
def test_any_other_case_keeps_the_notice_note(liftoff_settings, words, language, verdict):
    launch = LanguageLaunch(
        -60, {"look": [look(1, True), look(2, True)]}, words=words, language=language
    )

    launch.run()

    (notice,) = launch.sent
    assert notice.speech_verdict == verdict
    assert notice.speech_note.startswith("heard") and "not English" not in notice.speech_note
