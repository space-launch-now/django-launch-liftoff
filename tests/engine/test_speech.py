"""The speech witness (build unit U13). Every word below is hand-written; no model is called."""

import ast
import inspect
import json
import logging
import threading
from datetime import timedelta

import pytest

from launch_liftoff.engine.intake import Intake
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import said_at
from launch_liftoff.engine.registry import WitnessRegistry
from launch_liftoff.engine.speech_read import (
    READ_ERROR_KIND,
    HeardWord,
    SpeechReader,
    find_quote_span,
    transcript_lines,
)
from launch_liftoff.engine.witness import WitnessGroup
from launch_liftoff.engine.witnesses import speech
from launch_liftoff.engine.witnesses.speech import (
    AUDIO_ERROR_KIND,
    CLIP_S,
    COUNTDOWN_KIND,
    LAST_READ_WAIT_S,
    SPEECH,
    ReadTrigger,
    SpeechWitness,
    find_countdowns,
    speech_factory,
    words_from_segments,
)
from launch_liftoff.errors import StreamEnded, VisionError
from launch_liftoff.phrases import speech_triggers
from launch_liftoff.priority import is_first_in_line
from launch_liftoff.prompts import transcript_prompt
from launch_liftoff.store import LEASE_MIN_S
from launch_liftoff.testing import RecordedVision
from launch_liftoff.types import AudioClip, Segment, Word
from tests.helpers import NET, at

NOW = at(0)


def say(text: str, start: float, gap: float = 0.6, length: float = 0.4) -> list[HeardWord]:
    """Hand-written words, one every ``gap`` seconds from ``start`` seconds after NET."""
    return [
        HeardWord(at(start + i * gap), at(start + i * gap + length), word)
        for i, word in enumerate(text.split())
    ]


def json_reply(**fields) -> str:
    """A hand-written model reply: every flag false unless set."""
    base = {"lifted_off": False, "called_off": False, "hold": False, "resumed": False}
    base.update(fields)
    return json.dumps(base)


# --- the count of single seconds (D19) ---------------------------------------------------


def count_of(text: str, start: float = 0.0, gap: float = 1.0):
    return [[n for n, _ in run] for run in find_countdowns(say(text, start, gap))]


def test_ten_nine_eight_is_a_count():
    assert count_of("ten, nine, eight,") == [[10, 9, 8]]


def test_digits_count_too_and_the_count_may_run_to_zero():
    assert count_of("5 4 3 2 1 zero") == [[5, 4, 3, 2, 1, 0]]


def test_a_t_minus_phrase_is_never_a_count():
    assert count_of("T minus nine minutes") == []
    assert count_of("T-minus 9 minutes and counting") == []
    assert count_of("t minus nine, eight, seven minutes") == []  # "nine" follows "minus"


def test_a_number_before_a_unit_of_time_does_not_count():
    assert count_of("ten seconds nine seconds eight seconds") == []


def test_numbers_must_fall_by_one_and_start_at_ten_or_less():
    assert count_of("ten nine seven") == []
    assert count_of("eight nine ten") == []
    assert count_of("12 11 10 9") == []  # a run needs three from ten or less: only 10, 9 here


def test_a_word_between_the_numbers_ends_the_run():
    assert count_of("ten nine and eight") == []


def test_each_number_must_be_within_four_seconds_of_the_one_before():
    assert count_of("ten nine eight", gap=4.0) == [[10, 9, 8]]
    assert count_of("ten nine eight", gap=4.5) == []


def test_two_counts_are_two_runs():
    words = say("three two one", 0, 1.0) + say("three two one", 30, 1.0)
    assert len(find_countdowns(words)) == 2


def test_t_minus_then_a_real_count_keeps_only_the_real_count():
    runs = count_of("T minus 10 nine eight seven")
    assert runs == [[9, 8, 7]]  # "10" follows "minus"; the rest is a count of seconds heard


# --- the words of a transcript ------------------------------------------------------------


def clip(started: float = 0.0, seconds: float = 30.0) -> AudioClip:
    return AudioClip(data=b"", started_at=at(started), duration_s=seconds)


def test_words_get_the_clip_start_plus_their_offset():
    seg = Segment(0, 2, "ten nine", words=(Word(0.5, 0.9, " ten"), Word(1.2, 1.6, "nine")))
    words = words_from_segments(clip(10), [seg])
    assert [(w.text, w.start, w.end) for w in words] == [
        ("ten", at(10.5), at(10.9)),
        ("nine", at(11.2), at(11.6)),
    ]


def test_a_segment_with_no_word_times_spreads_its_words_over_the_segment():
    words = words_from_segments(clip(0), [Segment(4, 8, "hold hold hold hold")])
    assert [w.start for w in words] == [at(4), at(5), at(6), at(7)]
    assert words[-1].end == at(8)


# --- the witness --------------------------------------------------------------------------


class Script:
    """An audio source and a transcriber in one: each call hands out the next list of words."""

    def __init__(self, *chunks: list[HeardWord]):
        self.chunks = list(chunks)
        self.asked: list[float] = []

    def audio(self, seconds: float):
        self.asked.append(seconds)
        return clip(0)

    def transcribe(self, _clip: AudioClip, *, stream=None) -> list[Segment]:
        chunk = self.chunks.pop(0) if self.chunks else []
        return [
            Segment(
                (w.start - NET).total_seconds(),
                (w.end - NET).total_seconds(),
                w.text,
                words=(
                    Word((w.start - NET).total_seconds(), (w.end - NET).total_seconds(), w.text),
                ),
            )
            for w in chunk
        ]


class Clock:
    def __init__(self, seconds: float = 100.0):
        self.seconds = seconds

    def __call__(self):
        return at(self.seconds)


def make(script: Script, vision=None, clock=None, **kw):
    out: list = []
    clock = clock or Clock()
    kw.setdefault("spawn", lambda task: task())
    witness = SpeechWitness(script.audio, script, vision or RecordedVision([]), now=clock, **kw)
    return witness, out, clock


def step(witness, out, clock=None, advance: float = 0.0):
    if clock is not None:
        clock.seconds += advance
    witness.step(out.append)


def kinds(out):
    return [p.kind for p in out]


def test_each_listen_asks_for_the_clip_length_whatever_the_speech_chunk():
    script = Script()
    witness, out, _ = make(script, params=EngineParams(speech_chunk_s=8.0))
    step(witness, out)
    assert script.asked == [CLIP_S]


def test_an_explicit_clip_s_wins_over_the_default():
    script = Script()
    witness, out, _ = make(script, clip_s=12.0)
    step(witness, out)
    assert script.asked == [12.0]


def test_ten_nine_eight_gives_a_countdown_pulse_timed_at_the_third_number():
    script = Script(say("ten, nine, eight,", 90, 1.0))
    witness, out, _ = make(script)
    step(witness, out)
    assert kinds(out) == [COUNTDOWN_KIND]
    pulse = out[0]
    assert pulse.witness == SPEECH
    assert pulse.value == {"numbers": [10, 9, 8], "quote": "ten, nine, eight,"}
    assert pulse.frame_at == at(92)
    assert pulse.arrived_at == at(100)


def test_t_minus_nine_minutes_gives_no_countdown_pulse():
    witness, out, _ = make(Script(say("T minus nine minutes", 90, 1.0)))
    step(witness, out)
    assert out == []


def test_a_count_split_over_two_clips_is_heard_once_and_the_overlap_gives_no_second_pulse():
    first = say("ten nine", 90, 1.0)
    # the next clip overlaps: it gives "nine" again, with a time that is a little off
    second = [HeardWord(at(91.1), at(91.5), "nine")] + say("eight seven six", 92, 1.0)
    witness, out, clock = make(Script(first, second, say("five", 95, 1.0)))
    step(witness, out)
    assert out == []
    step(witness, out, clock, 5)
    assert kinds(out) == [COUNTDOWN_KIND]
    assert out[0].value["numbers"] == [10, 9, 8]
    step(witness, out, clock, 5)  # the same run grows: no second pulse
    assert kinds(out) == [COUNTDOWN_KIND]


def test_a_second_count_later_gives_a_second_pulse():
    witness, out, clock = make(Script(say("three two one", 90, 1.0), say("three two one", 96, 1.0)))
    step(witness, out)
    step(witness, out, clock, 6)
    assert kinds(out) == [COUNTDOWN_KIND, COUNTDOWN_KIND]
    assert out[1].frame_at > out[0].frame_at


def test_a_hedge_with_a_model_that_says_called_off_false_gives_no_scrub_pulse():
    words = say("if the launch is called off a backup window is tomorrow", 90, 0.5)
    vision = RecordedVision([json_reply(called_off=False)])
    witness, out, _ = make(Script(words), vision)
    step(witness, out)
    assert len(vision.calls) == 1  # "called off" started a read
    assert "backup window is tomorrow" in vision.calls[0]["prompt"]
    assert vision.calls[0]["tier"] == "strong"
    assert out == []


def test_hold_hold_hold_with_a_model_that_says_hold_gives_a_hold_pulse_at_those_words():
    words = say("we are on the pad", 80, 0.5) + say("Hold, hold, hold", 95, 0.7)
    vision = RecordedVision([json_reply(hold=True, hold_quote="Hold, hold, hold")])
    witness, out, _ = make(Script(words), vision)
    step(witness, out)
    assert kinds(out) == ["read"]
    pulse = out[0]
    assert pulse.witness == SPEECH
    assert said_at(pulse) == at(95)  # the time of those words, not of the read
    assert pulse.frame_at == at(100)  # stamped when the reply is handled (Tasks#1862)
    assert pulse.arrived_at == at(100)
    assert pulse.value == {
        "hold": True,
        "resumed": False,
        "called_off": False,
        "quote": "Hold, hold, hold",
        "quote_start": at(95).isoformat(),
        "read_at": at(100).isoformat(),
        "placed": True,
        "quote_end": at(96.8).isoformat(),  # the end of the quoted words (Tasks#1862)
    }


def test_a_model_error_gives_a_read_error_pulse():
    vision = RecordedVision([VisionError("the model is down")])
    witness, out, _ = make(Script(say("hold hold hold", 95, 0.7)), vision)
    step(witness, out)
    assert kinds(out) == [READ_ERROR_KIND]
    assert out[0].value == {"error": "VisionError", "message": "the model is down"}
    assert out[0].frame_at == out[0].arrived_at == at(100)


def test_a_reply_that_is_not_a_read_gives_a_read_error_pulse():
    vision = RecordedVision(["I cannot say."])
    witness, out, _ = make(Script(say("hold hold hold", 95, 0.7)), vision)
    step(witness, out)
    assert kinds(out) == [READ_ERROR_KIND]


def test_lifted_off_never_becomes_a_pulse():
    both = json_reply(lifted_off=True, lifted_quote="and liftoff", hold=True, hold_quote="hold")
    reader = SpeechReader(
        RecordedVision([both, json_reply(lifted_off=True, lifted_quote="liftoff")])
    )
    words = say("and liftoff", 95, 0.5) + say("hold", 97, 0.5)
    pulses = reader.read(words, NOW + timedelta(seconds=100))
    assert [p.value["hold"] for p in pulses] == [True]  # only the hold; no liftoff key anywhere
    assert all("lifted_off" not in p.value for p in pulses)
    assert reader.read(words, NOW + timedelta(seconds=101)) == []
    assert not any("lift" in p.kind for p in pulses)


def test_a_liftoff_phrase_alone_starts_no_read():
    vision = RecordedVision([])
    witness, out, _ = make(Script(say("and liftoff we have liftoff", 95, 0.5)), vision)
    step(witness, out)
    assert vision.calls == [] and out == []


def test_a_read_starts_at_most_once_each_ten_seconds_and_the_trigger_waits():
    vision = RecordedVision(
        [
            json_reply(hold=True, hold_quote="on hold"),
            json_reply(resumed=True, resumed_quote="resuming"),
        ]
    )
    script = Script(say("we are on hold", 95, 0.5), say("resuming", 98, 0.5))
    witness, out, clock = make(script, vision)
    step(witness, out)  # read 1 at t=100
    assert len(vision.calls) == 1
    step(witness, out, clock, 5)  # a trigger at t=105: inside the gap, it waits
    assert len(vision.calls) == 1
    step(witness, out, clock, 5)  # t=110: the waiting trigger starts read 2
    assert len(vision.calls) == 2
    assert [p.value["resumed"] for p in out] == [False, True]


def test_only_one_read_is_in_flight():
    vision = RecordedVision([json_reply(hold=True, hold_quote="on hold")])
    queued = []
    script = Script(say("on hold", 95, 0.5), say("resuming", 130, 0.5))
    witness, out, clock = make(script, vision, spawn=queued.append)
    step(witness, out)
    assert len(queued) == 1
    step(witness, out, clock, 30)  # a trigger and the gap is over, but the read has not ended
    assert len(queued) == 1
    queued.pop()()  # the read ends
    assert kinds(out) == ["read"]
    step(witness, out, clock, 1)  # the waiting trigger can run now
    assert len(queued) == 1


def test_the_same_hold_in_the_next_read_gives_no_second_pulse():
    quote = json_reply(hold=True, hold_quote="on hold")
    vision = RecordedVision([quote, quote])
    script = Script(say("we are on hold", 95, 0.5), say("the count is holding", 101, 0.5))
    witness, out, clock = make(script, vision)
    step(witness, out)
    step(witness, out, clock, 11)
    assert len(vision.calls) == 2
    assert [said_at(p) for p in out] == [
        at(96.0)
    ]  # the first "on hold"; the second read repeats it


def test_an_audio_failure_gives_an_audio_error_pulse_and_the_witness_goes_on():
    script = Script(say("three two one", 98, 0.5))
    calls = []

    def audio(seconds):
        calls.append(seconds)
        if len(calls) == 1:
            raise OSError("no audio")
        return clip(0)

    out: list = []
    witness = SpeechWitness(audio, script, RecordedVision([]), now=Clock(), spawn=lambda t: t())
    witness.step(out.append)
    witness.step(out.append)
    assert kinds(out) == [AUDIO_ERROR_KIND, COUNTDOWN_KIND]
    assert out[0].value["error"] == "OSError"


def test_no_audio_gives_no_pulse():
    out: list = []
    witness = SpeechWitness(lambda s: None, Script(), RecordedVision([]), now=Clock())
    witness.step(out.append)
    assert out == []


def test_old_words_leave_the_buffer_after_the_window():
    script = Script(say("on hold", 10, 0.5), say("one", 95, 0.5))
    witness, out, clock = make(
        script, RecordedVision([json_reply()]), params=EngineParams(speech_window_s=30)
    )
    step(witness, out)
    step(witness, out, clock, 5)
    assert [w.text for w in witness._words] == ["one"]


def test_a_word_that_ends_earlier_but_is_listed_last_does_not_bring_back_the_words_before_it():
    # Two windows decode the same audio: the transcript lists the segment that ends later
    # first. The next clip gives the same words, and none of them is new (Tasks#1894).
    chunk = say("another window tomorrow", 95, 1.0) + say("you", 93, 1.0)
    witness, out, clock = make(Script(chunk, chunk, chunk), RecordedVision([]))
    for _ in range(3):
        step(witness, out, clock, 5)
    assert [w.text for w in witness._words] == ["you", "another", "window", "tomorrow"]  # by time


def test_the_witness_runs_on_a_group_and_stops():
    chunks = [say("three two one", 98, 0.5)]
    script = Script(*chunks)
    registry = WitnessRegistry()
    registry.register(
        SPEECH,
        speech_factory(script.audio, script, RecordedVision([]), now=Clock(), listen_every_s=0.01),
    )
    intake = Intake()
    group = WitnessGroup(intake, registry)
    assert group.start(SPEECH) == [SPEECH]
    event = intake.get(timeout=5)
    assert group.stop_all() == []
    assert event is not None and event.pulse.kind == COUNTDOWN_KIND
    assert not [t for t in threading.enumerate() if t.name == "liftoff-witness-speech"]


def test_the_witness_ends_quietly_when_the_stream_ends():
    def audio(seconds):
        raise StreamEnded("over")

    out: list = []
    witness = SpeechWitness(audio, Script(), RecordedVision([]), now=Clock())
    witness.run(out.append, threading.Event())  # returns, does not loop
    assert out == []


def test_audio_that_ends_for_good_logs_one_info_line_and_tells_the_host(caplog):
    # Mutation: drop ``_audio_ended``: no line, and the host is not told.
    told: list[str] = []

    def audio(seconds):
        raise StreamEnded("the audio ended: ffmpeg stopped")

    witness = SpeechWitness(
        audio, Script(), RecordedVision([]), now=Clock(), on_audio_end=told.append
    )
    with caplog.at_level(logging.INFO, logger="launch_liftoff.engine.witnesses.speech"):
        witness.run([].append, threading.Event())
    lines = [r for r in caplog.records if "audio ended" in r.getMessage()]
    assert [r.levelno for r in lines] == [logging.INFO]
    assert "ffmpeg stopped" in lines[0].getMessage()
    assert told == ["the audio ended: ffmpeg stopped"]


def test_a_host_callback_that_fails_does_not_fail_the_witness(caplog):
    def audio(seconds):
        raise StreamEnded("over")

    def boom(reason):
        raise RuntimeError("no")

    witness = SpeechWitness(audio, Script(), RecordedVision([]), now=Clock(), on_audio_end=boom)
    witness.run([].append, threading.Event())  # returns


# --- the reader ---------------------------------------------------------------------------


def test_the_transcript_lines_say_how_long_ago_each_stretch_ended():
    words = say("we are go", 80, 0.5) + say("hold hold", 90, 0.5)
    text = transcript_lines(words, at(100))
    assert text == "[19 s ago] we are go\n[9 s ago] hold hold"


def test_the_prompt_is_the_existing_transcript_prompt():
    vision = RecordedVision([json_reply()])
    SpeechReader(vision).read(say("on hold", 95, 0.5), at(100))
    assert vision.calls[0]["prompt"] == transcript_prompt("[4 s ago] on hold")


def test_the_read_covers_only_the_last_window_and_an_empty_window_asks_nothing():
    vision = RecordedVision([json_reply()])
    reader = SpeechReader(vision, window_s=60)
    assert reader.read(say("long ago", 10, 0.5), at(100)) == []
    assert vision.calls == []
    reader.read(say("long ago", 10, 0.5) + say("just now", 98, 0.5), at(100))
    assert "long ago" not in vision.calls[0]["prompt"]


def test_find_quote_ignores_case_and_punctuation_and_takes_the_newest_match():
    words = say("hold hold hold", 10, 1.0) + say("then Hold, hold, hold again", 50, 1.0)
    assert find_quote_span(words, "HOLD hold hold").start == at(51)
    assert find_quote_span(words, "nothing like it") is None
    assert find_quote_span(words, "") is None


def test_find_quote_falls_back_to_the_first_four_words():
    words = say("we are in a hold now folks", 60, 1.0)
    assert find_quote_span(words, "we are in a hold right now").start == at(60)


def test_a_quote_that_is_not_in_the_words_is_timed_at_the_read_and_marked():
    vision = RecordedVision([json_reply(called_off=True, quote="we are standing down")])
    pulses = SpeechReader(vision).read(say("something else entirely", 95, 0.5), at(100))
    assert pulses[0].value["called_off"] is True
    assert pulses[0].value["placed"] is False
    assert pulses[0].frame_at == at(100)


def test_a_call_with_no_quote_is_not_a_call():
    vision = RecordedVision([json_reply(hold=True)])
    assert SpeechReader(vision).read(say("on hold", 95, 0.5), at(100)) == []


def test_each_call_of_a_read_is_its_own_pulse_timed_at_its_words():
    reply_text = json_reply(
        hold=True, hold_quote="hold hold", resumed=True, resumed_quote="we are resuming"
    )
    words = say("hold hold", 80, 0.5) + say("we are resuming", 95, 0.5)
    pulses = SpeechReader(RecordedVision([reply_text])).read(words, at(100))
    assert [(p.value["hold"], p.value["resumed"], said_at(p)) for p in pulses] == [
        (True, False, at(80)),
        (False, True, at(95)),
    ]


# --- structure ----------------------------------------------------------------------------


@pytest.mark.parametrize("module", [speech, inspect.getmodule(SpeechReader)])
def test_the_modules_import_no_django_and_read_no_wall_clock_outside_the_default(module):
    source = inspect.getsource(module)
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert "django" not in roots
    assert "time" not in roots  # a wait is stop.wait, never time.sleep


def test_a_spawn_that_fails_does_not_block_later_reads():
    vision = RecordedVision([json_reply(hold=True, hold_quote="on hold")])
    calls = []

    def spawn(task):
        calls.append(task)
        if len(calls) == 1:
            raise RuntimeError("no thread")
        task()

    script = Script(say("on hold", 95, 0.5), say("on hold", 120, 0.5))
    witness, out, clock = make(script, vision, spawn=spawn)
    with pytest.raises(RuntimeError):
        step(witness, out)
    step(witness, out, clock, 20)
    assert kinds(out) == ["read"]


def test_a_witness_names_its_stream_the_same_on_every_call_and_two_witnesses_differ():
    from launch_liftoff.testing import FakeTranscriber

    shared = FakeTranscriber()
    clock = Clock()
    out: list = []
    first, second = (
        SpeechWitness(lambda _s: clip(0), shared, RecordedVision([]), now=clock) for _ in range(2)
    )
    for witness in (first, second, first, second, first):
        clock.seconds += 20
        witness.step(out.append)
    names = shared.streams
    assert len(names) == 5
    assert names[0] == names[2] == names[4]
    assert names[1] == names[3]
    assert names[0] != names[1]
    assert all(name is not None for name in names)


# --- Tasks#1862: the phrase list is a fast path, not a gate ------------------------------------

OUTSIDE_THE_LIST = "well that is it for tonight everybody thanks for watching"


def test_words_outside_the_phrase_list_get_a_timed_read_about_30_s_after_the_first_listen():
    assert speech_triggers(OUTSIDE_THE_LIST) == set()  # no listed phrase: no fast path
    vision = RecordedVision([json_reply(called_off=True, quote="that is it for tonight")])
    witness, out, clock = make(Script(say(OUTSIDE_THE_LIST, 95, 0.5)), vision)
    step(witness, out)  # the first listen, t=100: the words are new and nothing is due
    step(witness, out, clock, 20)  # t=120
    assert vision.calls == []
    step(witness, out, clock, 10)  # t=130: 30 s after the first listen
    assert len(vision.calls) == 1
    assert [p.value["called_off"] for p in out] == [True]


def test_a_timed_read_waits_for_new_words():
    vision = RecordedVision([json_reply(), json_reply(called_off=True, quote="not launching")])
    script = Script(say("the weather looks fine tonight", 95, 0.5))
    witness, out, clock = make(script, vision)
    step(witness, out)
    step(witness, out, clock, 30)  # t=130: the timer is due and the words are new: read 1
    assert len(vision.calls) == 1
    step(witness, out, clock, 30)  # t=160: the timer is due but no new word came: no read
    step(witness, out, clock, 30)  # t=190
    assert len(vision.calls) == 1
    script.chunks.append(say("we are not launching", 185, 0.5))
    step(witness, out, clock, 30)  # t=220: new words and the timer: read 2
    assert len(vision.calls) == 2


def test_the_timed_reads_leave_no_gap_in_the_audio():
    # A read each 30 s covers the last 60 s of words, so the words of one read are in the next.
    vision = RecordedVision([json_reply(), json_reply()])
    script = Script(say("alpha bravo", 110, 0.5), [], say("charlie delta", 150, 0.5))
    witness, out, clock = make(script, vision)
    step(witness, out)
    step(witness, out, clock, 30)  # t=130: read 1 holds alpha and bravo
    step(witness, out, clock, 30)  # t=160: read 2 holds charlie and delta and the words before
    assert len(vision.calls) == 2
    first, second = (call["prompt"] for call in vision.calls)
    assert "alpha" in first and "charlie" in second
    assert "alpha" in second and "delta" in second  # no word falls between two reads


def test_a_request_from_the_watch_loop_starts_a_read_with_no_phrase_and_no_timer():
    trigger = ReadTrigger()
    vision = RecordedVision([json_reply(called_off=True, quote="that is it for tonight")])
    witness, out, clock = make(Script(say(OUTSIDE_THE_LIST, 95, 0.5)), vision, trigger=trigger)
    witness._emit = out.append  # the witness thread sets this while it runs
    trigger.attach(witness.request_read)
    step(witness, out)
    assert vision.calls == []
    trigger.request("clock_stopped")  # t=100: the clock stopped; the words are new
    assert len(vision.calls) == 1


def test_a_request_with_no_witness_attached_does_nothing():
    ReadTrigger().request("clock_stopped")  # no target: no error


def test_the_same_called_off_sentence_in_two_reads_gives_one_pulse():
    # Tasks#1862 difference 3: with a read each 30 s, two reads can see one sentence. That is one
    # signal, so the second read gives no pulse.
    said = json_reply(called_off=True, quote="that is it for tonight")
    vision = RecordedVision([said, said])
    script = Script(say(OUTSIDE_THE_LIST, 95, 0.5), [], say("and one more word", 150, 0.5))
    witness, out, clock = make(script, vision)
    step(witness, out)
    step(witness, out, clock, 30)  # read 1
    step(witness, out, clock, 30)  # read 2 sees the same sentence
    assert len(vision.calls) == 2
    assert [p.value["called_off"] for p in out] == [True]


# --- Tasks#1862: the words that no read held are read once when the audio ends ------------------


def test_the_end_of_the_audio_forces_one_last_read_of_the_words_not_yet_read():
    words = say(OUTSIDE_THE_LIST, 95, 0.5)
    script = Script(words)
    listens = []

    def audio(seconds):
        listens.append(seconds)
        if len(listens) > 1:
            raise StreamEnded("over")
        return clip(0)

    vision = RecordedVision([json_reply(called_off=True, quote="that is it for tonight")])
    out: list = []
    witness = SpeechWitness(audio, script, vision, now=Clock(), listen_every_s=0.01)

    witness.run(out.append, threading.Event())

    assert len(vision.calls) == 1
    assert [p.value["called_off"] for p in out] == [True]


def test_the_last_read_waits_for_the_read_in_flight_and_reads_only_new_words():
    tasks: list = []
    vision = RecordedVision([json_reply(), json_reply(resumed=True, resumed_quote="resuming")])
    script = Script(say("alpha bravo", 95, 0.5), say("we are resuming", 120, 0.5))
    witness, out, clock = make(script, vision, spawn=tasks.append)
    step(witness, out)
    step(witness, out, clock, 30)  # t=130: read 1 is in flight; the new words are not in it yet
    witness._remember(say("and resuming", 128, 0.5))
    last = threading.Thread(target=witness.last_read, args=(out.append,), daemon=True)
    last.start()
    last.join(0.2)
    assert last.is_alive()  # it waits for read 1

    tasks[0]()
    last.join(5)

    assert not last.is_alive()
    assert len(vision.calls) == 2
    assert [p.value["resumed"] for p in out] == [True]
    assert witness.last_read(out.append) is True  # no new word: no read; its pulses may wait
    assert len(vision.calls) == 2
    fresh, _, _ = make(Script())
    assert fresh.last_read(out.append) is False  # nothing was ever left to read


def test_the_last_read_starts_no_read_when_the_stop_comes_while_it_waits():
    tasks: list = []
    vision = RecordedVision([json_reply(), json_reply()])
    script = Script(say("alpha bravo", 95, 0.5), say("we are resuming", 120, 0.5))
    witness, out, clock = make(script, vision, spawn=tasks.append)
    step(witness, out)
    step(witness, out, clock, 30)  # read 1 is in flight
    witness._remember(say("and resuming", 128, 0.5))  # words that no read holds
    stop = threading.Event()
    last = threading.Thread(target=witness.last_read, args=(out.append, stop.is_set), daemon=True)
    last.start()
    last.join(0.2)
    assert last.is_alive()  # it waits for read 1
    stop.set()

    tasks[0]()
    last.join(5)

    assert not last.is_alive()
    assert len(vision.calls) == 1


def test_the_wait_for_a_read_in_flight_leaves_half_of_the_lease():
    # The loop saves a fresh lease just before the last read; the new read needs the rest of it.
    assert LAST_READ_WAIT_S <= LEASE_MIN_S / 2


# --- Tasks#2070: the HOLD state, one log line for each read, a read goes first -------------------


def test_the_trigger_keeps_the_hold_state_with_no_witness_attached():
    trigger = ReadTrigger()
    assert trigger.hold is False
    trigger.set_hold(True)
    assert trigger.hold is True
    trigger.set_hold(False)
    assert trigger.hold is False


INVENTED = "zorblat quimby vexel"  # in no log message of the module


class SlowVision:
    """A hand-written model that takes three seconds of the clock for its reply."""

    def __init__(self, clock, reply):
        self.clock = clock
        self.reply = reply
        self.first_in_line: list[bool] = []

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        self.first_in_line.append(is_first_in_line())
        self.clock.seconds += 3
        return RecordedVision([self.reply]).ask(image, prompt, tier)


def read_lines(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("speech read: ")]


@pytest.mark.parametrize(
    "reply",
    [
        json_reply(called_off=True, quote=INVENTED),
        VisionError(f"the model said {INVENTED}"),
    ],
    ids=["a reply", "a failure"],
)
def test_each_read_logs_one_line_with_its_three_times_and_no_words(caplog, reply):
    caplog.set_level(logging.DEBUG)
    clock = Clock()
    trigger = ReadTrigger()
    words = say(INVENTED, 95, 0.5)
    witness, out, _ = make(Script(words), SlowVision(clock, reply), clock=clock, trigger=trigger)
    witness._emit = out.append
    trigger.attach(witness.request_read)
    step(witness, out)
    trigger.request("clock_stopped")

    assert len(out) == 1
    (line,) = read_lines(caplog)
    assert line.levelno == logging.INFO
    assert line.getMessage() == (
        f"speech read: newest word {words[-1].end.isoformat()}, "
        f"started {at(100).isoformat()}, reply handled {at(103).isoformat()}"
    )
    for record in caplog.records:
        assert not any(word in record.getMessage() for word in INVENTED.split())


def test_the_last_read_logs_the_line_too(caplog):
    caplog.set_level(logging.INFO)
    witness, out, _ = make(Script(say(INVENTED, 95, 0.5)), RecordedVision([json_reply()]))
    step(witness, out)

    assert witness.last_read(out.append) is True
    assert len(read_lines(caplog)) == 1


def test_a_speech_read_is_first_in_line_and_the_mark_ends_with_the_read():
    clock = Clock()
    vision = SlowVision(clock, json_reply())
    witness, out, _ = make(Script(say(INVENTED, 95, 0.5)), vision, clock=clock)
    step(witness, out)

    assert witness.last_read(out.append) is True  # on this thread, as the loop thread calls it
    assert vision.first_in_line == [True]
    assert is_first_in_line() is False


# --- Tasks#2029: one log line for the times of each new stretch of speech ----------------------


def heard_lines(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("speech heard: ")]


class TimedScript(Script):
    """A ``Script`` whose audio takes one second of the clock and whose transcriber takes two."""

    def __init__(self, clock, *chunks):
        super().__init__(*chunks)
        self.clock = clock

    def audio(self, seconds: float):
        self.clock.seconds += 1
        return super().audio(seconds)

    def transcribe(self, _clip: AudioClip, *, stream=None) -> list[Segment]:
        self.clock.seconds += 2
        return super().transcribe(_clip, stream=stream)


def heard_line(start, end, listened=100):
    """The line of a stretch from ``start`` to ``end`` of a ``TimedScript`` listen."""
    return (
        f"speech heard: audio {at(start).isoformat()} to {at(end).isoformat()}, "
        f"listen started {at(listened).isoformat()}, clip got {at(listened + 1).isoformat()}, "
        f"clip end {at(30).isoformat()}, "
        f"transcriber returned {at(listened + 3).isoformat()}"
    )


def test_a_new_stretch_of_speech_logs_its_times_and_no_words(caplog):
    caplog.set_level(logging.DEBUG)
    clock = Clock()
    words = say(INVENTED, 5, 0.5)
    witness, out, _ = make(TimedScript(clock, words), clock=clock)
    step(witness, out)

    (line,) = heard_lines(caplog)
    assert line.levelno == logging.INFO
    assert line.getMessage() == heard_line(5, 6.4)
    for record in caplog.records:
        assert not any(word in record.getMessage() for word in INVENTED.split())


def test_each_new_stretch_logs_its_own_line(caplog):
    caplog.set_level(logging.INFO)
    clock = Clock()
    words = say("zorblat", 5) + say("quimby", 12)
    witness, out, _ = make(TimedScript(clock, words), clock=clock)
    step(witness, out)

    assert [r.getMessage() for r in heard_lines(caplog)] == [
        heard_line(5, 5.4),
        heard_line(12, 12.4),
    ]


def test_words_heard_before_log_no_line(caplog):
    caplog.set_level(logging.INFO)
    clock = Clock()
    first = [HeardWord(at(5), at(5.4), "to"), HeardWord(at(6), at(6.2), "quim")]
    # The same words again: one corrected, one whole now. Then one new word after them.
    again = [HeardWord(at(5), at(5.4), "two"), HeardWord(at(6), at(6.4), "quimby")]
    later = again + [HeardWord(at(12), at(12.4), "vexel")]
    witness, out, _ = make(TimedScript(clock, first, again, later), clock=clock)
    step(witness, out)
    caplog.clear()

    step(witness, out)
    assert heard_lines(caplog) == []
    step(witness, out)

    assert [r.getMessage() for r in heard_lines(caplog)] == [heard_line(12, 12.4, listened=106)]


def test_on_heard_gets_the_end_of_the_newest_clip_heard():
    ends = []
    clips = [clip(10), clip(0)]  # the second one ends before the first
    witness = SpeechWitness(
        lambda seconds: clips.pop(0),
        Script(),
        RecordedVision([]),
        now=lambda: NOW,
        on_heard=lambda words, heard_to: ends.append(heard_to),
    )

    witness.step(lambda pulse: None)
    witness.step(lambda pulse: None)

    assert ends == [at(40), at(40)]
