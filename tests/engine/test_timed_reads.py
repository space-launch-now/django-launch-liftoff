"""The speech witness and the decider together, with a tick each second (Tasks#1862).

A timed read comes up to 30 s or more after the words it quotes. The decider drops an event that is
more than 30 s behind the newest one, and the reader reports each sentence once, so a read stamped
at its words loses them for good. Every word below is hand-written; no model is called.
"""

from __future__ import annotations

from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.evidence import gather
from launch_liftoff.engine.pulses import Pulse, Sequencer
from launch_liftoff.engine.runner import engine_parts
from launch_liftoff.engine.witnesses.speech import SpeechWitness
from launch_liftoff.phrases import speech_triggers
from launch_liftoff.testing import RecordedVision
from launch_liftoff.types import AudioClip, Segment, Word
from tests.engine.test_speech import json_reply, say
from tests.helpers import NET, at

START = 100


class Watch:
    """A simulated second-by-second watch: one tick each second, one listen each 5 s. The
    transcriber gives the words that have ended by now."""

    def __init__(self, words, replies, *, spawn=None):
        self.words = words
        self.second = START
        self.vision = RecordedVision(replies)
        self.decider = engine_parts().decider()
        self.seq = Sequencer()
        self.out: list[Pulse] = []
        self.calls: list[Call] = []
        self.modes: list[str] = []
        self.witness = SpeechWitness(
            self.audio,
            self,
            self.vision,
            now=lambda: at(self.second),
            spawn=spawn or (lambda task: task()),
        )

    def audio(self, seconds):
        start = self.second - seconds
        return AudioClip(data=b"", started_at=at(start), duration_s=seconds)

    def transcribe(self, clip, *, stream=None):
        end = (at(self.second) - NET).total_seconds()
        start = (clip.started_at - NET).total_seconds()
        segments = []
        for word in self.words:
            first = (word.start - NET).total_seconds()
            last = (word.end - NET).total_seconds()
            if first >= start and last <= end:
                text = Word(first - start, last - start, word.text)
                segments.append(Segment(first - start, last - start, word.text, words=(text,)))
        return segments

    def feed(self, pulse):
        actions = self.decider.feed(self.seq.stamp(pulse))
        self.calls += [a for a in actions if isinstance(a, Call)]
        if not self.modes or self.modes[-1] != self.decider.mode:
            self.modes.append(self.decider.mode)

    def drain(self):
        while self.out:
            self.feed(self.out.pop(0))

    def run_to(self, second, *, listen=True):
        while self.second < second:
            self.second += 1
            now = at(self.second)
            self.feed(Pulse("tick", "tick", {}, now, now))
            if listen and self.second % 5 == 0:
                self.witness.step(self.out.append)
            self.drain()


def said(**fields):
    return json_reply(**fields)


SCRUBBED_WORDS = "well that is it for tonight everybody"


def test_a_timed_read_of_words_outside_the_list_is_not_dropped_as_late():
    assert speech_triggers(SCRUBBED_WORDS) == set()
    watch = Watch(
        say(SCRUBBED_WORDS, 101, 0.5),
        [said(called_off=True, quote="that is it for tonight")],
    )

    watch.run_to(140)

    assert watch.decider.dropped_count == 0
    assert [(c.kind, c.at) for c in watch.calls] == [("scrub_pending", at(101.5))]
    assert watch.decider.mode == "HOLD"


def test_a_second_sentence_found_by_a_timed_read_confirms_the_scrub():
    words = say(SCRUBBED_WORDS, 101, 0.5) + say("we are all done here folks", 141, 0.5)
    watch = Watch(
        words,
        [
            said(called_off=True, quote="that is it for tonight"),
            said(called_off=True, quote="we are all done here"),
        ],
    )

    watch.run_to(200)

    assert watch.decider.dropped_count == 0
    assert [c.kind for c in watch.calls] == ["scrub_pending", "scrub"]
    assert watch.calls[1].at == at(101.5)  # timed at the first words
    assert watch.calls[1].detail == {"level": "medium"}


def test_a_hold_and_a_resume_found_by_timed_reads_move_the_mode():
    stop = "the team is taking a short pause"
    go = "the numbers are running again now"
    assert speech_triggers(f"{stop} {go}") == set()
    watch = Watch(
        say(stop, 101, 0.5) + say(go, 141, 0.5),
        [said(hold=True, hold_quote=stop), said(resumed=True, resumed_quote=go)],
    )

    watch.run_to(200)

    assert watch.decider.dropped_count == 0
    assert [(c.kind, c.at) for c in watch.calls] == [("hold", at(101))]
    assert watch.modes == ["PRE_LAUNCH", "HOLD", "COUNTDOWN"]


def test_a_hold_and_a_resume_in_one_read_keep_their_order():
    # The mode entry counts from the time of the words, not of the reply: a resume said after the
    # hold words is newer than the hold, though both are handled at one time.
    stop = "the team is taking a short pause"
    go = "the numbers are running again now"
    watch = Watch(
        say(stop, 101, 0.5) + say(go, 110, 0.5),
        [said(hold=True, hold_quote=stop, resumed=True, resumed_quote=go)],
    )

    watch.run_to(140)

    assert watch.modes == ["PRE_LAUNCH", "HOLD", "COUNTDOWN"]


def test_a_read_whose_model_answers_minutes_later_is_not_dropped():
    tasks = []
    watch = Watch(
        say(SCRUBBED_WORDS, 101, 0.5),
        [said(called_off=True, quote="that is it for tonight")],
        spawn=tasks.append,
    )
    watch.run_to(135)
    assert len(tasks) == 1

    watch.run_to(300, listen=False)  # the ticks go on while the model thinks
    tasks[0]()
    watch.drain()

    assert watch.decider.dropped_count == 0
    assert [(c.kind, c.at) for c in watch.calls] == [("scrub_pending", at(101.5))]


def test_the_evidence_of_a_call_dates_a_late_read_at_its_words():
    value = {"called_off": True, "quote": "that is it", "quote_start": at(101).isoformat()}
    event = Sequencer().stamp(Pulse("speech", "read", value, at(190), at(190)))

    found = gather("scrub", at(101), ("speech",), (event,), (), speech_ran=True)

    assert found.reasons == ('14:01:41 speech called off: "that is it"',)
    assert (found.speech_verdict, found.speech_note) == (
        "agrees",
        "heard scrub words at the frame of the call",
    )
