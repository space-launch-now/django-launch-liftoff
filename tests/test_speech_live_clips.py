"""The speech witness on a simulated live stream (Tasks#1946). Made-up audio, no model, no network.

The stream is a function of time: second ``s`` of the stream holds the sample value ``s + 1``. The
fake model hears by content: it gives one word for each second that it finds in a chunk, with times
counted from the start of the chunk, and a second that the chunk cuts short gets a word that ends
at the cut (a real model does the same, and later gives the word its true end). So a test can say
which stream second each stored word came from, and whether a second was stored once.

The real ``SpeechWitness``, the real ``FasterWhisperTranscriber`` and the real
``YtDlpStream.audio`` run; only the model and the ffmpeg pipe are fakes. Lumps of audio reach the
buffer when ffmpeg reads a segment of the stream, not sample by sample.
"""

import io
import logging
import random
import types
import wave
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.speech_read import HeardWord
from launch_liftoff.engine.witnesses import speech
from launch_liftoff.engine.witnesses.speech import SpeechWitness, find_countdowns
from launch_liftoff.sources import ytdlp
from launch_liftoff.sources.ytdlp import YtDlpStream
from launch_liftoff.testing import RecordedVision
from launch_liftoff.transcribers import FasterWhisperTranscriber
from launch_liftoff.types import StreamRef
from tests.helpers import NET

RATE = 16000
COUNT_FROM = 100  # the spoken count "ten" ... "one" fills the stream seconds 100 to 109
COUNT = dict(
    zip(
        range(COUNT_FROM, COUNT_FROM + 10),
        "ten nine eight seven six five four three two one".split(),
        strict=True,
    )
)
SECOND_OF = {name: second for second, name in COUNT.items()}


def second_of(text: str) -> int:
    return SECOND_OF[text] if text in SECOND_OF else int(text[1:])


class ContentModel:
    """A fake model that hears the stream second in the samples."""

    def __init__(self):
        self.heard_s = 0.0

    def transcribe(self, audio, **_kwargs):
        self.heard_s += len(audio) / RATE
        labels = np.rint(audio * 32768).astype(int) - 1
        total_s = len(audio) / RATE
        words = []
        for second in dict.fromkeys(labels.tolist()):
            at = np.flatnonzero(labels == second)
            front_cut = at[0] == 0 and len(at) < RATE
            begin_s = (at[-1] + 1 - RATE) / RATE if front_cut else at[0] / RATE
            start, end = max(0.0, begin_s + 0.1), min(total_s, begin_s + 0.8)
            if end - start >= 0.05:
                text = COUNT.get(second, f"w{second}")
                words.append(
                    types.SimpleNamespace(start=start, end=end, word=f" {text}", probability=0.9)
                )
        if not words:
            return iter(()), types.SimpleNamespace(language="en")
        segment = types.SimpleNamespace(
            start=words[0].start,
            end=words[-1].end,
            text="".join(w.word for w in words),
            words=words,
        )
        return iter([segment]), types.SimpleNamespace(language="en")


class Sim:
    """A live stream, a wall clock and the ``YtDlpStream`` that reads it in lumps.

    Lump ``k`` holds the audio of ``[k * lump_s, (k + 1) * lump_s)`` and reaches the buffer at the
    end of that span plus ``jitter[k % len(jitter)]``. A stall from ``a`` to ``b`` (wall seconds)
    holds the lumps that fall inside it back until ``b`` (``hold``: ffmpeg catches up) or drops
    them (``skip``: the live edge moved on). The stream starts at ``start_s``.
    """

    def __init__(
        self,
        lump_s,
        *,
        jitter=(0.0,),
        stall=None,
        mode="hold",
        start_s=0.0,
        delivery=None,
        natural=None,
        catch_up_s=0.0,
    ):
        self.now_s = 0.0
        self.lump_s, self.jitter, self.stall, self.mode = lump_s, jitter, stall, mode
        self.delivery = delivery  # a function: lump index -> wall second, replaces the schedule
        self.natural = natural  # a function: lump index -> wall second, before a stall
        self.catch_up_s = catch_up_s  # the least time between two lumps of a backlog
        self._times: list = []
        self.next_lump = 0
        self.begin = round(start_s * RATE)
        self.stream = YtDlpStream(
            StreamRef("youtube", "https://example.invalid/watch"),
            ytdlp="yt-dlp",
            ffmpeg="ffmpeg",
            runner=lambda *_: None,
            popen=None,
            clock=self.clock,
            sleep=lambda _s: None,
            timeout=1.0,
        )
        self.stream._procs["audio"] = object()  # the audio process is a fake: no ffmpeg starts

    def clock(self):
        return NET + timedelta(seconds=self.now_s)

    def _delivery(self, k):
        """The wall second of lump ``k``, or None when a stall drops it.

        Lumps keep their order. The lumps that a stall holds back come one after the other, each
        ``catch_up_s`` after the one before, and the lumps after them wait their turn.
        """
        if self.delivery:
            return self.delivery(k)
        while len(self._times) <= k:
            n = len(self._times)
            if self.natural:
                at = self.natural(n)
            else:
                at = (n + 1) * self.lump_s + self.jitter[n % len(self.jitter)]
            if self.stall and self.stall[0] < at < self.stall[1]:
                if self.mode == "skip":
                    self._times.append(None)
                    continue
                at = self.stall[1]
            before = [t for t in self._times if t is not None]
            if before:
                at = max(at, before[-1] + self.catch_up_s if before[-1] > at else before[-1])
            self._times.append(at)
        return self._times[k]

    def advance_to(self, t, limit=None):
        """Deliver every lump that is due by wall second ``t`` (at most ``limit`` of them), then
        set the clock to ``t`` (or to the delivery of the last lump when ``limit`` stops it)."""
        while limit is None or limit > 0:
            limit = None if limit is None else limit - 1
            at = self._delivery(self.next_lump)
            k = self.next_lump
            if at is None:
                self.next_lump += 1
                continue
            if at > t:
                break
            self.now_s = max(self.now_s, at)
            self.next_lump += 1
            size = round(self.lump_s * RATE)
            index = np.arange(k * size, (k + 1) * size) + self.begin
            self.stream._pcm.feed((index // RATE + 1).astype("<i2").tobytes())
        if limit is None or limit > 0:
            self.now_s = max(self.now_s, t)


class Watch:
    """One speech witness on a ``Sim``. ``listen(t)`` runs one step at wall second ``t``."""

    def __init__(self, sim, *, params=None):
        self.sim, self.asked, self.pulses, self.fail = sim, [], [], False
        self.got = []  # (wall second, whether the listen had a clip)
        self.model = ContentModel()
        self.witness = SpeechWitness(
            self._audio,
            FasterWhisperTranscriber(lambda: self.model),
            RecordedVision([]),
            params=params,
            now=sim.clock,
            spawn=lambda task: task(),
        )

    def _audio(self, seconds):
        self.asked.append(seconds)
        if self.fail:
            raise RuntimeError("the audio step failed")
        clip = self.sim.stream.audio(seconds)
        self.got.append((self.sim.now_s, clip is not None))
        return clip

    def listen(self, t):
        self.sim.advance_to(t)
        self.witness.step(self.pulses.append)

    def listen_now(self):
        self.witness.step(self.pulses.append)

    def run(self, period, end_s, first_s=6.0):
        t = first_s
        while t <= end_s:
            self.listen(t)
            t += period

    @property
    def seconds(self):
        """The stream second of each stored word, in stored order."""
        return [second_of(w.text) for w in self.witness._words]


def assert_each_second_once(watch):
    seconds = watch.seconds
    assert seconds, "no word was stored"
    assert seconds == sorted(set(seconds)), f"a second was stored twice or out of order: {seconds}"


def assert_no_gap(watch):
    assert_each_second_once(watch)
    seconds = watch.seconds
    assert seconds == list(range(seconds[0], seconds[-1] + 1)), seconds


def assert_one_count_pulse(watch):
    counts = [p for p in watch.pulses if p.kind == speech.COUNTDOWN_KIND]
    assert [p.value["numbers"] for p in counts] == [[10, 9, 8]]


def assert_one_count_of_ten(watch):
    runs = find_countdowns(watch.witness._words)
    assert [[n for n, _ in run] for run in runs] == [list(range(10, 0, -1))]


# --- 1. Each second is stored once, whatever the listen period ----------------------------------

PERIODS = [5.0, 5.8, 7.3, 12.0]


@pytest.mark.parametrize("period", PERIODS)
@pytest.mark.parametrize("start_s", [0.0, 0.37])
def test_each_stream_second_is_stored_once_and_a_count_is_found(period, start_s):
    # lumps of 0.05 s: the audio comes as it is made, so the clip time is right at any listen
    watch = Watch(Sim(0.05, start_s=start_s))
    watch.run(period, 150.0)
    assert_no_gap(watch)
    assert watch.seconds[0] <= 150 - 60 + 2  # the witness keeps its last minute
    assert_one_count_of_ten(watch)


def test_a_word_that_a_cut_window_ended_early_and_the_whole_window_ends_later_is_one_word():
    watch = Watch(Sim(0.05))
    watch.run(5.8, 60.0)
    spans = [(w.start, w.end) for w in watch.witness._words]
    lengths = [(end - start).total_seconds() for start, end in spans]
    assert lengths[:-1] == [pytest.approx(0.7, abs=0.01)] * (len(lengths) - 1)


def test_a_word_heard_again_with_other_text_for_the_same_time_is_one_word():
    t = datetime(2026, 12, 20, tzinfo=UTC)

    def word(text, start, end):
        return HeardWord(t + timedelta(seconds=start), t + timedelta(seconds=end), text)

    witness = SpeechWitness(lambda s: None, None, RecordedVision([]))
    new, _ = witness._remember([word("to", 10.0, 10.4), word("go", 11.0, 11.4)])
    assert [w.text for w in new] == ["to", "go"]
    new, _ = witness._remember([word("two", 10.05, 10.45), word("go", 11.0, 11.4)])
    assert [w.text for w in new] == ["two"]  # a correction is new text; the repeat is not
    assert [w.text for w in witness._words] == ["two", "go"]


# --- 2. The time stamp of a clip follows the samples, not the instant of the listen -------------


@pytest.mark.parametrize("lump_s", [2.0, 5.0])
def test_audio_that_arrives_in_lumps_gets_the_same_time_in_every_clip(lump_s):
    watch = Watch(Sim(lump_s, jitter=(0.0, 0.5, 0.2, 0.7)))
    watch.run(5.8, 150.0)
    assert_no_gap(watch)
    assert_one_count_of_ten(watch)


def test_the_clip_time_does_not_depend_on_when_the_listen_is():
    sim = Sim(5.0, jitter=(0.0, 0.5, 0.2, 0.7))
    sim.advance_to(41.0)
    first = sim.stream.audio(10.0)
    sim.advance_to(44.0)  # no lump came: the same audio, asked 4 s later
    again = sim.stream.audio(10.0)
    assert again.started_at == first.started_at
    assert again.duration_s == first.duration_s


@pytest.mark.parametrize("mode", ["hold", "skip"])
def test_a_stall_of_the_stream_is_followed_by_right_times(mode):
    sim = Sim(5.0, stall=(60.0, 95.0), mode=mode)
    watch = Watch(sim)
    watch.run(5.8, 150.0)
    assert_each_second_once(watch)
    assert_one_count_of_ten(watch)
    if mode == "hold":  # ffmpeg caught up: nothing was lost
        assert_no_gap(watch)
    clip = sim.stream.audio(30.0)
    end_lag = (sim.clock() - (clip.started_at + timedelta(seconds=clip.duration_s))).total_seconds()
    assert 0 <= end_lag <= ytdlp.AUDIO_MAX_LAG_S


def test_the_sample_clock_never_runs_more_than_the_limit_behind_the_wall_clock():
    sim = Sim(5.0, stall=(30.0, 80.0), mode="skip")
    sim.advance_to(29.0)
    before = sim.stream.audio(10.0)
    sim.advance_to(100.0)  # the lag has stayed over the limit for AUDIO_SETTLE_S: a new run
    after = sim.stream.audio(10.0)
    assert (after.started_at - before.started_at).total_seconds() >= 50.0  # moved with the wall
    end = after.started_at + timedelta(seconds=after.duration_s)
    assert 0 <= (sim.clock() - end).total_seconds() <= ytdlp.AUDIO_MAX_LAG_S


# --- 3. The model hears most of the audio when each listen asks for 30 s -----------------------


def test_the_model_hears_most_of_the_audio_when_each_listen_asks_for_30_seconds():
    watch = Watch(Sim(0.05))
    watch.run(5.005, 75.0)
    span_s = watch.sim.now_s
    assert watch.model.heard_s >= 0.8 * span_s, f"{watch.model.heard_s:.2f} s of {span_s:.2f} s"


# --- 4. The clip reaches back to the last listen ------------------------------------------------


def test_a_clip_is_at_least_the_clip_length_and_reaches_back_past_the_last_listen():
    watch = Watch(Sim(0.05))
    for t in (6.0, 11.0, 61.0, 111.0):
        watch.listen(t)
    # the first listen asks CLIP_S; then the time since the last listen plus the overlap
    assert watch.asked == [30.0, 30.0, 60.0, 60.0]


def test_a_listen_period_of_50_seconds_loses_no_audio():
    watch = Watch(Sim(0.05))
    watch.run(50.0, 260.0, first_s=30.0)
    assert_no_gap(watch)
    assert watch.seconds[-1] >= 230 - 12


def test_a_stall_of_the_witness_for_35_seconds_loses_no_audio():
    watch = Watch(Sim(0.05))
    for t in (6.0, 11.0, 16.0, 51.0, 56.0, 61.0):
        watch.listen(t)
    assert watch.asked[3] == 45.0  # 35 s since the last listen, plus the overlap
    assert_no_gap(watch)
    assert watch.seconds[-1] >= 60 - 12


def test_a_stall_longer_than_the_buffer_says_how_much_audio_was_lost(caplog):
    sim = Sim(0.05)
    sim.stream._pcm = ytdlp._PcmBuffer(keep_s=40, clock=sim.clock)
    watch = Watch(sim)
    for t in (6.0, 11.0, 16.0):
        watch.listen(t)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.listen(150.0)  # 134 s without a listen; the buffer holds the last 40 s
        watch.listen(155.0)
    lost = [r for r in caplog.records if "lost" in r.getMessage()]
    assert len(lost) == 1  # one line for the gap, none for the listen after it
    assert "94 s" in lost[0].getMessage()
    assert_each_second_once(watch)


# --- the listen period ---------------------------------------------------------------------------


class Stop:
    """A stop event that lets ``run`` loop twice and records each wait between listens."""

    def __init__(self):
        self.waits = []

    def is_set(self):
        return len(self.waits) >= 2

    def wait(self, seconds):
        self.waits.append(seconds)


@pytest.mark.parametrize(
    ("chunk_s", "wait_s"),
    [
        (5.0, 5.0),
        (8.0, 8.0),
        (50.0, 50.0),
        (0.1, speech.MIN_LISTEN_S),
    ],
)
def test_the_wait_between_listens_is_the_speech_chunk_with_a_floor(chunk_s, wait_s):
    watch = Watch(Sim(0.05), params=EngineParams(speech_chunk_s=chunk_s))
    watch.sim.advance_to(10.0)
    stop = Stop()
    watch.witness.run(watch.pulses.append, stop)
    assert stop.waits == [wait_s, wait_s]


def test_the_largest_clip_fits_in_the_audio_buffer():
    assert speech.MAX_CLIP_S <= ytdlp.AUDIO_BUFFER_S


def test_a_wav_clip_of_the_stream_is_16_khz_mono():
    sim = Sim(0.05)
    sim.advance_to(8.0)
    clip = sim.stream.audio(5.0)
    with wave.open(io.BytesIO(clip.data)) as wav:
        assert (wav.getnchannels(), wav.getframerate()) == (1, RATE)


# --- Round 2: the time of a sample, one pulse for a count, one word for one stretch ---------------


@pytest.mark.parametrize("lump_s", [1.0, 5.0])
@pytest.mark.parametrize("late_s", [1.0, 3.0, 8.0])
def test_lumps_that_are_late_for_two_minutes_and_then_on_time_lose_no_speech(lump_s, late_s):
    late = [late_s] * int(120 / lump_s) + [0.0] * 800
    watch = Watch(Sim(lump_s, jitter=tuple(late)))
    watch.run(5.0, 175.0)
    assert_no_gap(watch)
    assert_one_count_pulse(watch)


def test_a_start_up_burst_with_listens_inside_it_loses_no_speech():
    # 20 s of audio arrive in 1 s, then 5 s lumps in real time; the first listens are in the burst
    def delivery(k):
        return 0.25 * (k + 1) if k < 4 else 1.0 + 5.0 * (k - 3)

    watch = Watch(Sim(5.0, delivery=delivery))
    for t in (0.4, 0.6):
        watch.listen(t)
    watch.run(5.0, 150.0, first_s=6.0)
    assert_no_gap(watch)
    assert_one_count_pulse(watch)


def test_a_listen_inside_a_catch_up_after_a_stall_loses_no_speech():
    sim = Sim(5.0, stall=(60.0, 140.0), mode="hold")
    watch = Watch(sim)
    watch.run(5.0, 59.0)
    watch.listen(65.0)
    watch.listen(70.0)
    sim.advance_to(140.0, limit=3)  # three of the held lumps arrive, then a listen
    watch.listen_now()
    watch.listen(145.0)  # the rest of the catch-up
    watch.run(5.0, 260.0, first_s=150.0)
    assert_no_gap(watch)
    assert_one_count_pulse(watch)


def _label_times(clip):
    """The time of the first sample of each whole stream second in a clip."""
    samples = np.frombuffer(clip.data[44:], dtype="<i2")
    firsts = np.flatnonzero(np.diff(samples, prepend=0) != 0)
    return {
        int(samples[i]): clip.started_at + timedelta(seconds=i / RATE)
        for i in firsts
        if i + RATE <= len(samples) and samples[i + RATE - 1] == samples[i]
    }


def test_the_time_of_a_sample_does_not_change_once_a_clip_holds_it():
    sim = Sim(5.0, jitter=tuple([3.0] * 10 + [0.0] * 100))  # late lumps, then on time
    sim.advance_to(49.0)  # the lumps are late: a first clip holds samples
    first = _label_times(sim.stream.audio(20.0))
    sim.advance_to(110.0)
    later = _label_times(sim.stream.audio(150.0))
    shared = first.keys() & later.keys()
    assert len(shared) >= 10
    assert all(first[label] == later[label] for label in shared)


def _heard(text, start, end):
    t = datetime(2026, 12, 20, tzinfo=UTC)
    return HeardWord(t + timedelta(seconds=start), t + timedelta(seconds=end), text)


def _bare_witness():
    return SpeechWitness(lambda s: None, None, RecordedVision([]))


def test_a_word_heard_again_with_new_times_does_not_send_the_same_count_twice():
    witness, out = _bare_witness(), []
    now = datetime(2026, 12, 20, tzinfo=UTC)
    witness._remember([_heard("ten", 0, 0.5), _heard("nine", 1, 1.5), _heard("eight", 2.0, 2.4)])
    witness._emit_countdowns(out.append, now)
    witness._remember([_heard("eight", 2.1, 2.6)])
    witness._emit_countdowns(out.append, now)
    assert len(out) == 1


def test_a_long_word_does_not_swallow_the_short_words_that_fall_inside_it():
    witness = _bare_witness()
    witness._remember([_heard("ten", 0, 4.0)])
    new, _ = witness._remember([_heard("nine", 1, 1.5), _heard("eight", 2, 2.5)])
    assert [w.text for w in new] == ["nine", "eight"]
    assert sorted(w.text for w in witness._words) == ["eight", "nine", "ten"]


def test_a_word_of_no_length_matches_the_same_word_heard_again():
    witness = _bare_witness()
    witness._remember([_heard("a", 5, 5)])
    assert witness._remember([_heard("a", 5.0, 5.6)]) == ([], [])
    assert [w.text for w in witness._words] == ["a"]


def test_a_word_that_follows_a_shortened_word_is_kept():
    witness = _bare_witness()
    witness._remember([_heard("six", 9.0, 10.0)])
    new, _ = witness._remember([_heard("six", 9.0, 9.6), _heard("five", 9.7, 10.2)])
    assert [w.text for w in new] == ["five"]
    assert [w.text for w in witness._words] == ["six", "five"]


def test_a_word_far_before_the_newest_is_new_when_it_holds_no_stored_time():
    witness = _bare_witness()
    witness._remember([_heard("one", 10, 10.4), _heard("two", 20, 20.4)])
    new, _ = witness._remember([_heard("late", 15, 15.4)])
    assert [w.text for w in new] == ["late"]


def test_a_failed_listen_does_not_move_the_start_of_the_next_ask():
    watch = Watch(Sim(0.05))
    watch.listen(6.0)
    watch.fail = True
    for t in (11.0, 16.0, 21.0, 26.0, 31.0):
        watch.listen(t)
    watch.fail = False
    caplog_records = []
    handler = logging.Handler()
    handler.emit = lambda record: caplog_records.append(record.getMessage())
    logging.getLogger(speech.__name__).addHandler(handler)
    try:
        watch.listen(36.0)
    finally:
        logging.getLogger(speech.__name__).removeHandler(handler)
    assert watch.asked[-1] == 30.0 + 10.0  # 30 s since the last good listen, plus the overlap
    assert not [m for m in caplog_records if "lost" in m]
    assert_no_gap(watch)


def test_a_clip_with_no_audio_does_not_move_the_start_of_the_next_ask():
    sim = Sim(5.0, delivery=lambda k: 100.0 + 5.0 * k)  # nothing in the buffer before 105 s
    watch = Watch(sim)
    for t in (6.0, 11.0, 16.0, 21.0, 90.0):  # None each time: no audio yet
        watch.listen(t)
    assert watch.asked == [30.0] * 5  # no listen succeeded: the ask stays at the least


def test_audio_that_stalls_and_then_catches_up_logs_no_loss(caplog):
    for lump_s in (5.0, 2.0):
        for stall in ((100.0, 112.0), (100.0, 120.0), (100.0, 140.0)):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=speech.__name__):
                Watch(Sim(lump_s, stall=stall, mode="hold")).run(5.0, 190.0)
            assert not [r for r in caplog.records if "lost" in r.getMessage()], (lump_s, stall)


@pytest.mark.parametrize("stall", [(100.0, 125.0), (100.0, 140.0)])
def test_audio_that_is_dropped_in_a_stall_logs_the_loss_once(caplog, stall):
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        Watch(Sim(5.0, stall=stall, mode="skip")).run(5.0, 190.0)
    lost = [r.getMessage() for r in caplog.records if "lost" in r.getMessage()]
    assert len(lost) == 1, lost
    seconds = int(lost[0].split("lost ")[1].split(" s")[0])
    assert stall[1] - stall[0] - 12 <= seconds <= stall[1] - stall[0] + 12


def test_the_overlap_of_a_listen_is_at_least_one_window_of_the_transcriber():
    from launch_liftoff.transcribers.faster_whisper import WINDOW_S

    assert speech.OVERLAP_S >= WINDOW_S
    assert speech.OVERLAP_S == ytdlp.AUDIO_REACH_BACK_S  # the source reaches back as far


def _pcm(first, count):
    return (np.arange(first, first + count) % 30000 + 1).astype("<i2").tobytes()


def test_audio_that_comes_in_chunks_of_odd_length_keeps_whole_samples():
    now = {"t": 0.0}
    buffer = ytdlp._PcmBuffer(clock=lambda: NET + timedelta(seconds=now["t"]))
    everything = _pcm(0, 40000)
    at = 0
    for size in [7, 4001, 1, 12345, 3, 9999, 20]:  # odd sizes: a sample splits across chunks
        buffer.feed(everything[at : at + size])
        at += size
    buffer.feed(everything[at:] + b"\x7f")  # and the first byte of a sample that is not whole yet
    now["t"] += 3.0  # the time of the run has settled
    pcm, _ = buffer.tail(1.0)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert len(samples) == 16000
    assert (samples == np.frombuffer(everything, dtype="<i2")[-16000:]).all()


def test_the_start_of_a_clip_is_right_when_the_start_of_the_run_was_trimmed_away():
    now = {"t": 0.0}
    buffer = ytdlp._PcmBuffer(keep_s=4, clock=lambda: NET + timedelta(seconds=now["t"]))
    for k in range(5):  # five lumps of 2 s; the buffer keeps the last 4 s
        now["t"] = 2.0 * (k + 1)
        buffer.feed(_pcm(k * 2 * RATE, 2 * RATE))
    now["t"] += 3.0  # the time of the run has settled
    pcm, started = buffer.tail(30.0)
    assert len(pcm) == 4 * RATE * 2
    assert (started - NET).total_seconds() == pytest.approx(6.0)  # samples 6 s to 10 s


def test_a_tail_of_a_buffer_with_no_audio_is_empty_and_has_no_time():
    assert ytdlp._PcmBuffer(clock=lambda: NET).tail(5.0) == (b"", None)


# --- Round 3: a catch-up that takes time, phases, order, the count memory -----------------------

CATCH_UPS = [(1.0, 0.0), (1.0, 0.25), (1.0, 0.5), (0.25, 0.0), (0.25, 0.1), (0.25, 0.2)]


@pytest.mark.parametrize(("lump_s", "spacing_s"), CATCH_UPS)
@pytest.mark.parametrize("stall", [(100.0, 112.0), (100.0, 140.0), (100.0, 180.0)])
def test_a_stall_with_a_catch_up_that_takes_time_stores_each_second_once_and_logs_nothing(
    caplog, lump_s, spacing_s, stall
):
    sim = Sim(lump_s, stall=stall, mode="hold", catch_up_s=spacing_s)
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, stall[1] + 60.0)
    assert not [r for r in caplog.records if "lost" in r.getMessage()]
    assert sim.stream._pcm.runs == 1
    assert_no_gap(watch)
    if stall[1] < 160:  # a count that is 80 s old when the audio comes is older than the words kept
        assert_one_count_pulse(watch)


@pytest.mark.parametrize("lump_s", [1.0, 0.25])
@pytest.mark.parametrize("stall", [(100.0, 125.0), (100.0, 140.0), (100.0, 180.0)])
def test_a_stall_that_drops_audio_logs_one_line_and_hears_all_that_follows(caplog, lump_s, stall):
    sim = Sim(lump_s, stall=stall, mode="skip")
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, stall[1] + 45.0)
    lost = [r.getMessage() for r in caplog.records if "lost" in r.getMessage()]
    assert len(lost) == 1, lost
    seconds = int(lost[0].split("lost ")[1].split(" s")[0])
    assert abs(seconds - (stall[1] - stall[0])) <= 12
    assert sim.stream._pcm.runs == 2  # one new run for the stall
    assert_each_second_once(watch)
    # the words of the settle time carry the old time line and age out early: look past it
    after = [s for s in watch.seconds if s >= int(stall[1]) + 12]
    assert after == list(range(after[0], after[-1] + 1))
    assert after[0] <= int(stall[1]) + 14


def test_a_clip_that_starts_after_the_end_of_the_last_one_starts_a_new_run_in_the_transcriber():
    from tests.test_speech_real_audio_fixes import pcm_clip
    from tests.test_transcribers import transcriber_for

    heard = []

    class Spy:
        def transcribe(self, audio, **kwargs):
            heard.append(round(float(audio[0]) * 32768))
            return iter(()), None

    def ramp(first_s, seconds):
        samples = np.repeat(np.arange(int(first_s), int(first_s + seconds)) + 1, RATE)
        return pcm_clip(samples, start_s=first_s)

    transcriber = transcriber_for(Spy())
    transcriber.transcribe(ramp(0, 30))
    heard.clear()
    transcriber.transcribe(ramp(34, 30))  # 4 s after the end of the last clip
    assert heard[0] == 35  # the first window starts at the first second of the clip


def test_audio_at_the_start_of_a_new_run_is_a_clip_of_that_run_only():
    now = {"t": 0.0}
    buffer = ytdlp._PcmBuffer(clock=lambda: NET + timedelta(seconds=now["t"]))
    for k in range(20):  # real time for 20 s
        now["t"] = k + 1.0
        buffer.feed(_pcm(k * RATE, RATE))
    now["t"] += 3.0  # the time of the run has settled
    buffer.tail(5.0)
    now["t"] += 40.0  # a stall of 40 s, and then audio in real time again, 40 s late
    for k in range(20, 36):
        now["t"] += 1.0
        buffer.feed(_pcm(k * RATE, RATE))
    assert buffer.runs == 2  # the lag stayed at 40 s for AUDIO_SETTLE_S
    pcm, started = buffer.tail(150.0)
    assert len(pcm) == (36 - 20) * RATE * 2  # from the first sample that no clip had held
    assert (started - NET).total_seconds() == pytest.approx(now["t"] - 16.0)


def test_a_catch_up_that_is_still_under_way_is_not_a_new_run():
    now = {"t": 0.0}
    buffer = ytdlp._PcmBuffer(clock=lambda: NET + timedelta(seconds=now["t"]))
    for k in range(20):
        now["t"] = k + 1.0
        buffer.feed(_pcm(k * RATE, RATE))
    now["t"] += 3.0  # the time of the run has settled
    buffer.tail(5.0)
    now["t"] += 60.0  # a stall of 60 s, and then 1 s lumps each 0.5 s: the lag falls by 0.5 s/lump
    for k in range(20, 100):
        now["t"] += 0.5
        buffer.feed(_pcm(k * RATE, RATE))
    assert buffer.runs == 1


def _phase_case(seed):
    rng = random.Random(seed)
    lump_s = rng.choice([0.05, 0.1, 0.17, 0.3, 1.0])
    return {
        "lump_s": lump_s,
        "start_s": rng.random(),
        "first_s": 5.0 + 2.0 * rng.random(),
        "period": rng.choice([5.0, 5.8, 7.3]),
    }


@pytest.mark.parametrize("seed", range(60))
def test_each_second_is_stored_once_and_a_count_sent_once_whatever_the_phase(seed):
    case = _phase_case(seed)
    watch = Watch(Sim(case["lump_s"], start_s=case["start_s"]))
    watch.run(case["period"], 130.0, first_s=case["first_s"])
    assert_no_gap(watch)
    assert_one_count_pulse(watch)


def test_pieces_of_one_word_that_touch_at_a_window_edge_are_one_word():
    witness = _bare_witness()
    witness._remember([_heard("one", 0.0, 0.54)])
    new, _ = witness._remember([_heard("one", 0.54, 0.7)])
    assert new == []
    assert [(w.start, w.end) for w in witness._words] == [
        (_heard("one", 0, 0).start, _heard("one", 0.7, 0.7).start)
    ]


def test_the_words_are_kept_in_time_order_for_the_readers():
    witness = _bare_witness()
    witness._remember([_heard("late", 20, 20.4), _heard("early", 1, 1.4)])
    witness._remember([_heard("middle", 10, 10.4)])
    assert [w.text for w in witness._words] == ["early", "middle", "late"]


def test_the_memory_of_counts_stays_small_and_a_count_said_again_is_a_new_count():
    witness, out = _bare_witness(), []
    now = datetime(2026, 12, 20, tzinfo=UTC)
    for k in range(20):  # a count each 100 s: each one is new, and the old ones are forgotten
        base = 100.0 * k
        witness._remember(
            [
                _heard(n, base + i, base + i + 0.4)
                for i, n in enumerate(["ten", "nine", "eight", "seven"])
            ]
        )
        witness._emit_countdowns(out.append, now)
        witness._emit_countdowns(out.append, now)  # the same count heard again: no pulse
    assert len(out) == 20
    assert len(witness._counted) <= 8
    witness._remember(
        [_heard(n, 1930 + i, 1930.4 + i) for i, n in enumerate(["ten", "nine", "eight"])]
    )
    witness._emit_countdowns(out.append, now)  # said again 30 s later, inside the words kept
    assert len(out) == 21


def test_the_relations_between_the_constants_hold():
    from launch_liftoff.engine.params import EngineParams

    chunk = EngineParams().speech_chunk_s
    assert speech.MIN_LISTEN_S <= chunk  # the floor does not change the default
    assert speech.CLIP_S >= speech.OVERLAP_S + chunk  # a clip holds the last listen and the overlap
    assert speech.MAX_CLIP_S <= ytdlp.AUDIO_BUFFER_S
    assert ytdlp.AUDIO_MAX_LAG_S + ytdlp.AUDIO_SETTLE_S <= ytdlp.AUDIO_BUFFER_S
    assert ytdlp.AUDIO_REACH_BACK_S == speech.OVERLAP_S


# --- Round 5: the time of a word is the time of its audio on the wall clock ----------------------


def assert_on_the_wall_clock(watch, live_offset=0.0, tolerance=1.0, early_ok=None):
    """The time of each stored word is within ``tolerance`` s of the wall time of its audio.

    Stream second ``s`` is live at wall second ``s + live_offset`` (the lump that ends it comes at
    that time at the soonest; the ``Sim`` has no extra delay), and its word starts 0.1 s into it.
    ``early_ok`` is ``(second, s)``: the words of the stream seconds before ``second`` may be up
    to ``s`` seconds early (the settle time of a skip is on the old time line).
    """
    for word in watch.witness._words:
        second = second_of(word.text)
        error = (word.start - NET).total_seconds() - (second + 0.1 + live_offset)
        low = -tolerance
        if early_ok and second < early_ok[0]:
            low = -early_ok[1] - tolerance
        assert low <= error <= tolerance, (word.text, round(error, 2))


@pytest.mark.parametrize("lump_s", [0.12, 2.0])
def test_in_steady_state_the_words_are_on_the_wall_clock(lump_s):
    watch = Watch(Sim(lump_s))
    watch.run(5.8, 80.0)
    assert_on_the_wall_clock(watch)


def _burst(burst_s):
    """15 s of audio in ``burst_s`` s, then real time. Stream second ``s`` is live at
    ``s + burst_s - 15``."""

    def delivery(k):
        return burst_s * (k + 1) / 15 if k < 15 else burst_s + (k - 14) * 1.0

    return delivery


@pytest.mark.parametrize("first_listen_s", [0.0, 0.25, 1.0, 3.0])
@pytest.mark.parametrize("burst_s", [0.3, 1.5])
def test_a_start_up_burst_does_not_put_the_words_ahead_of_the_wall_clock(burst_s, first_listen_s):
    sim = Sim(1.0, delivery=_burst(burst_s))
    watch = Watch(sim)
    first = _burst(burst_s)(0)
    for offset in (0.0, 0.25, 1.0, 3.0):
        if offset <= first_listen_s:
            watch.listen(first + offset)
    watch.run(5.0, 120.0, first_s=first + first_listen_s + 5.0)
    assert_each_second_once(watch)
    assert_on_the_wall_clock(watch, live_offset=burst_s - 15.0, tolerance=2.0)


def test_a_hold_stall_with_a_fast_catch_up_keeps_the_words_on_the_wall_clock():
    watch = Watch(Sim(1.0, stall=(100.0, 140.0), mode="hold"))
    watch.run(5.0, 200.0)
    assert_on_the_wall_clock(watch)


def test_a_skip_puts_the_words_on_the_wall_clock_again_after_the_settle_time():
    stall = (100.0, 140.0)
    watch = Watch(Sim(1.0, stall=stall, mode="skip"))
    watch.run(5.0, stall[1] + 50.0)
    # the words of the settle time are on the old time line: early by the lag, 40 s here
    assert_on_the_wall_clock(watch, early_ok=(stall[1] + 12, 40.0))
    late = [w for w in watch.witness._words if second_of(w.text) >= stall[1] + 12]
    assert late  # and the later ones are on the wall clock to within a second


# --- Round 6: audio in the rhythm of the stream segments ---------------------------------------

LUMP_S = 0.125  # about the 0.12 s of audio that one read of the pipe gives


def segment_rhythm(seg_s, seed, *, burst_s=None, spread_s=0.3, max_jitter_s=0.5):
    """When each lump arrives, for a stream that is cut in segments of ``seg_s`` s.

    The lumps of a segment (``LUMP_S`` of audio each) come as a group spread over ``spread_s``,
    when the last sample of the segment is live plus a jitter of up to ``max_jitter_s`` (one for
    the group). With ``burst_s`` the first 15 s of audio come in that time, and stream second
    ``s`` is live at ``s + burst_s - 15`` after it (as in ``_burst``).
    """
    rng = random.Random(seed)
    jitter = [rng.uniform(0.0, max_jitter_s) for _ in range(2000)]
    per_segment = round(seg_s / LUMP_S)
    burst_lumps = round(15.0 / LUMP_S) if burst_s else 0
    offset = (burst_s - 15.0) if burst_s else 0.0

    def natural(k):
        if k < burst_lumps:
            return burst_s * (k + 1) / burst_lumps
        group, i = divmod(k, per_segment)
        return (group + 1) * seg_s + offset + jitter[group] + spread_s * (i + 1) / per_segment

    return natural


def _rhythm_sim(seg_s=5.0, seed=0, **kw):
    natural = segment_rhythm(seg_s, seed, **{k: kw.pop(k) for k in ("burst_s",) if k in kw})
    return Sim(LUMP_S, natural=natural, **kw)


@pytest.mark.parametrize("seg_s", [2.0, 5.0, 6.0])
def test_in_the_rhythm_of_the_segments_the_words_are_on_the_wall_clock(seg_s):
    watch = Watch(_rhythm_sim(seg_s, seed=1))
    watch.run(5.0, 100.0)
    assert_no_gap(watch)
    assert_on_the_wall_clock(watch, tolerance=1.5)


@pytest.mark.parametrize("seg_s", [2.0, 5.0, 6.0])
@pytest.mark.parametrize("skip_s", [16.0, 40.0, 80.0])
def test_a_skip_in_the_rhythm_of_the_segments_is_one_new_run_and_one_line(caplog, seg_s, skip_s):
    stall = (100.0, 100.0 + skip_s)
    sim = _rhythm_sim(seg_s, seed=2, stall=stall, mode="skip")
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, stall[1] + 50.0)
    lost = [r.getMessage() for r in caplog.records if "lost" in r.getMessage()]
    assert len(lost) == 1, lost
    assert abs(int(lost[0].split("lost ")[1].split(" s")[0]) - skip_s) <= 12
    assert sim.stream._pcm.runs == 2
    assert_each_second_once(watch)
    # the words of the settle time are on the old time line, early by the lag
    assert_on_the_wall_clock(watch, tolerance=1.5, early_ok=(stall[1] + 25, skip_s + seg_s))
    assert [w for w in watch.witness._words if second_of(w.text) >= stall[1] + 25]


@pytest.mark.parametrize("speed", [4.8, 1.44])
def test_a_hold_stall_in_the_rhythm_of_the_segments_is_no_new_run(caplog, speed):
    sim = _rhythm_sim(5.0, seed=3, stall=(100.0, 140.0), mode="hold", catch_up_s=LUMP_S / speed)
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, 140.0 + 40.0 / (speed - 1.0) + 40.0)
    assert not [r for r in caplog.records if "lost" in r.getMessage()]
    assert sim.stream._pcm.runs == 1
    assert_no_gap(watch)
    assert_on_the_wall_clock(watch, tolerance=1.5)


@pytest.mark.parametrize("burst_s", [0.3, 1.4])
def test_a_start_up_burst_and_then_the_rhythm_of_the_segments_keep_the_words_on_the_wall_clock(
    burst_s,
):
    watch = Watch(_rhythm_sim(5.0, seed=4, burst_s=burst_s))
    watch.run(5.0, 120.0, first_s=1.0)
    assert_each_second_once(watch)
    assert_on_the_wall_clock(watch, live_offset=burst_s - 15.0, tolerance=2.0)


@pytest.mark.parametrize("seed", range(60))
def test_the_first_clip_comes_soon_after_the_first_lump_and_no_listen_after_it_is_empty(seed):
    rng = random.Random(1000 + seed)
    burst_s = rng.choice([None, 0.3, 1.4])
    sim = _rhythm_sim(5.0, seed=seed, burst_s=burst_s)
    watch = Watch(sim)
    first_lump = sim._delivery(0)
    watch.run(5.0, 80.0, first_s=first_lump + 5.0 * rng.random())
    got = [ok for _, ok in watch.got]
    first_clip = got.index(True)
    assert watch.got[first_clip][0] <= first_lump + 20.0
    assert all(got[first_clip:])


# --- Round 7: skips and stalls that the 15 s limit does not tell apart (Tasks#1949) -------------


def hold_windows(natural, windows, catch_up_s, count=4000):
    """A delivery in which a lump that is due inside a window of ``windows`` ((from, to) wall
    seconds) comes at its end, and a backlog comes ``catch_up_s`` apart (one lump after the other).
    The windows are met in delivery time, so a second one can fall inside a catch-up."""
    out, previous = [], -1e9
    for k in range(count):
        at = max(natural(k), previous)
        for begin, end in windows:
            if begin <= at < end:
                at = end
        out.append(at)
        previous = at + catch_up_s if at > natural(k) else at
    return lambda k: out[k]


def _lost_lines(caplog):
    return [r.getMessage() for r in caplog.records if "lost" in r.getMessage()]


@pytest.mark.parametrize("seg_s", [2.0, 5.0, 6.0])
@pytest.mark.parametrize("skip_s", [5.0, 8.0, 10.0, 12.0])
def test_a_small_skip_in_the_rhythm_of_the_segments_is_a_new_run_and_the_words_follow_the_wall(
    caplog, seg_s, skip_s
):
    # Case 1: a skip of 12 s or less left the words 5 to 10 s early for the rest of the run.
    stall = (100.0, 100.0 + skip_s)
    sim = _rhythm_sim(seg_s, seed=2, stall=stall, mode="skip")
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, stall[1] + 80.0)
    assert sim.stream._pcm.runs == 2
    assert len(_lost_lines(caplog)) == 1, _lost_lines(caplog)
    assert_each_second_once(watch)
    assert_on_the_wall_clock(watch, tolerance=1.5)
    assert [w for w in watch.witness._words if second_of(w.text) >= stall[1] + 30]


@pytest.mark.parametrize("seg_s", [2.0, 5.0, 6.0])
@pytest.mark.parametrize("skip_s", [16.0, 40.0, 80.0])
def test_the_words_of_the_settle_time_after_a_skip_are_on_the_wall_clock(seg_s, skip_s):
    # Case 3: the words of the settle time (about 10 s) kept the old time line, early by the skip.
    stall = (100.0, 100.0 + skip_s)
    watch = Watch(_rhythm_sim(seg_s, seed=2, stall=stall, mode="skip"))
    watch.run(5.0, stall[1] + 60.0)
    assert_each_second_once(watch)
    assert_on_the_wall_clock(watch, tolerance=1.5)
    assert [
        w
        for w in watch.witness._words
        if second_of(w.text) in range(int(stall[1]), int(stall[1]) + 12)
    ]


@pytest.mark.parametrize("catch_up_s", [0.1, 0.06])
@pytest.mark.parametrize("second_hold", [(140.0, 152.0), (135.0, 147.0)])
def test_a_second_stall_while_the_first_catch_up_is_under_way_is_no_new_run(
    caplog, catch_up_s, second_hold
):
    # Case 2: hold 30 s, catch up, hold 12 s: a new run and "speech lost" though nothing was lost.
    natural = segment_rhythm(5.0, 3)
    windows = [(100.0, 130.0), second_hold]
    sim = Sim(LUMP_S, delivery=hold_windows(natural, windows, catch_up_s))
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, 330.0)
    assert sim.stream._pcm.runs == 1
    assert not _lost_lines(caplog)
    assert_on_the_wall_clock(watch, tolerance=1.5)


# 260.0 is a control: the troughs are back at the base by then, so it passes on the old code too.
@pytest.mark.parametrize("second_start", [190.0, 230.0, 260.0])
def test_a_second_stall_60_to_130_s_into_a_slow_catch_up_is_no_new_run(caplog, second_start):
    # A hold of 30 s and a catch-up at 1.25 times real time (150 s): the troughs fall but stay
    # over the older ones. A second stall 60, 100 or 130 s into it must not start a new run:
    # the cap counts the time spent suspect, not the time since the first rise.
    natural = segment_rhythm(5.0, 3)
    windows = [(100.0, 130.0), (second_start, second_start + 12.0)]
    sim = Sim(LUMP_S, delivery=hold_windows(natural, windows, 0.1))
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, 420.0)
    assert sim.stream._pcm.runs == 1
    assert not _lost_lines(caplog)
    assert_on_the_wall_clock(watch, tolerance=1.5)


def test_a_late_segment_is_no_skip(caplog):
    # a segment that comes 5 s late, with the next on time: the troughs rise and fall again
    sim = Sim(LUMP_S, delivery=hold_windows(segment_rhythm(5.0, 5), [(100.0, 105.0)], 0.03))
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, 200.0)
    assert sim.stream._pcm.runs == 1
    assert not _lost_lines(caplog)
    assert_no_gap(watch)
    assert_on_the_wall_clock(watch, tolerance=1.5)


def test_a_lag_that_creeps_up_by_less_than_a_second_a_minute_is_no_skip(caplog):
    # real streams were measured to run 0.8 s a minute slow for minutes; that is no step
    natural = segment_rhythm(5.0, 6)
    sim = Sim(LUMP_S, natural=lambda k: natural(k) * 1.0133)
    watch = Watch(sim)
    with caplog.at_level(logging.WARNING, logger=speech.__name__):
        watch.run(5.0, 600.0)
    assert sim.stream._pcm.runs == 1
    assert not _lost_lines(caplog)
    assert_each_second_once(watch)


@pytest.mark.parametrize(("speed", "runs"), [(1.5, 1), (1.05, 2)])
def test_a_catch_up_under_1_1_times_real_time_counts_as_a_skip(speed, runs):
    # Case 4, accepted: the troughs of the lag fall by less than AUDIO_FALL_S in the settle time,
    # so the stall cannot be told from a skip. A catch-up of 1.5 times is a catch-up.
    now = {"t": 0.0}
    buffer = ytdlp._PcmBuffer(clock=lambda: NET + timedelta(seconds=now["t"]))
    for k in range(40):  # 1 s lumps in real time
        now["t"] = k + 1.0
        buffer.feed(_pcm(k * RATE, RATE))
    now["t"] += 20.0  # a stall of 20 s, then 1 s lumps each 1 / speed s
    for k in range(40, 40 + int(60 * speed)):
        now["t"] += 1.0 / speed
        buffer.feed(_pcm(k * RATE, RATE))
    assert buffer.runs == runs


def test_no_clip_is_given_in_the_settle_time_after_a_skip():
    # the troughs rose by the size of a skip and have not fallen: a clip would be on the old line
    stall = (100.0, 140.0)
    watch = Watch(_rhythm_sim(5.0, seed=2, stall=stall, mode="skip"))
    watch.run(5.0, stall[1] + 40.0)
    during = [ok for t, ok in watch.got if stall[1] < t < stall[1] + 10.0]
    assert during
    assert not any(during)
    assert any(ok for t, ok in watch.got if t >= stall[1] + 30.0)  # and the listens go on


# --- Round 8: the review of Tasks#1949 ---------------------------------------------------------


def _clips(sim, step_s, end_s, ask_s=30.0, begin_s=6.0):
    """Ask for a clip each ``step_s`` of wall time: a list of (wall second, clip or None, runs)."""
    out, t = [], begin_s
    while t <= end_s:
        sim.advance_to(t)
        out.append((t, sim.stream.audio(ask_s), sim.stream._pcm.runs))
        t += step_s
    return out


def _longest_gap(clips):
    """The longest wall time between two clips (or the start and the end)."""
    times = [t for t, clip, _ in clips if clip is not None]
    return max(b - a for a, b in zip([clips[0][0], *times], [*times, clips[-1][0]], strict=True))


def _assert_no_time_changes_in_a_run(clips):
    """No sample changes its time inside a run, and no two samples share a time (not in one run,
    and not across runs: a new run starts after the end of the one before)."""
    seen, owner = {}, {}
    for _, clip, runs in clips:
        if clip is None:
            continue
        for label, at in _label_times(clip).items():
            if (runs, label) in seen:
                assert seen[(runs, label)] == at, (runs, label)
            seen[(runs, label)] = at
            assert owner.setdefault(at, label) == label, (at, owner[at], label, runs)


@pytest.mark.parametrize("every_s", [6.0, 8.0, 12.0, 15.0])
def test_rises_of_the_lag_that_keep_coming_do_not_hold_the_clips_back_for_ever(every_s):
    # the trough rises by 2 s each ``every_s``: a stream at 0.83 times real time, or a small skip
    sim = Sim(1.0, natural=lambda k: k + 1.0 + 2.0 * (k // every_s))
    clips = _clips(sim, 1.0, 300.0)
    assert sum(clip is not None for _, clip, _ in clips) > 100
    assert _longest_gap(clips) <= ytdlp.AUDIO_SUSPECT_MAX_S + 12.0
    _assert_no_time_changes_in_a_run(clips)


def _hold_and_burst(period_s, high_s, low_s, quiet_s=60):
    """Delivery of 1 s lumps for a stream that is on time for ``quiet_s`` and then ``high_s`` late,
    except for one lump in each ``period_s``, which is ``low_s`` late: the lumps before it come with
    it (a burst), and the trough of the lag falls to ``low_s`` for the 10 s of the window and then
    rises to ``high_s``: a fall and a rise again and again, all over the older troughs."""
    count = 800
    natural = [
        k + 1.0 + (0.0 if k < quiet_s else low_s if (k - quiet_s) % period_s == 0 else high_s)
        for k in range(count)
    ]
    for k in range(count - 2, -1, -1):  # lumps keep their order: a burst brings the earlier ones
        natural[k] = min(natural[k], natural[k + 1])
    return lambda k: natural[k]


@pytest.mark.parametrize(
    ("period_s", "begin_s", "suspect_s"), [(15, 75.0, 5), (15, 79.0, 5), (13, 77.0, 3)]
)
def test_a_trough_that_falls_and_rises_again_and_again_cannot_hold_the_clips_back_for_ever(
    period_s, begin_s, suspect_s
):
    # Tasks#1975: each rise that followed a fall started the 30 s cap again, so a listen that came
    # in step with the rises met a suspect state every time and got no clip (525 s of 600 s).
    # The cap now adds up the suspect time: the gap is at most the cap over the share of the time
    # that the state is suspect (3 s of 13 at the least, as a fall counts 3 s after its rise), and
    # the worst of these cases is 117 s.
    sim = Sim(1.0, delivery=_hold_and_burst(period_s, 6.0, 4.0))
    clips = _clips(sim, float(period_s), 700.0, ask_s=30.0, begin_s=begin_s)
    bound = ytdlp.AUDIO_SUSPECT_MAX_S * period_s / suspect_s + period_s
    assert _longest_gap(clips) <= bound, _longest_gap(clips)
    assert sim.stream._pcm.runs >= 2  # the cap started a new run
    _assert_no_time_changes_in_a_run(clips)


def _suspect_lines(caplog):
    """The (start, end) INFO lines of the suspect state, in order."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == ytdlp.__name__ and "audio time suspect" in r.getMessage()
    ]


def test_a_catch_up_logs_a_suspect_period_that_ends_with_the_fall_of_the_troughs(caplog):
    sim = Sim(LUMP_S, delivery=hold_windows(segment_rhythm(5.0, 3), [(100.0, 130.0)], 0.1))
    with caplog.at_level(logging.INFO, logger=ytdlp.__name__):
        _clips(sim, 1.0, 330.0, ask_s=20.0)
    ends = [line for line in _suspect_lines(caplog) if "ended" in line]
    assert ends, _suspect_lines(caplog)
    assert ends[0].endswith(": fell")
    assert not [line for line in ends if line.endswith((": cap", ": new run"))]
    assert sim.stream._pcm.runs == 1


def test_a_late_segment_logs_when_the_suspect_state_starts_and_that_it_settled(caplog):
    sim = Sim(LUMP_S, delivery=hold_windows(segment_rhythm(5.0, 5), [(100.0, 105.0)], 0.03))
    with caplog.at_level(logging.INFO, logger=ytdlp.__name__):
        _clips(sim, 1.0, 200.0, ask_s=20.0)
    lines = _suspect_lines(caplog)
    assert len(lines) == 2, lines
    assert lines[0].startswith("audio time suspect: the lag rose")
    assert lines[1].startswith("audio time suspect ended after ")
    assert lines[1].endswith(": settled")
    assert 0 <= int(lines[1].split("after ")[1].split(" s")[0]) <= 12


@pytest.mark.parametrize("skip_s", [16.0, 40.0])
def test_a_skip_logs_one_suspect_period_that_ends_in_a_new_run(caplog, skip_s):
    stall = (100.0, 100.0 + skip_s)
    sim = _rhythm_sim(5.0, seed=2, stall=stall, mode="skip")
    with caplog.at_level(logging.INFO, logger=ytdlp.__name__):
        _clips(sim, 1.0, stall[1] + 60.0, ask_s=20.0)
    lines = _suspect_lines(caplog)
    assert len(lines) == 2, lines
    assert lines[1].endswith(": new run")
    assert 9 <= int(lines[1].split("after ")[1].split(" s")[0]) <= 15  # about RUN_SETTLE_S
    assert sim.stream._pcm.runs == 2


def test_rises_that_keep_coming_log_a_suspect_period_that_ends_at_the_cap(caplog):
    sim = Sim(1.0, natural=lambda k: k + 1.0 + 2.0 * (k // 8.0))
    with caplog.at_level(logging.INFO, logger=ytdlp.__name__):
        _clips(sim, 1.0, 120.0)
    lines = _suspect_lines(caplog)
    assert len(lines) >= 2 and len(lines) % 2 == 0, lines
    assert lines[0].startswith("audio time suspect: ")
    assert lines[1].endswith(": cap")
    assert int(lines[1].split("after ")[1].split(" s")[0]) == int(ytdlp.AUDIO_SUSPECT_MAX_S)
    # a start and an end for each period, and never two starts or two ends in a row
    assert all(
        line.startswith("audio time suspect ended") == (i % 2 == 1) for i, line in enumerate(lines)
    )


def test_a_hold_stall_with_a_catch_up_gives_no_time_to_two_samples():
    sim = _rhythm_sim(5.0, seed=3, stall=(100.0, 140.0), mode="hold", catch_up_s=LUMP_S / 4.8)
    clips = _clips(sim, 1.0, 260.0, ask_s=20.0)
    assert sim.stream._pcm.runs == 1
    _assert_no_time_changes_in_a_run(clips)


def test_a_reader_that_runs_slow_for_good_is_never_more_than_the_limit_behind():
    # 0.95 times real time for 2 hours: the lag grows 3 s a minute, and a new run starts each
    # time the trough is AUDIO_MAX_LAG_S over the first of the run
    sim = Sim(5.0, natural=lambda k: (k + 1) * 5.0 / 0.95)
    worst, t, clips = 0.0, 6.0, []
    while t <= 7200.0:
        sim.advance_to(t)
        clip = sim.stream.audio(10.0)
        clips.append((t, clip, sim.stream._pcm.runs))
        if clip is not None:
            end = clip.started_at + timedelta(seconds=clip.duration_s)
            worst = max(worst, (sim.clock() - end).total_seconds())
        t += 5.0
    assert worst <= ytdlp.AUDIO_MAX_LAG_S + ytdlp.AUDIO_TROUGH_WINDOW_S + 5.0
    # 15 s of lag at 0.05 s per s is 300 s, and each run needs the window before it can see it
    assert 20 <= sim.stream._pcm.runs <= 26, sim.stream._pcm.runs
    _assert_no_time_changes_in_a_run(clips)


@pytest.mark.parametrize("skip_s", [4.0, 6.0, 9.0])
def test_a_clip_given_in_the_blind_gap_of_a_small_skip_is_early_by_the_skip_at_most(skip_s):
    # Pre-skip troughs stay in the window for (10 - skip) s: a clip in that time holds audio after
    # the skip on the old line. It is early by the skip at most, for about 10 s of audio, and
    # every sample after the new run began is on the wall clock.
    stall = (100.0, 100.0 + skip_s)
    sim = _rhythm_sim(5.0, seed=2, stall=stall, mode="skip")
    clips = _clips(sim, 1.0, stall[1] + 60.0, ask_s=20.0, begin_s=90.0)
    early, late_ok = set(), 0
    for _, clip, runs in clips:
        if clip is None:
            continue
        for label, at in _label_times(clip).items():
            error = (at - NET).total_seconds() - (label - 1)  # label = stream second + 1
            if label - 1 < stall[1]:
                continue
            if runs == 1:
                assert -skip_s - 1.5 <= error <= 1.5, (label, error)
                early.add(label)
            else:
                assert abs(error) <= 1.5, (label, error)
                late_ok += 1
    assert len(early) <= 12
    assert late_ok > 20
    _assert_no_time_changes_in_a_run(clips)


def test_a_skip_in_a_stream_of_segments_of_10_seconds_is_seen_and_the_clips_come():
    stall = (130.0, 150.0)
    sim = _rhythm_sim(10.0, seed=2, stall=stall, mode="skip")
    clips = _clips(sim, 2.0, 300.0, ask_s=30.0, begin_s=14.0)
    assert sim.stream._pcm.runs == 2
    assert _longest_gap(clips) <= ytdlp.AUDIO_SUSPECT_MAX_S + 12.0
    labels = _label_times([c for _, c, _ in clips if c is not None][-1])
    label = max(labels)
    assert abs((labels[label] - NET).total_seconds() - (label - 1)) <= 3.0
    _assert_no_time_changes_in_a_run(clips)


@pytest.mark.parametrize("skip_at_s", [2.0, 6.0, 12.0, 25.0])
def test_a_skip_in_the_first_seconds_of_a_run_is_seen_though_late(skip_at_s):
    stall = (skip_at_s, skip_at_s + 20.0)
    sim = _rhythm_sim(5.0, seed=2, stall=stall, mode="skip")
    clips = _clips(sim, 1.0, 150.0, ask_s=20.0, begin_s=1.0)
    last = [(c, r) for _, c, r in clips if c is not None][-1]
    labels = _label_times(last[0])
    label = max(labels)
    error = (labels[label] - NET).total_seconds() - (label - 1)
    assert abs(error) <= 3.0, (error, last[1])
    _assert_no_time_changes_in_a_run(clips)


def test_a_skip_in_the_first_seconds_after_a_reopen_is_seen_though_late():
    sim = _rhythm_sim(5.0, seed=2, stall=(70.0, 90.0), mode="skip")
    sim.advance_to(60.0)
    sim.stream._pcm.reopen()  # a new ffmpeg: the first chunk starts a new run
    clips = _clips(sim, 1.0, 200.0, ask_s=20.0, begin_s=60.0)
    last = [c for _, c, _ in clips if c is not None][-1]
    labels = _label_times(last)
    label = max(labels)
    error = (labels[label] - NET).total_seconds() - (label - 1)
    assert abs(error) <= 3.0
    _assert_no_time_changes_in_a_run(clips)
