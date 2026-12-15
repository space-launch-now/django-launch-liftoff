"""Tasks#1948: one spoken word gives one word at the edge of a 10 s window.

The fake model hears a scripted speech on a made-up clip. Each sample of the clip holds its own
time (10 ms units), so the model knows where the window it was given was cut, and it hears the way
a real model does at an edge: a word that the window cuts comes back as a piece.
"""

import io
import types
import wave
from datetime import timedelta

import numpy as np
import pytest

from launch_liftoff.transcribers import FasterWhisperTranscriber
from launch_liftoff.types import AudioClip
from tests.test_transcribers import (
    RATE,
    START,
    FakeModel,
    fw_segment,
    fw_word,
    transcriber_for,
    wav_clip,
)

UNIT = 160  # samples that hold one time value: 10 ms


def timed_clip(start_s: float, seconds: float) -> AudioClip:
    """A clip whose samples count 10 ms units from the stream start (up to 327 s)."""
    first = round(start_s * RATE)
    count = round(seconds * RATE)
    units = (np.arange(first, first + count) // UNIT).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(units.tobytes())
    return AudioClip(
        data=out.getvalue(),
        started_at=START + timedelta(seconds=start_s),
        duration_s=seconds,
    )


class EdgeModel:
    """Hears ``spoken`` ((start, end, text) in stream seconds) through the window it is given.

    A word inside the window comes whole, with the times of the window. A word that the end of
    the window cuts comes as its first half, ending at the cut. A word that the start of the
    window cuts comes as its second half, starting at the cut. ``split`` maps a word to its two
    halves.
    """

    def __init__(self, spoken, split=None):
        self.spoken = spoken
        self.split = split or {}
        self.calls = []  # (window start, window end)

    def transcribe(self, audio, **kwargs):
        origin = origin_of(audio)
        end = origin + len(audio) / RATE
        self.calls.append((origin, end))
        words = []
        for start, stop, text in self.spoken:
            if stop <= origin or start >= end:
                continue
            first, second = self.split.get(text, (text[: len(text) // 2], text[len(text) // 2 :]))
            if start < origin:  # the start of the window cuts it
                words.append((origin, stop, second))
            elif stop > end:  # the end of the window cuts it
                words.append((start, end, first))
            else:
                words.append((start, stop, text))
        seg_words = [
            types.SimpleNamespace(start=s - origin, end=e - origin, word=" " + t, probability=0.9)
            for s, e, t in words
        ]
        segments = []
        if seg_words:
            segments.append(
                types.SimpleNamespace(
                    start=seg_words[0].start,
                    end=seg_words[-1].end,
                    text="".join(w.word for w in seg_words),
                    words=seg_words,
                )
            )
        return iter(segments), types.SimpleNamespace(language="en")


def origin_of(audio) -> float:
    """The stream second at which the window starts, read from its first sample."""
    return round(float(audio[0]) * 32768) * UNIT / RATE


def heard(segments):
    return [(w.start_s, w.text) for s in segments for w in s.words]


def test_a_word_across_the_end_of_a_window_comes_once():
    # "someday" lies on the 10 s edge: window 0 (0 to 10 s) hears "some", window 2 (10 to 20 s)
    # hears "day". The old transcriber gave "some", "someday" and "day".
    spoken = [(8.6, 9.0, "five"), (9.7, 10.4, "someday"), (12.0, 12.4, "four")]
    model = EdgeModel(spoken)
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, 22))
    assert heard(segments) == [(8.6, "five"), (9.7, "someday"), (12.0, "four")]


def test_each_word_comes_once_over_a_run_of_windows():
    # One word a second over 40 s: some of them lie on the edges of the windows, at 5 s steps.
    spoken = [(k + 0.7, k + 1.3, f"w{k}") for k in range(40)]
    model = EdgeModel(spoken)
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, 42))
    assert [t for _, t in heard(segments)] == [t for _, _, t in spoken]
    assert [round(s, 3) for s, _ in heard(segments)] == [round(s, 3) for s, _, _ in spoken]


def test_a_word_across_a_seam_that_a_window_hears_in_pieces_comes_once():
    # The window that owns 7.5 s on hears the word "seventy" (7.4 to 8.1 s) as "seven" and "ty"
    # when its own cut falls inside it; the window before has it whole. Only the first counts.
    spoken = [(7.4, 8.1, "seventy")]

    class Pieces(EdgeModel):
        def transcribe(self, audio, **kwargs):
            origin = origin_of(audio)
            if origin == 5.0:  # the second window hears two pieces of the word
                words = [(7.4, 7.7, "seven"), (7.7, 8.1, "ty")]
                seg = types.SimpleNamespace(
                    start=2.4,
                    end=3.1,
                    text=" seven ty",
                    words=[
                        types.SimpleNamespace(start=s - 5, end=e - 5, word=" " + t, probability=1)
                        for s, e, t in words
                    ],
                )
                return iter([seg]), types.SimpleNamespace(language="en")
            return super().transcribe(audio, **kwargs)

    segments = FasterWhisperTranscriber(lambda: Pieces(spoken)).transcribe(timed_clip(0, 15))
    assert heard(segments) == [(7.4, "seventy")]


@pytest.mark.parametrize(("seconds", "at"), [(12, 11.0), (15, 14.0)])
def test_a_word_just_spoken_comes_with_the_first_clip_that_holds_it(seconds, at):
    # The newest words of a clip come at once: no wait for the next window. A 12 s clip ends in
    # a window that it cuts short; a 15 s clip ends in a whole window, whose zone stops at 12.5 s.
    # The word keeps its time in both.
    model = EdgeModel([(at, at + 0.4, "one")])
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, seconds))
    assert heard(segments) == [(at, "one")]


class MarginOnly(EdgeModel):
    """Hears ``word`` only in the window that starts at ``origin``, and nothing in the others."""

    def __init__(self, origin, word):
        super().__init__([])
        self.origin, self.word = origin, word

    def transcribe(self, audio, **kwargs):
        origin = origin_of(audio)
        if origin != self.origin:
            return iter(()), None
        start, end, text = self.word
        word = types.SimpleNamespace(start=start - origin, end=end - origin, word=" " + text)
        seg = types.SimpleNamespace(start=word.start, end=word.end, text=word.word, words=[word])
        return iter([seg]), types.SimpleNamespace(language="en")


def test_a_word_that_only_the_edge_of_a_window_heard_is_not_given():
    # The window that starts at 5 s hears "um" at 5.5 s, 0.5 s from its start, inside the zone of
    # the window before it (which heard nothing there). The zone of a window is where it decides.
    model = MarginOnly(5.0, (5.5, 5.8, "um"))
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, 22))
    assert heard(segments) == []


def test_calls_that_follow_each_other_give_each_word_once():
    # A clip each 5 s of 20 s (the way the speech witness asks): over the calls, each spoken word
    # comes from the transcriber, never twice in one call, and its time does not move. A word at
    # the end of a clip comes tentatively and again, whole, in a later call.
    spoken = [(k * 1.1 + 0.2, k * 1.1 + 0.7, f"w{k}") for k in range(30)]
    model = EdgeModel(spoken)
    transcriber = FasterWhisperTranscriber(lambda: model)
    seen: dict[str, set[float]] = {}
    for end in range(20, 36, 5):
        begin = max(0, end - 20)
        words = [
            (begin + s, t) for s, t in heard(transcriber.transcribe(timed_clip(begin, end - begin)))
        ]
        assert len({t for _, t in words}) == len(words)  # no word twice in one call
        for at, text in words:
            seen.setdefault(text, set()).add(round(at, 3))
    for start, stop, text in spoken:
        if stop < 33:  # whole in the audio of the last call
            assert text in seen, text
            assert seen[text] == {round(start, 3)}  # whole words come at their own time


def test_a_clip_that_starts_after_a_grid_point_still_gives_the_words_of_its_first_window():
    # The second clip starts at 8 s, so its first window starts at 10 s and the window before it
    # (5 s) is not in it. The window at 10 s gives its words from its own start.
    spoken = [(10.2, 10.6, "one")]
    model = EdgeModel(spoken)
    transcriber = FasterWhisperTranscriber(lambda: model)
    transcriber.transcribe(timed_clip(0, 12))
    segments = transcriber.transcribe(timed_clip(8, 12))
    assert [(round(8 + s, 3), t) for s, t in heard(segments)] == [(10.2, "one")]


def test_the_first_words_of_a_run_are_kept():
    # No window lies before the first one: its zone starts at its own start.
    model = EdgeModel([(0.3, 0.7, "go")])
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, 22))
    assert heard(segments) == [(0.3, "go")]


def test_windows_that_do_not_overlap_have_no_margin():
    # window 4 s, step 4 s: no overlap, so no edge to keep away from; each word comes once.
    model = EdgeModel([(1.0, 1.4, "a"), (5.0, 5.4, "b")])
    segments = FasterWhisperTranscriber(lambda: model, window_s=4, step_s=4).transcribe(
        timed_clip(0, 9)
    )
    assert heard(segments) == [(1.0, "a"), (5.0, "b")]


def test_the_same_word_three_times_0_4_s_apart_across_a_seam_keeps_all_three():
    # The zone seam of the first two windows is at 7.5 s.
    spoken = [(7.0, 7.3, "hold"), (7.4, 7.7, "hold"), (7.8, 8.1, "hold")]
    model = EdgeModel(spoken)
    segments = FasterWhisperTranscriber(lambda: model).transcribe(timed_clip(0, 15))
    assert heard(segments) == [(7.0, "hold"), (7.4, "hold"), (7.8, "hold")]


def test_a_repeat_inside_a_stretched_word_of_the_window_before_is_kept():
    # The window before the seam gave "hold" at 7.3 to 8.2 s (a stretched end); the next window
    # hears the second "hold" at 7.7 to 8.0 s, inside it. Same text: a word of its own.
    first = [fw_segment(7.3, 8.2, [fw_word(7.3, 8.2, " hold")])]
    second = [fw_segment(2.7, 3.0, [fw_word(2.7, 3.0, " hold")])]  # 7.7 s in the clip
    model = FakeModel([first, second])
    segments = transcriber_for(model).transcribe(wav_clip(15))
    assert [(w.start_s, w.text) for s in segments for w in s.words] == [
        (7.3, "hold"),
        (7.7, "hold"),
    ]


def test_a_fast_count_with_stretched_ends_keeps_every_word():
    # "three" lasts to 8.1 s, past the middle of "two" (7.7 to 8.3 s), which the next window gives.
    first = [fw_segment(7.2, 8.1, [fw_word(7.2, 8.1, " three")])]
    second = [
        fw_segment(
            2.7,
            4.0,
            [fw_word(2.7, 3.3, " two"), fw_word(3.2, 4.0, " one")],
        )
    ]
    segments = transcriber_for(FakeModel([first, second])).transcribe(wav_clip(15))
    assert [w.text for s in segments for w in s.words] == ["three", "two", "one"]


def test_a_piece_of_a_word_is_still_dropped():
    first = [fw_segment(7.4, 8.1, [fw_word(7.4, 8.1, " seventy")])]
    second = [fw_segment(2.7, 3.1, [fw_word(2.7, 3.1, " ty")])]  # 7.7 to 8.1 s
    segments = transcriber_for(FakeModel([first, second])).transcribe(wav_clip(15))
    assert [w.text for s in segments for w in s.words] == ["seventy"]


def test_a_word_at_8_5_s_reaches_the_caller_when_the_next_clip_starts_at_8_s():
    # Call 1 is 0 to 12 s: the word comes as a word of its newest window. Call 2 starts at 8 s,
    # so its first window starts at 10 s and none of its windows holds 8.5 s in a zone.
    model = EdgeModel([(8.5, 8.9, "go")])
    transcriber = FasterWhisperTranscriber(lambda: model)
    first = heard(transcriber.transcribe(timed_clip(0, 12)))
    second = [(8 + s, t) for s, t in heard(transcriber.transcribe(timed_clip(8, 12)))]
    assert (8.5, "go") in first + second
    assert (8.5, "go") in first  # given at once, not by the second call


STREAM_BASE = 10_000  # a second stream's samples count from here, so the two sound different


def stream_clip(base: int, start_s: float, seconds: float) -> AudioClip:
    clip = timed_clip(start_s, seconds)
    with wave.open(io.BytesIO(clip.data), "rb") as wav:
        units = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") + base
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(units.astype("<i2").tobytes())
    return AudioClip(data=out.getvalue(), started_at=clip.started_at, duration_s=seconds)


class TwoStreamModel:
    """Hears the speech of the stream that the window comes from (told by the sample base)."""

    def __init__(self, speech_by_base):
        self.models = {base: EdgeModel(spoken) for base, spoken in speech_by_base.items()}

    def transcribe(self, audio, **kwargs):
        value = round(float(audio[0]) * 32768)
        base = value - value % STREAM_BASE
        shifted = (audio - np.float32(base / 32768)).astype(np.float32)
        return self.models[base].transcribe(shifted, **kwargs)


def listen(transcriber, base, end):
    """One call of the listen at ``end`` seconds: a clip of up to 20 s of the stream ``base``."""
    clip = stream_clip(base, max(0, end - 20), min(end, 20))
    return heard(transcriber.transcribe(clip, stream=base))


def test_two_streams_through_one_transcriber_give_what_each_gives_alone():
    # Both streams share wall time and say the same word at the same second ("go" at 12.0 s), so
    # one memory for both would drop one of them as a repeat and start a new run at each call.
    speech = {
        0: [(k * 1.3 + 0.2, k * 1.3 + 0.6, f"a{k}") for k in range(30)] + [(12.0, 12.4, "go")],
        STREAM_BASE: [(k * 1.7 + 0.4, k * 1.7 + 0.9, f"b{k}") for k in range(22)]
        + [(12.0, 12.4, "go")],
    }
    model = TwoStreamModel(speech)
    ends = range(20, 41, 5)
    alone = {
        base: [listen(solo, base, end) for end in ends]
        for base in speech
        for solo in [FasterWhisperTranscriber(lambda: model)]
    }
    shared = FasterWhisperTranscriber(lambda: model)
    together: dict[int, list] = {base: [] for base in speech}
    for end in ends:  # the two streams take turns at each listen
        for base in speech:
            together[base].append(listen(shared, base, end))
    assert together == alone
    assert all(any(t == "go" for call in calls for _, t in call) for calls in together.values())


def test_the_newest_streams_are_kept_and_an_old_one_that_comes_back_starts_clean():
    cap = 3
    spoken = [(k + 0.7, k + 1.3, f"w{k}") for k in range(15)]
    model = EdgeModel(spoken)
    transcriber = FasterWhisperTranscriber(lambda: model, max_streams=cap)
    first = heard(transcriber.transcribe(timed_clip(0, 12), stream="s0"))
    for name in ("s1", "s2", "s3"):  # one more than the cap: s0 is the oldest and goes
        transcriber.transcribe(timed_clip(0, 12), stream=name)
    assert list(transcriber._run_memory) == ["s1", "s2", "s3"]
    again = heard(transcriber.transcribe(timed_clip(0, 12), stream="s0"))
    assert again == first  # a clean run gives what the first run gave
    assert len(transcriber._run_memory) == cap
    assert "s1" not in transcriber._run_memory  # the oldest of the rest went in its turn
