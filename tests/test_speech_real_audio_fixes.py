"""Fixes from the real-audio check of the speech path (Tasks#1894). No audio, no weights, no
network: the model is a fake that records what it is given."""

import inspect
import io
import sys
import wave
from datetime import timedelta

import numpy as np
import pytest

from launch_liftoff.engine.witnesses.speech import COUNTDOWN_KIND, SpeechWitness
from launch_liftoff.errors import LiftoffError
from launch_liftoff.testing import RecordedVision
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


def clip_at(seconds: float, start_s: float = 0.0) -> AudioClip:
    """A silent clip of ``seconds`` that starts ``start_s`` after the first test clip."""
    clip = wav_clip(seconds)
    return AudioClip(
        data=clip.data,
        started_at=START + timedelta(seconds=start_s),
        duration_s=seconds,
        sample_rate=RATE,
        encoding="wav",
    )


def lengths(model: FakeModel) -> list[float]:
    return [round(seconds, 3) for seconds, _ in model.calls]


# --- 1. the model gets an array, never a file -------------------------------------------


def test_the_model_gets_an_array_of_samples_and_not_a_file(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)  # an import of av would fail
    model = FakeModel([])
    given = []
    real = model.transcribe

    def spy(audio, **kwargs):
        given.append(audio)
        return real(audio, **kwargs)

    model.transcribe = spy
    transcriber_for(model).transcribe(wav_clip(3))
    assert len(given) == 1
    assert not hasattr(given[0], "read")  # not a file object
    assert len(given[0]) == 3 * RATE  # one float for each sample


def test_the_array_is_float32_pcm_over_32768():
    pcm = np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes()
    out = _float_audio(pcm)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert out.tolist() == [0.0, 0.5, -1.0, 32767 / 32768]


def test_the_default_model_call_never_opens_a_file_with_av(monkeypatch):
    """faster-whisper opens a path or a file object with ``av.open``; an array skips it."""
    opened = []
    seen = []

    class Model:
        def transcribe(self, audio, **kwargs):
            seen.append(audio)
            return iter(()), None

    av = type(sys)("av")
    av.open = lambda *a, **k: opened.append(a)
    monkeypatch.setitem(sys.modules, "av", av)
    transcriber_for(Model()).transcribe(wav_clip(3))
    assert opened == []
    assert isinstance(seen[0], np.ndarray)
    assert seen[0].dtype == np.float32


def test_the_module_imports_without_numpy_and_a_call_without_it_names_the_extra(monkeypatch):
    # The import of the module did not need numpy: this test file imported it first.
    monkeypatch.setitem(sys.modules, "numpy", None)  # makes the import fail
    with pytest.raises(LiftoffError, match=r"numpy.*\[whisper\]"):
        transcriber_for(FakeModel([])).transcribe(wav_clip(3))


def test_audio_that_is_not_16_khz_is_refused_and_not_sent_to_the_model():
    model = FakeModel([])
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 8000)
    clip = AudioClip(data=out.getvalue(), started_at=START, duration_s=1.0, sample_rate=8000)
    with pytest.raises(LiftoffError, match="16000 Hz"):
        transcriber_for(model).transcribe(clip)
    assert model.calls == []


def _float_audio(pcm):
    from launch_liftoff.transcribers.faster_whisper import _float_audio as convert

    return convert(pcm)


# --- 2. a later call transcribes only the new audio -------------------------------------

# Calls 5 s apart, each with the newest 30 s: the clip of call 2 starts 5 s after call 1.
# Seconds count from the start of the window that heard the word: the window at 20 s hears
# "three" at 26 s; the window at 25 s hears "one" at 32 s.
FIRST = [fw_segment(6.0, 7.0, [fw_word(6.0, 6.4, " three,"), fw_word(6.6, 7.0, " two,")])]
NEW = [fw_segment(7.0, 8.0, [fw_word(7.0, 7.4, " one,"), fw_word(7.6, 8.0, " liftoff")])]


def test_a_second_call_with_5_s_of_new_audio_transcribes_only_the_new_audio():
    model = FakeModel([[], [], [], [], FIRST, NEW])
    transcriber = transcriber_for(model)
    transcriber.transcribe(clip_at(30))
    assert lengths(model) == [10.0] * 5  # windows at 0, 5, 10, 15, 20 s
    model.calls.clear()
    segments = transcriber.transcribe(clip_at(30, start_s=5))
    # One window: it starts at 25 s on the first clock (20 s into this clip) and ends at 35 s.
    assert lengths(model) == [10.0]
    # The old words come back with times from the start of the new clip, the new words after.
    words = [(w.start_s, w.text) for s in segments for w in s.words]
    assert words == [(21.0, "three,"), (21.6, "two,"), (27.0, "one,"), (27.6, "liftoff")]


def test_a_call_with_no_new_audio_asks_no_model_and_gives_the_same_words():
    model = FakeModel([[], [], [], [], FIRST])
    transcriber = transcriber_for(model)
    first = transcriber.transcribe(clip_at(30))
    model.calls.clear()
    assert transcriber.transcribe(clip_at(30)) == first
    assert model.calls == []


def test_a_clip_that_stops_inside_a_window_has_that_window_done_again_with_more_audio():
    model = FakeModel([])
    transcriber = transcriber_for(model)
    transcriber.transcribe(clip_at(12))
    assert lengths(model) == [10.0, 7.0]  # 0 to 10 s is whole; 5 to 12 s is cut short
    model.calls.clear()
    transcriber.transcribe(clip_at(17, start_s=0))
    # The window at 5 s is done again, now whole (5 to 15 s), then 10 to 17 s is cut short.
    assert lengths(model) == [10.0, 7.0]


def test_the_windows_follow_the_first_clip_when_a_later_clip_starts_between_two_of_them():
    model = FakeModel([])
    transcriber = transcriber_for(model)
    transcriber.transcribe(clip_at(30))
    model.calls.clear()
    transcriber.transcribe(clip_at(30, start_s=8.7))
    # The window at 25 s reaches 35 s and the clip ends at 38.7 s: windows at 25 s (whole) and
    # 30 s (cut short at 8.7 s of audio) run; the audio before 25 s is not given again.
    assert [round(s, 1) for s in lengths(model)] == [10.0, 8.7]


def test_a_gap_in_the_audio_skips_to_the_first_window_inside_the_new_clip():
    model = FakeModel([])
    transcriber = transcriber_for(model)
    transcriber.transcribe(clip_at(10))
    model.calls.clear()
    transcriber.transcribe(clip_at(10, start_s=100))
    assert lengths(model) == [10.0]  # one whole window, not the 18 that lie between


def test_a_clip_that_starts_before_the_last_one_starts_a_new_run():
    model = FakeModel([[fw_segment(1.0, 1.4, [fw_word(1.0, 1.4, " old")])]])
    transcriber = transcriber_for(model)
    transcriber.transcribe(clip_at(10, start_s=50))
    model.calls.clear()
    segments = transcriber.transcribe(clip_at(10, start_s=0))  # time went back: another stream
    assert lengths(model) == [10.0]
    assert segments == []  # the old words are not mixed in


def test_the_model_sees_the_audio_it_has_not_seen_and_nothing_else():
    """The windows hold the samples of their own seconds: a ramp shows which ones."""

    def ramp_clip(first_s: float, seconds: float) -> AudioClip:
        # one sample value for each whole second: second n holds the value n + 1
        samples = np.repeat(np.arange(int(first_s), int(first_s + seconds)) + 1, RATE)
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(samples.astype("<i2").tobytes())
        return AudioClip(
            data=out.getvalue(),
            started_at=START + timedelta(seconds=first_s),
            duration_s=seconds,
            sample_rate=RATE,
        )

    heard = []

    class Spy:
        def transcribe(self, audio, **kwargs):
            heard.append((round(float(audio[0]) * 32768), round(float(audio[-1]) * 32768)))
            return iter(()), None

    transcriber = transcriber_for(Spy())
    transcriber.transcribe(ramp_clip(0, 30))
    heard.clear()
    transcriber.transcribe(ramp_clip(5, 30))
    assert heard == [(26, 35)]  # seconds 25 to 34 (values 26 to 35): nothing earlier


# --- the witness with the real transcriber ----------------------------------------------


def test_the_witness_hears_a_count_once_and_each_step_gives_the_model_one_new_window():
    """The witness asks for the newest 30 s each 5 s. Words arrive in the window that holds
    them, so the count is heard on one step and the next step adds no second pulse."""
    # 5 windows in step 1, then one in each later step. The count sits at 26 to 29 s.
    count = [
        fw_segment(
            6.0,
            9.0,
            [fw_word(6.0, 6.4, " three,"), fw_word(7.0, 7.4, " two,"), fw_word(8.0, 8.4, " one")],
        ),
    ]
    ten_nine_eight = [
        fw_segment(
            1.0,
            4.0,
            [fw_word(1.0, 1.4, " ten,"), fw_word(2.0, 2.4, " nine,"), fw_word(3.0, 3.4, " eight,")],
        ),
    ]
    # Windows of step 1 start at 0, 5, 10, 15, 20 s; the window at 20 s hears the count.
    model = FakeModel([[], [], [], [], ten_nine_eight, count, [], []])
    transcriber = transcriber_for(model)
    steps = {"n": 0}

    def audio(seconds):
        n = steps["n"]
        return clip_at(30, start_s=5 * n)

    pulses = []
    witness = SpeechWitness(
        audio,
        transcriber,
        RecordedVision([]),
        now=lambda: START + timedelta(seconds=30 + 5 * steps["n"]),
        spawn=lambda task: task(),
    )
    witness.step(pulses.append)
    assert len(model.calls) == 5
    assert [p.kind for p in pulses] == [COUNTDOWN_KIND]
    assert pulses[0].value["numbers"] == [10, 9, 8]
    for n in (1, 2):
        steps["n"] = n
        before = len(model.calls)
        witness.step(pulses.append)
        assert len(model.calls) - before == 1  # one new window, not five
    assert [p.kind for p in pulses] == [COUNTDOWN_KIND, COUNTDOWN_KIND]
    assert pulses[1].value["numbers"] == [3, 2, 1]


# --- 4. the language option -------------------------------------------------------------


def test_the_language_is_english_by_default_and_goes_to_the_model():
    model = FakeModel([])
    transcriber_for(model).transcribe(wav_clip(3))
    assert model.calls[0][1]["language"] == "en"


@pytest.mark.parametrize("language", ["fr", None])
def test_the_language_is_an_argument_and_none_lets_the_model_pick(language):
    model = FakeModel([])
    transcriber_for(model, language=language).transcribe(wav_clip(3))
    assert model.calls[0][1]["language"] == language


def test_the_default_class_signature_has_language_en():
    default = inspect.signature(FasterWhisperTranscriber).parameters["language"].default
    assert default == "en"


# --- one transcriber for several streams ------------------------------------------------


def noise_clip(samples, start_s: float, first_s: float, seconds: float) -> AudioClip:
    """The seconds ``first_s`` to ``first_s + seconds`` of a stream, as one clip."""
    chunk = samples[int(first_s * RATE) : int((first_s + seconds) * RATE)]
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(chunk.astype("<i2").tobytes())
    return AudioClip(
        data=out.getvalue(),
        started_at=START + timedelta(seconds=start_s),
        duration_s=seconds,
        sample_rate=RATE,
    )


def test_the_same_stream_continues_and_another_stream_at_the_same_time_starts_over():
    rng = np.random.default_rng(1)
    one = rng.integers(-3000, 3000, 60 * RATE)
    two = rng.integers(-3000, 3000, 60 * RATE)
    model = FakeModel([])
    transcriber = transcriber_for(model)
    transcriber.transcribe(noise_clip(one, 0, 0, 30))
    model.calls.clear()
    transcriber.transcribe(noise_clip(one, 5, 5, 30))  # the same stream, 5 s later
    assert lengths(model) == [10.0]
    model.calls.clear()
    transcriber.transcribe(noise_clip(two, 10, 10, 30))  # another stream, overlapping in time
    assert lengths(model) == [10.0] * 5  # not taken as the first stream: all of it is done
    model.calls.clear()
    transcriber.transcribe(noise_clip(one, 15, 15, 30))  # the first stream again
    assert lengths(model) == [10.0] * 5
