"""The faster-whisper transcriber, with a fake model: no weights, no audio file, no network."""

import io
import struct
import sys
import types
import wave
from datetime import UTC, datetime

import pytest

from launch_liftoff.errors import LiftoffError
from launch_liftoff.transcribers import FasterWhisperTranscriber, load_transcriber
from launch_liftoff.transcribers import faster_whisper as fw
from launch_liftoff.types import AudioClip, Segment, Transcriber, Word

RATE = 16000
START = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


class _FakeArray:
    """Enough of a numpy array for the transcriber: the samples, ``astype`` and a division."""

    def __init__(self, samples, dtype="float32"):
        self.samples, self.dtype = list(samples), dtype

    def astype(self, dtype):
        return _FakeArray(self.samples, dtype)

    def __truediv__(self, divisor):
        return _FakeArray([x / divisor for x in self.samples], self.dtype)

    def __len__(self):
        return len(self.samples)


def _fake_numpy():
    return types.SimpleNamespace(
        float32=float,
        frombuffer=lambda pcm, dtype: _FakeArray(struct.unpack(f"<{len(pcm) // 2}h", pcm), dtype),
    )


@pytest.fixture(autouse=True)
def numpy_or_a_stand_in(monkeypatch):
    """The ``whisper`` extra brings numpy; the default install has none. With none, the
    tests use a small stand-in, so the transcriber's own logic is tested in both installs."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "numpy", _fake_numpy())


def wav_clip(seconds: float, *, encoding: str = "wav") -> AudioClip:
    """A clip of made-up bytes: silence, as 16-bit mono PCM."""
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"\x00\x00" * int(seconds * RATE))
    return AudioClip(
        data=out.getvalue(),
        started_at=START,
        duration_s=seconds,
        sample_rate=RATE,
        encoding=encoding,
    )


def fw_word(start, end, text, probability=0.9):
    """A word as faster-whisper gives it: a leading space and a probability."""
    return types.SimpleNamespace(start=start, end=end, word=text, probability=probability)


def fw_segment(start, end, words):
    text = "".join(w.word for w in words)
    return types.SimpleNamespace(start=start, end=end, text=text, words=words)


class FakeModel:
    """Returns one scripted list of segments for each call, and records how it was called."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []  # (audio seconds, keyword arguments)

    def transcribe(self, audio, **kwargs):
        seconds = len(audio) / RATE  # the transcriber gives an array of 16 kHz samples
        self.calls.append((seconds, kwargs))
        segments = self.scripts.pop(0) if self.scripts else []
        # faster-whisper returns a lazy generator and a second value, the info.
        return (s for s in segments), types.SimpleNamespace(language="en")


def transcriber_for(model, **kwargs):
    return FasterWhisperTranscriber(lambda: model, **kwargs)


# Two overlapping windows of a 15 s clip: 0 to 10 s, and 5 to 15 s.
FIRST_WINDOW = [fw_segment(6.0, 7.4, [fw_word(6.0, 6.4, " three,"), fw_word(7.0, 7.4, " two")])]
SECOND_WINDOW = [
    fw_segment(
        2.05,
        4.6,
        [fw_word(2.05, 2.4, " two"), fw_word(3.0, 3.4, " one,"), fw_word(4.0, 4.6, " liftoff!")],
    )
]


def test_two_overlapping_windows_give_each_word_once_with_clip_times():
    model = FakeModel([FIRST_WINDOW, SECOND_WINDOW])
    segments = transcriber_for(model).transcribe(wav_clip(15))
    words = [w for s in segments for w in s.words]
    assert words == [
        Word(6.0, 6.4, "three,"),
        Word(7.0, 7.4, "two"),
        Word(8.0, 8.4, "one,"),
        Word(9.0, 9.6, "liftoff!"),
    ]
    assert [s.text for s in segments] == ["three, two", "one, liftoff!"]
    assert [(s.start_s, s.end_s) for s in segments] == [(6.0, 7.4), (8.0, 9.6)]
    assert all(isinstance(s, Segment) for s in segments)


def test_a_repeat_more_than_the_gap_apart_is_kept():
    # "two" at 7.0 s, and again at 7.5 s in the second window: a real second word.
    second = [fw_segment(2.5, 2.9, [fw_word(2.5, 2.9, " two")])]
    model = FakeModel([FIRST_WINDOW, second])
    segments = transcriber_for(model).transcribe(wav_clip(15))
    assert [w.text for s in segments for w in s.words] == ["three,", "two", "two"]


def test_a_different_word_at_the_same_time_is_kept():
    second = [fw_segment(2.0, 2.4, [fw_word(2.0, 2.4, " too")])]
    model = FakeModel([FIRST_WINDOW, second])
    segments = transcriber_for(model).transcribe(wav_clip(15))
    assert [w.text for s in segments for w in s.words] == ["three,", "two", "too"]


def test_the_gap_is_an_argument():
    second = [fw_segment(2.5, 2.9, [fw_word(2.5, 2.9, " two")])]  # 7.5 s: 0.5 s from the first
    model = FakeModel([FIRST_WINDOW, second])
    segments = transcriber_for(model, dedupe_s=0.6).transcribe(wav_clip(15))
    assert [w.text for s in segments for w in s.words] == ["three,", "two"]


def test_windows_default_to_10_s_each_5_s_and_the_model_gets_the_set_options():
    model = FakeModel([])
    transcriber_for(model).transcribe(wav_clip(22))
    # Starts at 0, 5, 10 and 15 s: the window at 15 s reaches the end of the 22 s clip.
    assert [round(seconds, 3) for seconds, _ in model.calls] == [10.0, 10.0, 10.0, 7.0]
    for _, kwargs in model.calls:
        assert kwargs["vad_filter"] is True
        assert kwargs["word_timestamps"] is True


def test_window_and_step_are_arguments():
    model = FakeModel([])
    transcriber_for(model, window_s=4, step_s=2).transcribe(wav_clip(7))
    assert [round(seconds, 3) for seconds, _ in model.calls] == [4.0, 4.0, 3.0]


def test_a_clip_shorter_than_a_window_is_one_window():
    model = FakeModel([[fw_segment(1.0, 1.5, [fw_word(1.0, 1.5, " hello")])]])
    segments = transcriber_for(model).transcribe(wav_clip(3))
    assert len(model.calls) == 1
    assert segments == [Segment(1.0, 1.5, "hello", (Word(1.0, 1.5, "hello"),))]


def test_silence_gives_no_segments():
    assert transcriber_for(FakeModel([])).transcribe(wav_clip(12)) == []


def test_an_empty_clip_gives_no_segments_and_asks_no_model():
    def factory():
        raise AssertionError("the model must not load for an empty clip")

    clip = AudioClip(data=b"", started_at=START, duration_s=0.0, encoding="wav")
    assert FasterWhisperTranscriber(factory).transcribe(clip) == []


def test_a_segment_without_words_is_kept_as_one_word():
    seg = types.SimpleNamespace(start=1.0, end=2.0, text=" go for launch", words=None)
    segments = transcriber_for(FakeModel([[seg]])).transcribe(wav_clip(3))
    assert segments == [Segment(1.0, 2.0, "go for launch", (Word(1.0, 2.0, "go for launch"),))]


def test_the_model_loads_once_and_only_when_first_used():
    loads = []
    model = FakeModel([])

    def factory():
        loads.append(1)
        return model

    transcriber = FasterWhisperTranscriber(factory)
    assert loads == []
    transcriber.transcribe(wav_clip(3))
    transcriber.transcribe(wav_clip(3))
    assert loads == [1]


@pytest.mark.parametrize("error", [OSError("no weights"), RuntimeError("bad file"), ImportError()])
def test_a_model_that_fails_to_load_raises_liftoff_error(error):
    def factory():
        raise error

    with pytest.raises(LiftoffError, match="could not load"):
        FasterWhisperTranscriber(factory).transcribe(wav_clip(3))


def test_a_model_call_that_fails_raises_liftoff_error():
    class Broken:
        def transcribe(self, audio, **kwargs):
            raise RuntimeError("decode failed")

    with pytest.raises(LiftoffError, match="transcribe"):
        transcriber_for(Broken()).transcribe(wav_clip(3))


def test_a_clip_that_is_not_wav_raises_liftoff_error():
    with pytest.raises(LiftoffError, match="wav"):
        transcriber_for(FakeModel([])).transcribe(wav_clip(3, encoding="none"))
    with pytest.raises(LiftoffError, match="wav"):
        clip = AudioClip(data=b"not a wav", started_at=START, duration_s=1.0)
        transcriber_for(FakeModel([])).transcribe(clip)


def test_it_fits_the_transcriber_protocol():
    assert isinstance(transcriber_for(FakeModel([])), Transcriber)


def test_a_missing_package_raises_liftoff_error_that_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # makes the import fail
    with pytest.raises(LiftoffError, match=r"\[whisper\]"):
        FasterWhisperTranscriber().transcribe(wav_clip(3))


def test_the_default_factory_asks_for_small_int8_on_cpu(monkeypatch):
    made = []

    class StubWhisperModel:
        def __init__(self, *args, **kwargs):
            made.append((args, kwargs))

        def transcribe(self, audio, **kwargs):
            return iter(()), None

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=StubWhisperModel)
    )
    FasterWhisperTranscriber().transcribe(wav_clip(3))
    assert made == [(("small",), {"device": "cpu", "compute_type": "int8"})]


def test_size_and_compute_type_are_arguments(monkeypatch):
    made = []

    class StubWhisperModel:
        def __init__(self, *args, **kwargs):
            made.append((args, kwargs))

        def transcribe(self, audio, **kwargs):
            return iter(()), None

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=StubWhisperModel)
    )
    FasterWhisperTranscriber(size="base", compute_type="int8_float32").transcribe(wav_clip(3))
    assert made == [(("base",), {"device": "cpu", "compute_type": "int8_float32"})]


def test_load_transcriber_resolves_the_setting_name():
    transcriber = load_transcriber("faster_whisper", model_factory=lambda: FakeModel([]))
    assert isinstance(transcriber, FasterWhisperTranscriber)
    assert fw.FasterWhisperTranscriber is FasterWhisperTranscriber


def test_load_transcriber_resolves_a_dotted_name():
    transcriber = load_transcriber("launch_liftoff.testing.FakeTranscriber")
    assert type(transcriber).__name__ == "FakeTranscriber"


@pytest.mark.parametrize("name", ["nope", "no.such.module.Thing", "launch_liftoff.testing.Missing"])
def test_load_transcriber_raises_liftoff_error_for_a_name_it_cannot_resolve(name):
    with pytest.raises(LiftoffError, match="transcriber"):
        load_transcriber(name)


@pytest.mark.django_db
def test_load_transcriber_reads_the_setting_when_no_name_is_given():
    assert isinstance(
        load_transcriber(model_factory=lambda: FakeModel([])), FasterWhisperTranscriber
    )
