"""Language detection in the faster-whisper transcriber (Tasks#1973), with a fake model and a
fake voice filter: no weights, no audio file, no network, no real wait. The time of a clip is
its ``started_at``, so a test moves the clock by making the next clip start later."""

import logging
from dataclasses import replace
from datetime import timedelta

from launch_liftoff.language import LANGUAGE_PASSES
from launch_liftoff.transcribers import faster_whisper as fw
from launch_liftoff.types import (
    LANGUAGE_ENGLISH,
    LANGUAGE_NOT_ENGLISH,
    LANGUAGE_UNKNOWN,
    SpokenLanguage,
)
from tests.test_transcribers import RATE, START, FakeModel, fw_segment, fw_word, wav_clip

CLIP_S = 30.0
SURE = 0.95


class DetectingModel(FakeModel):
    """A ``FakeModel`` that also detects a language: one scripted ``(code, probability)`` for
    each call (the last repeats)."""

    def __init__(self, passes=(("zh", SURE),), scripts=()):
        super().__init__(scripts)
        self.passes = list(passes)
        self.detected = []  # (seconds of audio, keyword arguments)

    def detect_language(self, audio=None, **kwargs):
        self.detected.append((len(audio) / RATE, kwargs))
        code, probability = self.passes.pop(0) if len(self.passes) > 1 else self.passes[0]
        return code, probability, [(code, probability)]


def hears(audio):
    return audio  # a voice filter that finds speech all through the audio


def hears_nothing(audio):
    return audio[:0]


def transcriber(model, voice_filter=hears, **kwargs):
    return fw.FasterWhisperTranscriber(lambda: model, voice_filter=voice_filter, **kwargs)


def clip_at(second, seconds=CLIP_S):
    """A silent clip of ``seconds`` that starts ``second`` seconds after START."""
    return replace(wav_clip(seconds), started_at=START + timedelta(seconds=second))


def listen(tr, seconds, *, stream="a", length=CLIP_S):
    """One listen: a clip that ends ``seconds`` after START."""
    return tr.transcribe(clip_at(seconds - length, length), stream=stream)


def every_listen(tr, count, *, stream="a", step=CLIP_S):
    for n in range(1, count + 1):
        listen(tr, n * step, stream=stream)


def listen_until(tr, model, passes):
    """Listen each ``CLIP_S`` of audio time until the model has done ``passes`` passes."""
    for n in range(1, 200):
        listen(tr, n * CLIP_S)
        if len(model.detected) >= passes:
            return
    raise AssertionError("the pass never came")


def test_a_stream_not_seen_yet_and_a_fresh_one_say_unknown():
    tr = transcriber(DetectingModel())
    assert tr.spoken_language("nobody") == SpokenLanguage(LANGUAGE_UNKNOWN)
    listen(tr, 30)
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN


def test_passes_in_a_row_on_one_other_language_give_not_english():
    model = DetectingModel([("zh", SURE)])
    tr = transcriber(model)
    every_listen(tr, 40)  # twenty minutes: more than the passes need

    assert len(model.detected) >= LANGUAGE_PASSES
    assert tr.spoken_language("a") == SpokenLanguage(LANGUAGE_NOT_ENGLISH, "zh")


def test_one_pass_short_of_the_run_is_still_unknown():
    model = DetectingModel([("zh", SURE)])
    tr = transcriber(model)
    listen_until(tr, model, LANGUAGE_PASSES - 1)
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN


def test_english_audio_gives_english_and_never_not_english():
    tr = transcriber(DetectingModel([("en", SURE)]))
    every_listen(tr, 40)
    assert tr.spoken_language("a") == SpokenLanguage(LANGUAGE_ENGLISH, "en")


def test_music_and_noise_give_unknown():
    wobble = [("zh", 0.4), ("es", 0.9), ("zh", 0.5), ("en", 0.3), ("ru", 0.9), ("zh", 0.45)]
    tr = transcriber(DetectingModel(wobble))
    every_listen(tr, 40)
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN


def test_a_change_of_language_in_the_audio_resets_the_run():
    model = DetectingModel([("zh", SURE), ("zh", SURE), ("es", SURE), ("zh", SURE), ("zh", SURE)])
    tr = transcriber(model)
    listen_until(tr, model, 5)
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN  # zh zh es zh zh: no three in a row


def test_a_pass_comes_at_most_once_each_interval_of_audio_time():
    model = DetectingModel()
    tr = transcriber(model)
    every_listen(tr, 40)
    # Listens end at 30 s, 60 s, ... 1200 s. The first one gets a pass, then one each interval.
    assert len(model.detected) == 1 + int((40 * CLIP_S - CLIP_S) // fw.DETECT_EVERY_S)


def test_a_listen_inside_the_interval_runs_no_pass():
    model = DetectingModel()
    tr = transcriber(model)
    listen(tr, 30)
    listen(tr, 40)  # 10 s of audio time later
    assert len(model.detected) == 1


def test_a_pass_reads_the_newest_audio_only():
    model = DetectingModel()
    tr = transcriber(model)
    listen(tr, 90, length=90)  # one clip of 90 s
    assert [seconds for seconds, _ in model.detected] == [fw.DETECT_AUDIO_S]


def test_the_pass_reads_the_speech_the_voice_filter_kept_and_not_a_second_filter():
    model = DetectingModel()
    tr = transcriber(model, voice_filter=lambda audio: audio[: 8 * RATE])  # 8 s of speech
    listen(tr, 30)
    ((seconds, kwargs),) = model.detected
    assert seconds == 8
    assert kwargs.get("vad_filter") is False


def test_no_pass_runs_when_the_voice_filter_finds_no_speech():
    model = DetectingModel()
    tr = transcriber(model, voice_filter=hears_nothing)
    every_listen(tr, 40)
    assert model.detected == []
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN


def test_too_little_speech_runs_no_pass():
    model = DetectingModel()
    tr = transcriber(model, voice_filter=lambda a: a[: int((fw.DETECT_MIN_SPEECH_S - 1) * RATE)])
    listen(tr, 30)
    assert model.detected == []


def test_speech_that_comes_late_gets_its_pass_at_the_next_listen_not_a_full_interval_later():
    model = DetectingModel()
    state = {"speech": False}
    tr = transcriber(model, voice_filter=lambda a: a if state["speech"] else a[:0])
    listen(tr, 30)
    listen(tr, 60)
    assert model.detected == []
    state["speech"] = True
    listen(tr, 90)
    assert len(model.detected) == 1


def test_each_stream_keeps_its_own_verdict_and_its_own_pass_time():
    # Two streams listen in turn: the model answers zh for the first and en for the second.
    model = DetectingModel([("zh", SURE), ("en", SURE)] * LANGUAGE_PASSES)
    tr = transcriber(model)
    for n in range(1, 41):
        listen(tr, n * CLIP_S, stream="a")
        listen(tr, n * CLIP_S, stream="b")
        if len(model.detected) >= 2 * LANGUAGE_PASSES:
            break
    # The passes alternate a, b, a, b: each stream saw its own answers only if it kept its own run.
    assert tr.spoken_language("a") == SpokenLanguage(LANGUAGE_NOT_ENGLISH, "zh")
    assert tr.spoken_language("b") == SpokenLanguage(LANGUAGE_ENGLISH, "en")
    assert tr.spoken_language("c").kind == LANGUAGE_UNKNOWN


def test_the_transcription_stays_forced_to_english_and_gives_the_same_words():
    words = [fw_segment(1.0, 1.5, [fw_word(1.0, 1.5, " hold")])]
    with_detection = DetectingModel([("zh", SURE)], scripts=[words])
    without = DetectingModel(scripts=[words])
    first = listen(transcriber(with_detection), 30)
    second = listen(transcriber(without, voice_filter=hears_nothing), 30)

    assert first == second and first  # the same words, and some words
    assert with_detection.detected  # and the detection did run
    assert {kwargs["language"] for _, kwargs in with_detection.calls} == {"en"}


def test_a_fault_in_the_detection_does_not_break_the_transcription(caplog):
    class Breaking(DetectingModel):
        def detect_language(self, audio=None, **kwargs):
            raise RuntimeError("no model today")

    words = [fw_segment(1.0, 1.5, [fw_word(1.0, 1.5, " hold")])]
    tr = transcriber(Breaking(scripts=[words]))
    with caplog.at_level(logging.WARNING, logger=fw.__name__):
        segments = listen(tr, 30)

    assert [w.text for s in segments for w in s.words] == ["hold"]
    assert tr.spoken_language("a").kind == LANGUAGE_UNKNOWN
    assert [r.getMessage() for r in caplog.records] == ["language detection failed: RuntimeError"]


def test_a_failed_pass_is_not_tried_again_before_the_interval_is_over():
    class Breaking(DetectingModel):
        def detect_language(self, audio=None, **kwargs):
            self.detected.append((0, kwargs))
            raise RuntimeError("no model today")

    model = Breaking()
    tr = transcriber(model)
    listen(tr, 30)
    listen(tr, 60)
    assert len(model.detected) == 1
