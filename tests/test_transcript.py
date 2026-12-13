"""The transcript input of a replay: speech is played as if live, with no look-ahead."""

import json

import pytest

from launch_liftoff.sources.file import FileFrameSource
from launch_liftoff.testing import (
    TranscriptFrameSource,
    TranscriptTranscriber,
    load_transcript,
    stub_frames,
)
from launch_liftoff.types import AudioClip, Segment, StreamRef

from .helpers import NET, at

SEGMENTS = [
    Segment(0, 4, "ten, nine, eight"),
    Segment(10, 14, "three, two, one"),
    Segment(14, 18, "and liftoff"),
]


def transcriber(now_s):
    state = {"now": at(now_s)}
    return TranscriptTranscriber(SEGMENTS, NET, lambda: state["now"]), state


def clip(start_s, seconds):
    return AudioClip(data=b"", started_at=at(start_s), duration_s=seconds, encoding="none")


def test_only_segments_that_ended_by_now_are_heard():
    t, state = transcriber(15)
    assert [s.text for s in t.transcribe(clip(0, 15))] == ["ten, nine, eight", "three, two, one"]
    state["now"] = at(18)
    assert [s.text for s in t.transcribe(clip(0, 18))][-1] == "and liftoff"
    state["now"] = at(17.9)
    assert "and liftoff" not in [s.text for s in t.transcribe(clip(0, 18))]


def test_a_segment_that_ends_before_the_clip_starts_is_not_in_it():
    t, _ = transcriber(18)
    assert [s.text for s in t.transcribe(clip(12, 6))] == ["three, two, one", "and liftoff"]
    assert [s.text for s in t.transcribe(clip(14, 4))] == ["and liftoff"]


def test_times_count_from_the_start_of_the_clip():
    t, _ = transcriber(18)
    heard = t.transcribe(clip(12, 6))
    assert (heard[0].start_s, heard[0].end_s) == (0.0, 2.0)  # a segment cut by the clip start
    assert (heard[1].start_s, heard[1].end_s) == (2.0, 6.0)


def test_the_wrapped_stream_gives_a_clip_that_ends_now():
    clock = {"now": at(30)}
    inner = FileFrameSource(
        stub_frames(at(0), ["pad"] * 8), lambda: clock["now"], simulate_live=True
    )
    source = TranscriptFrameSource(inner, lambda: clock["now"])
    stream = source.open(StreamRef(kind="youtube", url="x"))
    audio = stream.audio(20)
    assert audio.started_at == at(10) and audio.duration_s == 20 and audio.encoding == "none"
    assert source.kind == "youtube"
    assert stream.live_check().live  # everything else is the wrapped stream's
    assert stream.frames(1, 5)[-1].taken_at <= clock["now"]
    stream.close()


def test_load_transcript_takes_a_list_or_an_object(tmp_path):
    rows = [{"start_s": 1, "end_s": 2.5, "text": "go"}]
    (tmp_path / "list.json").write_text(json.dumps(rows))
    (tmp_path / "object.json").write_text(json.dumps({"model": "small", "segments": rows}))
    for name in ("list.json", "object.json"):
        assert load_transcript(tmp_path / name) == [Segment(1.0, 2.5, "go")]
    (tmp_path / "bad.json").write_text(json.dumps([{"text": "no times"}]))
    with pytest.raises(KeyError):
        load_transcript(tmp_path / "bad.json")
