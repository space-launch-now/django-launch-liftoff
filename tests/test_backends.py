from types import SimpleNamespace

import pytest

from launch_liftoff.backends.anthropic import AnthropicVision
from launch_liftoff.errors import StreamEnded, VisionError
from launch_liftoff.testing import (
    FakeFrameSource,
    FakeStream,
    FakeTranscriber,
    RecordedRepliesExhausted,
    RecordedVision,
    image_digest,
    scrub_reply,
    stub_frames,
    stub_jpeg,
    tiles_reply,
)
from launch_liftoff.types import (
    AudioClip,
    FrameSource,
    LiveCheck,
    LiveStream,
    Segment,
    StreamRef,
    VisionBackend,
    VisionReply,
)

from .helpers import NET, tile


class FakeMessages:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def client_for(result):
    return SimpleNamespace(messages=FakeMessages(result))


def response(text="{}", tokens_in=1200, tokens_out=90, model="claude-haiku-5-5"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out),
        model=model,
    )


def test_anthropic_vision_returns_text_tokens_and_model():
    client = client_for(response("hello", 1200, 90))
    vision = AnthropicVision(client=client)
    assert isinstance(vision, VisionBackend)
    reply = vision.ask(stub_jpeg(), "what is it", "fast")
    assert reply == VisionReply(
        text="hello", tokens_in=1200, tokens_out=90, model="claude-haiku-5-5"
    )
    sent = client.messages.calls[0]
    assert sent["model"] == "claude-haiku-5-5"
    blocks = sent["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert blocks[1] == {"type": "text", "text": "what is it"}


def test_anthropic_vision_strong_tier_uses_the_strong_model():
    client = client_for(response(model="claude-sonnet-5-5"))
    AnthropicVision(client=client, strong_model="claude-sonnet-5-5").ask(b"x", "p", "strong")
    assert client.messages.calls[0]["model"] == "claude-sonnet-5-5"
    client = client_for(response())
    AnthropicVision(client=client, fast_model="my-fast").ask(b"x", "p", "fast")
    assert client.messages.calls[0]["model"] == "my-fast"


def test_anthropic_vision_text_only_sends_no_image():
    client = client_for(response())
    AnthropicVision(client=client).ask(b"", "transcript", "strong")
    blocks = client.messages.calls[0]["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["text"]


def test_anthropic_vision_maps_api_errors_to_vision_error():
    class RateLimit(Exception):
        pass

    vision = AnthropicVision(client=client_for(RateLimit("429 slow down")))
    with pytest.raises(VisionError, match="RateLimit"):
        vision.ask(b"x", "p", "fast")


def test_anthropic_vision_rejects_empty_and_odd_responses():
    with pytest.raises(VisionError):
        AnthropicVision(client=client_for(response(text="  "))).ask(b"x", "p", "fast")
    with pytest.raises(VisionError):
        AnthropicVision(client=client_for(SimpleNamespace(content=[]))).ask(b"x", "p", "fast")


def test_anthropic_vision_needs_a_client_or_key_and_never_reads_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    with pytest.raises(VisionError):
        AnthropicVision()


def test_recorded_vision_replays_in_order_and_raises_when_exhausted():
    vision = RecordedVision(["one", ("two", 10, 5), VisionReply("three", 1, 2, "m")])
    assert vision.ask(b"a", "p", "fast").text == "one"
    second = vision.ask(b"b", "p", "strong")
    assert (second.text, second.tokens_in, second.tokens_out) == ("two", 10, 5)
    assert second.model == "claude-sonnet-5-5"
    assert vision.ask(b"c", "p", "fast").model == "m"
    assert vision.remaining == 0
    with pytest.raises(RecordedRepliesExhausted):
        vision.ask(b"d", "p", "fast")
    assert len(vision.calls) == 4


def test_recorded_vision_by_digest():
    a, b = stub_jpeg("a"), stub_jpeg("b")
    vision = RecordedVision({image_digest(a): ["first", "again"], image_digest(b): "bee"})
    assert vision.ask(b, "p", "fast").text == "bee"
    assert vision.ask(a, "p", "fast").text == "first"
    assert vision.ask(a, "p", "fast").text == "again"
    with pytest.raises(RecordedRepliesExhausted):
        vision.ask(a, "p", "fast")
    with pytest.raises(VisionError):
        vision.ask(stub_jpeg("unknown"), "p", "fast")


def test_recorded_vision_can_raise_a_scripted_error():
    vision = RecordedVision([VisionError("boom"), "ok"])
    with pytest.raises(VisionError, match="boom"):
        vision.ask(b"x", "p", "fast")
    assert vision.ask(b"x", "p", "fast").text == "ok"


def test_reply_helpers_round_trip_through_parse():
    from launch_liftoff.parse import parse_speech_call, parse_tiles

    readings = [tile(0, "pad", "T-00:00:10"), tile(5, "rising", "T+00:00:01", card=True)]
    parsed = parse_tiles(tiles_reply(readings), [r.taken_at for r in readings])
    assert [(t.state, t.clock.seconds, t.scrub_card) for t in parsed] == [
        ("pad", -10, False),
        ("rising", 1, True),
    ]
    assert parse_speech_call(scrub_reply(True, "scrub")).called_off


def test_fake_stream_scripts_frames_checks_and_audio():
    first = stub_frames(NET, ["pad"] * 2)
    second = stub_frames(NET, ["rising"] * 2)
    clip = AudioClip(data=b"x", started_at=NET, duration_s=1.0)
    stream = FakeStream(
        frames_script=[first, second],
        live_checks=[LiveCheck(live=True), LiveCheck(live=False, status="stalled")],
        audio_script=[clip],
    )
    assert isinstance(stream, LiveStream)
    assert stream.live_check().live
    assert stream.live_check().status == "stalled"
    assert stream.live_check().status == "stalled"  # the last repeats
    assert stream.frames(2, 5.0) == first
    assert stream.frames(2, 5.0) == second
    assert stream.frames_calls == [(2, 5.0), (2, 5.0)]
    with pytest.raises(StreamEnded):
        stream.frames(2, 5.0)
    assert stream.audio(30) is clip
    assert stream.audio(30) is None
    stream.close()
    assert stream.closed


def test_fake_frame_source_and_transcriber():
    stream = FakeStream()
    source = FakeFrameSource([stream])
    assert isinstance(source, FrameSource)
    ref = StreamRef(kind="youtube", url="https://example.invalid/x")
    assert source.open(ref) is stream
    assert source.opened == [ref]
    refusing = FakeFrameSource([RuntimeError("no")])
    with pytest.raises(RuntimeError):
        refusing.open(ref)
    transcriber = FakeTranscriber([[Segment(0, 1, "scrub")]])
    clip = AudioClip(data=b"x", started_at=NET, duration_s=1.0)
    assert transcriber.transcribe(clip)[0].text == "scrub"


def test_anthropic_vision_default_max_tokens_fits_a_full_sheet_reply():
    """A 15-tile sheet reply runs to about 200 tokens a tile; 1024 cut it off mid-JSON."""
    client = client_for(response("{}"))
    AnthropicVision(client=client).ask(b"", "p", "fast")
    assert client.messages.calls[0]["max_tokens"] >= 4096
