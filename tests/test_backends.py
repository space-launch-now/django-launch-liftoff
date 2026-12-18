import json
import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from types import SimpleNamespace

import pytest

from launch_liftoff.backends import claude_cli
from launch_liftoff.backends.anthropic import (
    DEFAULT_STRONG_MODEL,
    FROZEN_LOOK_MAX_TOKENS,
    FROZEN_LOOK_THINKING,
    AnthropicVision,
)
from launch_liftoff.backends.claude_cli import (
    ENV_ALLOWLIST,
    LOCKDOWN_ARGS,
    TOKEN_ENV,
    ClaudeCliVision,
    _model_usage_tokens,
    read_rule,
)
from launch_liftoff.errors import VisionError
from launch_liftoff.testing import (
    FakeFrameSource,
    FakeStream,
    FakeTranscriber,
    RecordedRepliesExhausted,
    RecordedVision,
    image_digest,
    scrub_reply,
    stub_jpeg,
    tiles_reply,
)
from launch_liftoff.types import (
    AudioClip,
    ClockReading,
    FrameSource,
    LiveCheck,
    LiveStream,
    ModelTokens,
    Segment,
    StreamRef,
    TileReading,
    VisionBackend,
    VisionReply,
)

from ._procs import pid_alive
from .helpers import NET
from .test_model_tokens import MODEL_USAGE, REAL, USAGE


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
        text="hello",
        tokens_in=1200,
        tokens_out=90,
        model="claude-haiku-5-5",
        usage=(ModelTokens("claude-haiku-5-5", 1200, 0, 0, 0, 90),),
    )
    sent = client.messages.calls[0]
    assert sent["model"] == "claude-haiku-5-5"
    blocks = sent["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert blocks[1] == {"type": "text", "text": "what is it"}


def test_anthropic_vision_gives_the_cache_tokens_and_leaves_the_cap_tokens_alone():
    cached = response("hello", 2, 4, "claude-sonnet-5-5")
    cached.usage.cache_creation_input_tokens = 1395
    cached.usage.cache_read_input_tokens = 649
    cached.usage.cache_creation = SimpleNamespace(
        ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=1395
    )

    reply = AnthropicVision(client=client_for(cached)).ask(b"x", "p", "strong")

    assert reply.usage == (ModelTokens("claude-sonnet-5-5", 2, 0, 1395, 649, 4),)
    assert (reply.tokens_in, reply.tokens_out) == (2, 4)


def test_anthropic_vision_with_an_odd_cache_count_still_answers():
    odd = response("hello", 2, 4)
    odd.usage.cache_read_input_tokens = "many"

    reply = AnthropicVision(client=client_for(odd)).ask(b"x", "p", "fast")

    assert (reply.text, reply.tokens_in, reply.tokens_out, reply.usage) == ("hello", 2, 4, ())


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
    from launch_liftoff.parse import parse_frame, parse_speech_call

    reading = TileReading(
        taken_at=NET, state="rising", clock=ClockReading(1, "T+00:00:01"), scrub_card=True
    )
    parsed = parse_frame(tiles_reply([reading]), reading.taken_at)
    assert (parsed.state, parsed.clock.seconds, parsed.scrub_card) == ("rising", 1, True)
    assert parse_speech_call(scrub_reply(True, "scrub")).called_off


def test_fake_stream_scripts_checks_and_audio():
    clip = AudioClip(data=b"x", started_at=NET, duration_s=1.0)
    stream = FakeStream(
        live_checks=[LiveCheck(live=True), LiveCheck(live=False, status="stalled")],
        audio_script=[clip],
    )
    assert isinstance(stream, LiveStream)
    assert stream.live_check().live
    assert stream.live_check().status == "stalled"
    assert stream.live_check().status == "stalled"  # the last repeats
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


# --- U5: frozen look settings -------------------------------------------------------------


def test_anthropic_vision_sends_per_call_max_tokens_and_thinking():
    client = client_for(response(model="claude-sonnet-5-5"))
    AnthropicVision(client=client).ask(
        b"x", "p", "strong", max_tokens=600, thinking={"type": "between_tools"}
    )
    sent = client.messages.calls[0]
    assert sent["max_tokens"] == 600
    assert sent["thinking"] == {"type": "between_tools"}
    assert sent["model"] == "claude-sonnet-5-5"


def test_anthropic_vision_constructor_thinking_is_the_default_and_a_call_overrides_it():
    client = client_for(response())
    vision = AnthropicVision(client=client, thinking=FROZEN_LOOK_THINKING)
    vision.ask(b"x", "p", "strong")
    vision.ask(b"x", "p", "strong", thinking={"type": "adaptive"})
    assert client.messages.calls[0]["thinking"] == {"type": "between_tools"}
    assert client.messages.calls[1]["thinking"] == {"type": "adaptive"}


def test_anthropic_vision_old_defaults_when_the_options_are_not_set():
    client = client_for(response())
    AnthropicVision(client=client).ask(b"x", "p", "fast")
    sent = client.messages.calls[0]
    assert sent["max_tokens"] == 8192
    assert "thinking" not in sent
    assert set(sent) == {"model", "max_tokens", "messages"}


def test_frozen_look_constants():
    assert FROZEN_LOOK_MAX_TOKENS == 600
    assert FROZEN_LOOK_THINKING == {"type": "between_tools"}
    assert DEFAULT_STRONG_MODEL == "claude-sonnet-5-5"


# --- U5: the claude command backend ---------------------------------------------------------

STAND_IN = """
import json, os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
mode = open(os.path.join(here, "mode.txt")).read().strip()
with open(os.path.join(here, "record.json"), "w") as fh:
    json.dump({
        "argv": sys.argv[1:],
        "env": sorted(os.environ),
        "cwd": os.getcwd(),
        "files": sorted(os.listdir(os.getcwd())),
    }, fh)
if mode == "fail":
    sys.stderr.write("not signed in, key sk-abcdefghijklmnop")
    sys.exit(3)
if mode == "echo_token":
    sys.stderr.write("bad token " + os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", ""))
    sys.exit(3)
token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
if mode == "token_as_output":
    print("unexpected: " + token)
    sys.exit(0)
if mode == "token_cut_in_stderr":  # the last 300 characters start inside the token
    sys.stderr.write(token + ". " * 145)
    sys.exit(3)
if mode == "token_cut_in_result":  # the first 300 characters end inside the token
    print(json.dumps({"type": "result", "is_error": True, "result": ". " * 145 + token}))
    sys.exit(0)
if mode == "key_as_output":
    print("unexpected: sk-abcdefghijklmnop")
    sys.exit(0)
if mode == "key_cut_in_result":  # the first 300 characters end inside a key that is not the token
    result = ". " * 145 + "sk-abcdefghijklmnop"
    print(json.dumps({"type": "result", "is_error": True, "result": result}))
    sys.exit(0)
if mode == "long_number":  # past Python's limit on the digits of an int
    print("1" * 5000)
    sys.exit(0)
if mode == "garbage":
    print("this is not json")
elif mode == "is_error":
    print(json.dumps({"type": "result", "is_error": True, "result": "Not logged in"}))
elif mode == "empty":
    print(json.dumps({"type": "result", "is_error": False, "result": "  "}))
elif mode in ("usage", "usage_list"):
    with open(os.path.join(here, "extra.json")) as fh:
        body = {"type": "result", "is_error": False, "result": "ok", **json.load(fh)}
    print(json.dumps([{"type": "system"}, body] if mode == "usage_list" else body))
elif mode == "fenced_result":
    print(json.dumps({"type": "result", "is_error": False,
                      "result": "```json\\n{\\"climbing\\": true}\\n```"}))
elif mode == "fenced_output":
    body = json.dumps({"type": "result", "is_error": False, "result": "{\\"climbing\\": false}"})
    print("```json\\n" + body + "\\n```")
elif mode == "list":
    print(json.dumps([{"type": "result", "is_error": False, "result": "from a list"}]))
elif mode == "grandchild":
    # A grandchild keeps the pipes open and outlives the parent unless the whole tree is killed.
    # It sleeps far longer than any test waits for its end, so only a kill can end it in time.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.path.join(here, "grandchild.tmp"), "w") as fh:
        fh.write(str(child.pid))
    os.replace(os.path.join(here, "grandchild.tmp"), os.path.join(here, "grandchild.pid"))
    time.sleep(60)
elif mode == "spawner":
    # Starts a process every few ms and notes its id, so one is always starting during a kill.
    for _ in range(150):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(40)"])
        with open(os.path.join(here, "spawned.txt"), "a") as fh:
            fh.write(str(child.pid) + "\\n")
    time.sleep(60)
else:
    print(json.dumps({"type": "result", "is_error": False, "result": "{\\"climbing\\": true}"}))
"""


@pytest.fixture
def stand_in(tmp_path):
    script = tmp_path / "stand_in_cli.py"
    script.write_text(STAND_IN)

    def build(mode="ok", **kwargs):
        (tmp_path / "mode.txt").write_text(mode)
        return ClaudeCliVision(command=[sys.executable, str(script)], **kwargs)

    build.record = lambda: json.loads((tmp_path / "record.json").read_text())
    build.dir = tmp_path
    yield build
    pid_file = tmp_path / "grandchild.pid"
    if pid_file.exists():  # a failed test must not leave the sleeper: end only that process
        pid = int(pid_file.read_text())
        if pid_alive(pid):
            os.kill(pid, signal.SIGTERM)


def test_claude_cli_vision_runs_the_documented_command_scoped_and_locked_down(stand_in):
    vision = stand_in()
    assert isinstance(vision, VisionBackend)
    reply = vision.ask(stub_jpeg(), "is it climbing", "strong", max_tokens=600)
    assert reply == VisionReply(
        text='{"climbing": true}', tokens_in=0, tokens_out=0, model="sonnet"
    )
    seen = stand_in.record()
    argv = seen["argv"]
    assert argv[0] == "-p"
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == "Read"
    rule = argv[argv.index("--allowedTools") + 1]
    assert rule == read_rule(seen["cwd"])  # Read of the temporary folder only
    assert rule.startswith("Read(//") and rule.endswith("/**)")
    denied = argv[argv.index("--disallowedTools") + 1 :]
    for tool in ("Bash", "Edit", "Write", "WebFetch", "mcp__*"):
        assert tool in denied[: denied.index("--permission-mode")]
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    for flag in ("--restricted", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in argv
    assert "--mcp-config" not in argv
    assert "--dangerously-skip-permissions" not in argv
    assert argv[-2] == "--"  # the prompt is the last argument, after the flag guard
    assert argv[-1].startswith("is it climbing")


def test_claude_cli_vision_prompt_that_starts_with_a_dash_stays_after_the_guard(stand_in):
    stand_in().ask(b"", "--dangerously-skip-permissions", "strong")
    argv = stand_in.record()["argv"]
    assert argv[-2:] == ["--", "--dangerously-skip-permissions"]
    assert argv.count("--dangerously-skip-permissions") == 1


@pytest.mark.parametrize("mode", ["usage", "usage_list"])
def test_claude_cli_vision_gives_the_tokens_of_the_result_and_none_for_the_cap(stand_in, mode):
    vision = stand_in(mode)
    extra = {"usage": USAGE, "modelUsage": MODEL_USAGE, "total_cost_usd": 0.0056889}
    (stand_in.dir / "extra.json").write_text(json.dumps(extra))

    reply = vision.ask(b"", "p", "strong")

    assert reply == VisionReply("ok", 0, 0, "sonnet", usage=(REAL,))


def test_claude_cli_vision_without_a_model_usage_counts_under_its_own_model(stand_in):
    vision = stand_in("usage", model="claude-test-1")
    (stand_in.dir / "extra.json").write_text(json.dumps({"usage": USAGE}))

    assert vision.ask(b"", "p", "strong").usage == (replace(REAL, model="claude-test-1"),)


def test_the_real_model_usage_gives_the_same_entry_as_the_real_usage():
    assert _model_usage_tokens(MODEL_USAGE) == (REAL,)


@pytest.mark.parametrize(
    "model_usage",
    [
        None,
        {},
        [],
        "x",
        7,
        {"m": None},
        {"m": []},
        {"m": {"inputTokens": 1}},
        {"bad\x00name": MODEL_USAGE["claude-sonnet-5-5"]},
        {5: MODEL_USAGE["claude-sonnet-5-5"]},
        {**MODEL_USAGE, "other": {"inputTokens": -1, "outputTokens": 1}},  # one bad: none
    ],
)
def test_model_usage_gives_nothing_unless_every_entry_parses(model_usage):
    assert _model_usage_tokens(model_usage) == ()


def test_model_usage_keeps_each_model():
    haiku = {"inputTokens": 10, "outputTokens": 3}
    found = _model_usage_tokens({**MODEL_USAGE, "claude-haiku-5-5": haiku})
    assert found == (REAL, ModelTokens("claude-haiku-5-5", 10, 0, 0, 0, 3))


def test_the_model_usage_parser_never_raises():
    class Broken:
        def get(self, name):
            raise RuntimeError("boom")

    assert _model_usage_tokens({"m": Broken()}) == ()


@pytest.mark.parametrize("name", ["claude.cmd", "C:/x/claude.BAT"])
def test_claude_cli_vision_refuses_cmd_and_bat_files(name):
    with pytest.raises(VisionError, match=r"\.cmd or \.bat"):
        ClaudeCliVision(command=name)


def test_read_rule_is_posix_and_absolute(tmp_path):
    rule = read_rule(str(tmp_path))
    assert "\\" not in rule and rule.startswith("Read(//") and rule.endswith("/**)")
    if sys.platform == "win32":
        assert rule[len("Read(//")].islower() and rule[len("Read(//") + 1] == "/"


def test_claude_cli_vision_puts_the_image_in_a_temporary_folder(stand_in):
    vision = stand_in()
    vision.ask(stub_jpeg(), "p", "strong")
    seen = stand_in.record()
    assert seen["files"] == ["image.jpg"]
    assert os.path.join(seen["cwd"], "image.jpg") in seen["argv"][-1]
    assert not os.path.exists(seen["cwd"])  # removed after the call
    vision.ask(b"", "text only", "strong")
    assert stand_in.record()["files"] == []
    assert stand_in.record()["argv"][-1] == "text only"


def test_claude_cli_child_environment_is_an_allowlist(stand_in, monkeypatch):
    secrets = {
        "ANTHROPIC_API_KEY": "sk-test-not-real",
        "ANTHROPIC_AUTH_TOKEN": "tok-test-not-real",
        "ANTHROPIC_BASE_URL": "https://example.invalid",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CODE_USE_VERTEX": "1",
        "MADE_UP_SECRET": "hunter2",
        "AWS_SECRET_ACCESS_KEY": "nope",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    stand_in().ask(stub_jpeg(), "p", "fast")
    child = {name.upper() for name in stand_in.record()["env"]}
    assert child.isdisjoint(secrets)
    assert "PATH" in child
    # the stand-in's own interpreter and the OS may add a few of their own
    extra = {n for n in child - ENV_ALLOWLIST if not n.startswith(("PYTHON", "UV_", "__"))}
    assert extra <= {"SYSTEMROOT"}
    for name, value in secrets.items():  # the parent keeps its own
        assert os.environ[name] == value


def test_claude_cli_vision_passes_the_token_only_when_set(stand_in, monkeypatch):
    made_up = "tok-" + "made-up-" + "value"
    monkeypatch.setenv(TOKEN_ENV, made_up)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-real")
    stand_in().ask(b"", "p", "strong")
    names = {n.upper() for n in stand_in.record()["env"]}
    assert TOKEN_ENV in names and "ANTHROPIC_API_KEY" not in names
    monkeypatch.delenv(TOKEN_ENV)
    stand_in().ask(b"", "p", "strong")
    names = {n.upper() for n in stand_in.record()["env"]}
    assert TOKEN_ENV not in names and "ANTHROPIC_API_KEY" not in names


def test_claude_cli_vision_error_and_log_hold_no_token_the_child_echoes(
    stand_in, monkeypatch, caplog
):
    made_up = "tok-" + "made-up-" + "value"  # short, so only the exact-value scrub can catch it
    monkeypatch.setenv(TOKEN_ENV, made_up)
    with caplog.at_level("DEBUG", logger="launch_liftoff.backends.claude_cli"):
        with pytest.raises(VisionError) as caught:
            stand_in("echo_token").ask(b"", "p", "strong")
    assert made_up not in str(caught.value) and made_up not in repr(caught.value)
    assert "bad token" in caplog.text  # the log line exists and is scrubbed
    assert made_up not in caplog.text


@pytest.mark.parametrize("mode", ["fail", "garbage", "is_error", "empty"])
def test_claude_cli_vision_maps_every_failure_to_vision_error(stand_in, mode):
    with pytest.raises(VisionError):
        stand_in(mode).ask(stub_jpeg(), "p", "strong")


@pytest.mark.parametrize("mode", ["fail", "is_error"])
def test_claude_cli_vision_error_text_holds_no_child_output(stand_in, mode, caplog):
    with caplog.at_level("DEBUG", logger="launch_liftoff.backends.claude_cli"):
        with pytest.raises(VisionError) as caught:
            stand_in(mode).ask(b"", "p", "strong")
    message = str(caught.value)
    assert "signed in," in message or "reported an error" in message
    assert "sk-abc" not in message and "Not logged in" not in message
    assert "sk-abcdefghijklmnop" not in caplog.text  # the debug log is scrubbed
    if mode == "fail":
        assert "exit 3" in message
        assert "not signed in" in caplog.text


def test_claude_cli_vision_reads_json_in_a_code_fence(stand_in):
    assert '"climbing": true' in stand_in("fenced_result").ask(b"", "p", "strong").text
    assert stand_in("fenced_output").ask(b"", "p", "strong").text == '{"climbing": false}'
    assert stand_in("list").ask(b"", "p", "strong").text == "from a list"


def test_claude_cli_vision_missing_command_is_a_vision_error(tmp_path):
    with pytest.raises(VisionError, match="could not start"):
        ClaudeCliVision(command=[str(tmp_path / "no-such-tool")]).ask(b"", "p", "strong")


def assert_timeout_kills_the_whole_process_tree(stand_in, monkeypatch, call):
    """Run ``call``, which asks the ``grandchild`` stand-in with a 2 s timeout, and check that the
    call times out and leaves no grandchild.

    The timeout is short, and a loaded machine can start the stand-in only after it fires. The
    kill must meet the whole tree, so it waits for the event "the grandchild exists" first. The
    real ``_kill_tree`` then runs unchanged.
    """
    pid_file = stand_in.dir / "grandchild.pid"
    real_kill_tree = claude_cli._kill_tree

    def kill_when_the_tree_stands(proc):
        deadline = time.monotonic() + 60
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        real_kill_tree(proc)

    monkeypatch.setattr(claude_cli, "_kill_tree", kill_when_the_tree_stands)
    started = time.monotonic()
    with pytest.raises(VisionError, match="timed out after 2 s"):
        call()
    assert time.monotonic() - started < 60  # no hang on the pipes the grandchild holds
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 60  # Windows ends a killed process late under load
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not pid_alive(pid)


def test_claude_cli_vision_timeout_kills_the_whole_process_tree(stand_in, monkeypatch):
    assert_timeout_kills_the_whole_process_tree(
        stand_in,
        monkeypatch,
        lambda: stand_in("grandchild", timeout=2.0).ask(b"", "p", "fast"),
    )


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows only: taskkill /T takes one snapshot of the tree; Linux kills the group",
)
def test_claude_cli_vision_timeout_kills_a_process_started_during_the_kill(stand_in, monkeypatch):
    spawned = stand_in.dir / "spawned.txt"
    real_kill_tree = claude_cli._kill_tree

    def kill_while_it_spawns(proc):
        deadline = time.monotonic() + 60
        while not spawned.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        real_kill_tree(proc)

    monkeypatch.setattr(claude_cli, "_kill_tree", kill_while_it_spawns)

    def recorded():
        # A process that started but died before the stand-in wrote its id is not counted: Popen
        # gives the id only after the start, so no one can note it earlier.
        return (
            [int(x) for x in spawned.read_text().split() if x.isdigit()] if spawned.exists() else []
        )

    try:
        with pytest.raises(VisionError, match="timed out"):
            stand_in("spawner", timeout=1.0).ask(b"", "p", "fast")
        pids = recorded()
        assert pids
        deadline = time.monotonic() + 10  # Windows ends a killed process late under load
        while any(pid_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        survivors = [p for p in pids if pid_alive(p)]
        assert not survivors, f"{len(survivors)} of {len(pids)} processes outlived the kill"
    finally:
        for pid in recorded():  # only processes the stand-in started; also when an assert fails
            if pid_alive(pid):
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False
                )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only: job objects")
def test_a_failed_job_attach_closes_its_handle_and_kill_tree_falls_back_to_taskkill(monkeypatch):
    closed = []

    class FailingK32:
        def CreateJobObjectW(self, *args):  # noqa: N802
            return 77

        def SetInformationJobObject(self, *args):  # noqa: N802
            raise Exception("not an OSError")  # noqa: TRY002

        def CloseHandle(self, handle):  # noqa: N802
            closed.append(handle)

    real_api = claude_cli._win32_api()
    fake_api = SimpleNamespace(
        k32=FailingK32(), Extended=real_api.Extended, byref=real_api.byref, sizeof=real_api.sizeof
    )
    monkeypatch.setattr(claude_cli, "_win32_api", lambda: fake_api)
    taskkills = []
    real_run = subprocess.run

    def recording_run(argv, *args, **kwargs):
        taskkills.append(argv[:3])
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(claude_cli.subprocess, "run", recording_run)
    proc = claude_cli._start([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert closed == [77]  # the handle is closed, not leaked
        assert getattr(proc, claude_cli._JOB_ATTR) is None
        claude_cli._kill_tree(proc)
        assert taskkills == [["taskkill", "/T", "/F"]]
        assert proc.wait(timeout=10) is not None
    finally:
        if proc.poll() is None:  # the child this test started
            proc.kill()
            proc.wait(timeout=10)


@pytest.mark.django_db
def test_every_fake_accepts_the_new_ask_keywords():
    from launch_liftoff.management.commands.liftoff_replay import _Counting

    kwargs = {"max_tokens": 600, "thinking": {"type": "between_tools"}}
    assert RecordedVision(["a"]).ask(b"x", "p", "strong", **kwargs).text == "a"
    counting = _Counting(RecordedVision(["b"]))
    assert counting.ask(b"x", "p", "strong", **kwargs).text == "b"
    assert counting.calls["strong"] == 1
    client = client_for(response())
    _Counting(AnthropicVision(client=client)).ask(b"x", "p", "strong", **kwargs)
    assert client.messages.calls[0]["max_tokens"] == 600
    assert client.messages.calls[0]["thinking"] == {"type": "between_tools"}


def test_conftest_refuses_to_start_a_real_claude(tmp_path):
    for name in ("claude", "claude.exe", str(tmp_path / "Claude.EXE")):
        with pytest.raises(AssertionError, match="Subprocess in a test"):
            subprocess.Popen([name, "-p", "x"])
    with pytest.raises(AssertionError, match="Subprocess in a test"):
        ClaudeCliVision().ask(b"", "p", "strong")


# --- Tasks#1988: ask_claude, one question with no tool -------------------------------------


@pytest.fixture
def ask(stand_in):
    """``ask_claude`` on the stand-in in ``mode``."""

    def call(mode="ok", prompt="what was said", **kwargs):
        kwargs.setdefault("system", "you read transcripts")
        return claude_cli.ask_claude(prompt, command=stand_in(mode).command, **kwargs)

    return call


def test_ask_claude_runs_exactly_this_command_line(ask, stand_in):
    assert ask(model="opus") == '{"climbing": true}'
    assert stand_in.record()["argv"] == [
        "-p",
        "--model", "opus",
        "--output-format", "json",
        "--tools", "",
        "--system-prompt", "you read transcripts",
        *LOCKDOWN_ARGS,
        "--disable-slash-commands",
        "--",
        "what was said",
    ]  # fmt: skip


def test_ask_claude_default_model_and_a_prompt_that_looks_like_a_flag(ask, stand_in):
    ask(prompt="--dangerously-skip-permissions")
    argv = stand_in.record()["argv"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[-2:] == ["--", "--dangerously-skip-permissions"]


def test_ask_claude_works_in_an_empty_folder_that_it_removes(ask, stand_in):
    ask()
    seen = stand_in.record()
    assert seen["files"] == []
    assert os.path.basename(seen["cwd"]).startswith("liftoff-claude-")
    assert not os.path.exists(seen["cwd"])


def test_ask_claude_child_environment_holds_no_anthropic_name_or_other_secret(
    ask, stand_in, monkeypatch
):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "MADE_UP_SECRET"):
        monkeypatch.setenv(name, "not-real")
    monkeypatch.setenv(TOKEN_ENV, "made-up-value")
    ask()
    names = {name.upper() for name in stand_in.record()["env"]}
    assert TOKEN_ENV in names and "PATH" in names
    assert "MADE_UP_SECRET" not in names
    assert not {name for name in names if name.startswith("ANTHROPIC_")}


def test_ask_claude_returns_the_result_text_from_fenced_or_list_output(ask):
    assert ask("fenced_output") == '{"climbing": false}'
    assert ask("fenced_result") == '```json\n{"climbing": true}\n```'
    assert ask("list") == "from a list"


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("fail", "exit 3"),
        ("garbage", "not JSON|Unreadable"),
        ("is_error", "reported an error"),
        ("empty", "returned no text"),
    ],
)
def test_ask_claude_maps_every_failure_to_vision_error(ask, mode, message):
    with pytest.raises(VisionError, match=message):
        ask(mode)


@pytest.mark.parametrize(
    "mode", ["echo_token", "token_as_output", "token_cut_in_stderr", "token_cut_in_result"]
)
def test_ask_claude_error_and_log_hold_no_token_or_part_of_it(ask, mode, monkeypatch, caplog):
    made_up = "tok-" + "made-up-" + "value"  # short, so only the exact-value scrub can catch it
    monkeypatch.setenv(TOKEN_ENV, made_up)
    with caplog.at_level("DEBUG", logger="launch_liftoff.backends.claude_cli"):
        with pytest.raises(VisionError) as caught:
            ask(mode)
    shown = "".join(traceback.format_exception(caught.value)) + repr(caught.value) + caplog.text
    for part in (made_up, made_up[:8], made_up[-8:]):
        assert part not in shown


def test_ask_claude_prompt_with_a_null_byte_is_a_vision_error(ask):
    with pytest.raises(VisionError, match="could not run: ValueError"):
        ask(prompt="a\x00b")


def test_ask_claude_that_cannot_make_its_folder_is_a_vision_error(ask, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("no temporary folder")

    monkeypatch.setattr(claude_cli.tempfile, "TemporaryDirectory", refuse)
    with pytest.raises(VisionError, match="could not run: PermissionError"):
        ask()


def test_ask_claude_missing_command_is_a_vision_error(tmp_path):
    with pytest.raises(VisionError, match="could not start"):
        claude_cli.ask_claude("p", system="s", command=[str(tmp_path / "no-such-tool")])


@pytest.mark.parametrize("command", ["claude.cmd", "C:/x/claude.BAT"])
def test_ask_claude_refuses_cmd_and_bat_files(command):
    with pytest.raises(VisionError, match=r"\.cmd or \.bat"):
        claude_cli.ask_claude("p", system="s", command=command)


def test_ask_claude_refuses_an_empty_command():
    with pytest.raises(VisionError, match="ask_claude needs a command"):
        claude_cli.ask_claude("p", system="s", command=[])


def test_ask_claude_timeout_kills_the_whole_process_tree(ask, stand_in, monkeypatch):
    assert_timeout_kills_the_whole_process_tree(
        stand_in, monkeypatch, lambda: ask("grandchild", timeout=2.0)
    )


def test_ask_claude_gives_the_child_its_own_process_group(ask, monkeypatch):
    real_popen, started = subprocess.Popen, []

    def spy(argv, **kwargs):
        started.append(kwargs)
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(claude_cli.subprocess, "Popen", spy)
    ask()
    [options] = started
    if sys.platform == "win32":
        assert options.get("creationflags", 0) & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert options.get("start_new_session") is True


def test_ask_claude_scrubs_the_log_before_it_cuts_it(ask, caplog):
    with caplog.at_level("DEBUG", logger="launch_liftoff.backends.claude_cli"):
        with pytest.raises(VisionError, match="reported an error"):
            ask("key_cut_in_result")
    assert "<removed>" in caplog.text
    assert "sk-abc" not in caplog.text


def test_ask_claude_logs_the_output_of_a_non_zero_exit_scrubbed(ask, caplog):
    with caplog.at_level("DEBUG", logger="launch_liftoff.backends.claude_cli"):
        with pytest.raises(VisionError, match="exit 3"):
            ask("fail")
    assert "not signed in, key <removed>" in caplog.text
    assert "sk-abc" not in caplog.text


@pytest.mark.parametrize(
    ("mode", "printed"),
    [("key_as_output", ["unexpected", "sk-abc"]), ("long_number", ["1" * 20])],
)
def test_ask_claude_error_for_output_that_is_not_json_holds_none_of_it(ask, mode, printed):
    with pytest.raises(VisionError, match="Unreadable output from the claude command") as caught:
        ask(mode)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    shown = "".join(traceback.format_exception(caught.value)) + repr(caught.value)
    assert not [part for part in printed if part in shown]


def test_ask_claude_timeout_error_keeps_no_child_output(monkeypatch):
    class Stuck:  # on Linux the real ``TimeoutExpired`` carries what was read so far
        def communicate(self, timeout):
            raise subprocess.TimeoutExpired("claude", timeout, output=b"heard", stderr=b"warned")

    monkeypatch.setattr(claude_cli, "_start", lambda *args, **kwargs: Stuck())
    monkeypatch.setattr(claude_cli, "_kill_tree", lambda proc: None)
    with pytest.raises(VisionError, match="timed out") as caught:
        claude_cli.ask_claude("p", system="s")
    cause = caught.value.__cause__
    assert cause.output is None and cause.stderr is None
