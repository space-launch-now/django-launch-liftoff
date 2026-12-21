"""``ClaudeCliPool`` against a fake child that speaks stream-JSON. No real ``claude`` runs."""

import json
import os
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace

import pytest

from launch_liftoff.backends.claude_cli import TOKEN_ENV, ClaudeCliPool, ClaudeCliTieredPool
from launch_liftoff.errors import LimitReached, NotLoggedIn, VisionError
from launch_liftoff.priority import first_in_line
from launch_liftoff.testing import stub_jpeg
from launch_liftoff.types import ModelTokens, VisionBackend, VisionReply

from ._procs import pid_alive
from .test_model_tokens import MODEL_USAGE, REAL, USAGE

FAKE_CHILD = r"""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
pid = os.getpid()
with open(os.path.join(here, f"child-{pid}.json"), "w") as fh:
    json.dump({
        "argv": sys.argv[1:],
        "env": sorted(os.environ),
        "fixed": {n: os.environ.get(n) for n in
                  ("DISABLE_AUTOUPDATER", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                   "CLAUDE_CODE_EXTRA_BODY")},
        "cwd": os.getcwd(),
        "files": os.listdir(os.getcwd()),
    }, fh)


def emit(event):
    print(json.dumps(event), flush=True)


def result(text, **extra):
    emit({"type": "result", "subtype": "success", "is_error": False, "result": text, **extra})


def scripted_extra():
    # More keys for the ``result`` of a look, for example ``usage`` and ``modelUsage``.
    try:
        with open(os.path.join(here, "extra.json")) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


SECRET = "sk-abcdefghijklmnopqrstuvwx MODELTEXT"  # what the child says; never in an error
context = []
clears = 0
for line in sys.stdin:
    content = json.loads(line)["message"]["content"]
    mode = open(os.path.join(here, "mode.txt")).read().strip()
    emit({"type": "system", "subtype": "init", "tools": []})
    print("this line is not json", flush=True)
    emit({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}})
    if content == "/clear":
        context.clear()
        clears += 1
        result("", total_cost_usd=0, modelUsage={})
        continue
    if mode == "die":
        sys.exit(1)
    if mode.startswith("sleep:"):
        open(os.path.join(here, f"asleep-{pid}"), "w").close()  # the look is in flight
        time.sleep(float(mode[6:]))
    if mode == "limit_event":
        emit({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}})
    if mode == "limit_result":
        emit({"type": "result", "subtype": "success", "is_error": True,
              "result": "You've hit your weekly limit " + SECRET})
        continue
    if mode == "login":
        emit({"type": "result", "subtype": "success", "is_error": True,
              "result": "Not logged in - Please run /login " + SECRET})
        continue
    if mode == "echo_token":
        emit({"type": "result", "subtype": "success", "is_error": True,
              "result": "Not logged in " + os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")})
        continue
    if mode == "error":
        emit({"type": "result", "subtype": "error_max_turns", "is_error": True, "result": SECRET})
        continue
    if mode == "empty":
        result("  ")
        continue
    context.append(content)
    images = [b for b in content if b["type"] == "image"]
    result(json.dumps({"climbing": True, "ctx": len(context), "clears": clears, "pid": pid,
                       "images": len(images), "prompt": content[0]["text"]}), **scripted_extra())
    if mode == "exit_after_answer":
        sys.exit(0)
"""


@pytest.fixture
def pool(tmp_path):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CHILD, encoding="utf-8")
    (tmp_path / "mode.txt").write_text("ok")
    made = []

    def build(mode="ok", **kwargs):
        (tmp_path / "mode.txt").write_text(mode)
        kwargs.setdefault("timeout", 20.0)
        built = ClaudeCliPool(command=[sys.executable, str(script)], **kwargs)
        made.append(built)
        return built

    build.mode = lambda mode: (tmp_path / "mode.txt").write_text(mode)
    build.records = lambda: _records(tmp_path)
    build.extra = lambda extra: (tmp_path / "extra.json").write_text(json.dumps(extra))
    build.asleep = lambda: list(tmp_path.glob("asleep-*"))
    yield build
    for built in made:
        built.close()


def _records(folder):
    """The record of each child that has finished writing it (a half-written file is skipped)."""
    found = {}
    for path in folder.glob("child-*.json"):
        try:
            found[int(path.stem.split("-")[1])] = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return found


def wait_until(check, seconds=60.0):  # an upper limit: it returns as soon as the check holds
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.05)
    return check()


def look(pool_, prompt="is it climbing"):
    reply = pool_.ask(stub_jpeg(), prompt, "strong", max_tokens=600)
    return reply, json.loads(reply.text)


def test_one_look_sends_the_picture_inline_and_returns_the_reply(pool):
    backend = pool(model="claude-test-1")
    assert isinstance(backend, VisionBackend)
    reply, body = look(backend)
    assert reply == VisionReply(text=reply.text, tokens_in=0, tokens_out=0, model="claude-test-1")
    assert body["climbing"] is True and body["images"] == 1 and body["prompt"] == "is it climbing"
    assert json.loads(backend.ask(b"", "text only", "fast").text)["images"] == 0


def test_the_child_is_locked_down(pool):
    backend = pool(model="claude-test-1")
    _, body = look(backend)
    seen = pool.records()[body["pid"]]
    argv = seen["argv"]
    assert argv[0] == "-p"
    assert argv[argv.index("--model") + 1] == "claude-test-1"
    assert argv[argv.index("--tools") + 1] == ""  # no tool at all
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    for flag in ("--restricted", "--strict-mcp-config", "--no-session-persistence", "--verbose"):
        assert flag in argv
    for flag in ("--mcp-config", "--dangerously-skip-permissions", "--disable-slash-commands"):
        assert flag not in argv  # /clear needs the slash commands; the child has no tool
    denied = argv[argv.index("--disallowedTools") + 1 :]
    for tool in ("Bash", "Edit", "Write", "WebFetch", "mcp__*"):
        assert tool in denied
    assert seen["files"] == []  # an empty working folder
    cwd = seen["cwd"]
    backend.close()
    assert not os.path.exists(cwd)


def test_the_context_is_cleared_between_looks_and_not_before_the_first(pool):
    backend = pool(size=1)
    bodies = [look(backend)[1] for _ in range(3)]
    assert {b["pid"] for b in bodies} == {bodies[0]["pid"]}  # one process, used again
    assert [b["ctx"] for b in bodies] == [1, 1, 1]  # each look starts empty
    assert [b["clears"] for b in bodies] == [0, 1, 2]  # none before the first look


def test_looks_in_parallel_use_one_process_each(pool):
    backend = pool(mode="sleep:1.0", size=3)
    bodies, errors = [], []

    def run():
        try:
            bodies.append(look(backend)[1])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(3)]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    elapsed = time.monotonic() - started
    assert not errors
    assert len({b["pid"] for b in bodies}) == 3
    assert elapsed < 2.9  # three one-second looks ran side by side, not in a row


def test_many_threads_share_a_small_pool(pool):
    backend = pool(mode="sleep:0.05", size=2)
    bodies, errors = [], []

    def run():
        try:
            bodies.append(look(backend)[1])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and len(bodies) == 8
    assert len({b["pid"] for b in bodies}) <= 2
    assert all(b["ctx"] == 1 for b in bodies)


def test_a_call_waits_for_a_free_process_and_then_fails_with_a_clear_error(pool):
    backend = pool(mode="sleep:2.0", size=1, wait_s=0.3)
    holder = threading.Thread(target=lambda: look(backend))
    holder.start()
    assert wait_until(lambda: len(backend._all) == 1)
    started = time.monotonic()
    with pytest.raises(VisionError, match="No claude process was free within 0.3 s"):
        look(backend)
    assert time.monotonic() - started < 1.5
    holder.join(30)


def test_a_timeout_kills_the_process_and_the_next_look_gets_a_new_one(pool):
    backend = pool(mode="sleep:30", size=1, timeout=1.0)
    started = time.monotonic()
    with pytest.raises(VisionError, match="timed out after 1 s"):
        look(backend)
    assert time.monotonic() - started < 60  # the timeout is 1 s; this only catches a hang
    (old,) = pool.records()
    assert wait_until(lambda: not pid_alive(old))
    pool.mode("ok")
    assert look(backend)[1]["pid"] != old
    assert len(backend._all) == 1


def test_a_process_that_dies_during_a_look_is_replaced(pool):
    backend = pool(mode="die", size=1)
    with pytest.raises(VisionError, match="ended before it answered"):
        look(backend)
    (old,) = pool.records()
    assert wait_until(lambda: not pid_alive(old))
    pool.mode("ok")
    assert look(backend)[1]["pid"] != old


def test_a_process_that_died_while_idle_is_replaced_without_a_failed_look(pool):
    backend = pool(mode="exit_after_answer", size=1)
    first = look(backend)[1]["pid"]
    pool.mode("ok")
    assert wait_until(lambda: not any(c.alive() for c in backend._all))
    assert look(backend)[1]["pid"] != first


def test_a_process_is_replaced_after_the_set_number_of_looks(pool):
    backend = pool(size=1, recycle_after=2)
    pids = [look(backend)[1]["pid"] for _ in range(5)]
    assert pids[0] == pids[1] != pids[2] == pids[3] != pids[4]
    assert wait_until(lambda: not pid_alive(pids[0]))


def test_close_leaves_no_process_and_later_calls_fail(pool):
    backend = pool(size=3)
    for _ in range(2):  # warm two processes
        look(backend)
    pids = list(pool.records())
    assert pids and all(pid_alive(p) for p in pids)
    backend.close()
    assert wait_until(lambda: not any(pid_alive(p) for p in pids))
    with pytest.raises(VisionError, match="closed"):
        look(backend)
    backend.close()  # twice is fine


def test_close_ends_a_look_that_is_in_flight(pool):
    backend = pool(mode="sleep:30", size=1)
    caught = []

    def run():
        try:
            look(backend)
        except VisionError as exc:
            caught.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    # Wait for the event, not a fixed time: the child has the message and sleeps inside the look.
    assert wait_until(lambda: len(backend._all) == 1 and bool(pool.records()) and pool.asleep())
    backend.close()
    thread.join(60)
    assert not thread.is_alive() and len(caught) == 1
    (pid,) = pool.records()
    assert wait_until(lambda: not pid_alive(pid))


@pytest.mark.parametrize("mode", ["limit_event", "limit_result"])
def test_a_plan_limit_raises_limit_reached_and_is_not_retried(pool, mode):
    backend = pool(mode=mode, size=1)
    with pytest.raises(LimitReached):
        look(backend)
    assert len(pool.records()) == 1  # one process, one try


def test_not_logged_in_raises_a_login_error_even_when_the_subtype_says_success(pool):
    backend = pool(mode="login", size=1)
    with pytest.raises(NotLoggedIn, match="not signed in"):
        look(backend)
    assert len(pool.records()) == 1


@pytest.mark.parametrize("mode", ["limit_event", "limit_result", "login", "error", "empty", "die"])
def test_no_error_message_holds_child_output(pool, mode, caplog):
    backend = pool(mode=mode, size=1)
    with caplog.at_level("DEBUG"):
        with pytest.raises(VisionError) as caught:
            look(backend)
    exc = caught.value
    for text in (str(exc), repr(exc), caplog.text):
        assert "MODELTEXT" not in text and "sk-abc" not in text
        assert "weekly limit" not in text and "max_turns" not in text
    assert exc.__cause__ is None  # no chained error that could carry child text


def test_the_child_environment_never_has_an_anthropic_name(pool, monkeypatch):
    secrets = {
        "ANTHROPIC_API_KEY": "sk-test-not-real",
        "ANTHROPIC_AUTH_TOKEN": "tok-test-not-real",
        "ANTHROPIC_BASE_URL": "https://example.invalid",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "MADE_UP_SECRET": "hunter2",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    _, body = look(pool(size=1))
    seen = pool.records()[body["pid"]]
    names = {n.upper() for n in seen["env"]}
    assert names.isdisjoint(secrets)
    assert not any(n.startswith("ANTHROPIC") for n in names)
    assert "PATH" in names
    assert seen["fixed"] == {
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_EXTRA_BODY": None,  # the default pool thinks
    }
    for name, value in secrets.items():  # the parent keeps its own
        assert os.environ[name] == value


EXTRA_BODY = "CLAUDE_CODE_EXTRA_BODY"
NO_THINKING = {"thinking": {"type": "disabled"}}


def _thinking_of(pool_, body):
    """The child's CLAUDE_CODE_EXTRA_BODY, parsed as JSON (None when it is not set)."""
    raw = pool_.records()[body["pid"]]["fixed"][EXTRA_BODY]
    return None if raw is None else json.loads(raw)


def test_a_pool_thinks_by_default_and_think_false_turns_thinking_off(pool, monkeypatch):
    monkeypatch.delenv(EXTRA_BODY, raising=False)
    _, body = look(pool(size=1))
    assert _thinking_of(pool, body) is None
    _, body = look(pool(size=1, think=False))
    assert _thinking_of(pool, body) == NO_THINKING


@pytest.mark.parametrize("think", [True, False])
def test_the_parents_thinking_settings_never_reach_the_child(pool, monkeypatch, think):
    parent_body = '{"thinking": {"type": "enabled", "budget_tokens": 9999}}'
    monkeypatch.setenv(EXTRA_BODY, parent_body)
    monkeypatch.setenv("MAX_THINKING_TOKENS", "31999")
    _, body = look(pool(size=1, think=think))
    seen = pool.records()[body["pid"]]
    assert "MAX_THINKING_TOKENS" not in seen["env"]
    # think=True: the parent's value is dropped.
    # think=False: the pool's own value, not the parent's.
    assert _thinking_of(pool, body) == (None if think else NO_THINKING)
    assert os.environ[EXTRA_BODY] == parent_body  # the parent keeps its own


MADE_UP_TOKEN = "tok-" + "made-up-" + "value"  # built here: not a real token, short on purpose


def test_the_token_reaches_the_child_when_set_and_not_when_unset(pool, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, MADE_UP_TOKEN)
    _, body = look(pool(size=1))
    assert TOKEN_ENV in pool.records()[body["pid"]]["env"]
    assert os.environ[TOKEN_ENV] == MADE_UP_TOKEN  # the parent keeps its own
    monkeypatch.delenv(TOKEN_ENV)
    _, body = look(pool(size=1))
    assert TOKEN_ENV not in pool.records()[body["pid"]]["env"]
    monkeypatch.setenv(TOKEN_ENV, "")  # an empty value is the same as none
    _, body = look(pool(size=1))
    assert TOKEN_ENV not in pool.records()[body["pid"]]["env"]


@pytest.mark.parametrize("with_token", [True, False])
def test_no_anthropic_or_provider_name_reaches_the_child_with_or_without_the_token(
    pool, monkeypatch, with_token
):
    if with_token:
        monkeypatch.setenv(TOKEN_ENV, MADE_UP_TOKEN)
    else:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.setenv(name, "not-real")
    _, body = look(pool(size=1))
    names = {n.upper() for n in pool.records()[body["pid"]]["env"]}
    assert not any(n.startswith(("ANTHROPIC", "CLAUDE_CODE_USE_")) for n in names)
    assert (TOKEN_ENV in names) is with_token


@pytest.mark.parametrize("mode", ["echo_token", "login", "error"])
def test_a_child_that_echoes_the_token_gives_no_error_or_log_line_with_it(
    pool, monkeypatch, caplog, mode
):
    monkeypatch.setenv(TOKEN_ENV, MADE_UP_TOKEN)
    backend = pool(mode=mode, size=1)
    with caplog.at_level("DEBUG"):
        with pytest.raises(VisionError) as caught:
            look(backend)
    exc = caught.value
    for text in (str(exc), repr(exc), caplog.text, repr(backend.__dict__)):
        assert MADE_UP_TOKEN not in text
    assert exc.__cause__ is None


def test_not_logged_in_names_the_variable_and_not_a_value(pool, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, MADE_UP_TOKEN)
    with pytest.raises(NotLoggedIn) as caught:
        look(pool(mode="echo_token", size=1))
    assert TOKEN_ENV in str(caught.value) and MADE_UP_TOKEN not in str(caught.value)


def test_the_pool_refuses_bad_settings_and_odd_input(pool):
    for name in ("claude.cmd", "claude.BAT"):
        with pytest.raises(VisionError, match=r"\.cmd or \.bat"):
            ClaudeCliPool(command=name)
    with pytest.raises(VisionError, match="needs a command"):
        ClaudeCliPool(command=[])
    with pytest.raises(VisionError, match="at least 1"):
        ClaudeCliPool(command="claude", size=0)
    with pytest.raises(VisionError, match="slash"):
        look(pool(), prompt="/clear")


def test_a_missing_command_is_a_vision_error_and_frees_its_slot(tmp_path):
    backend = ClaudeCliPool(command=[str(tmp_path / "no-such-tool")], size=1, wait_s=0.5)
    try:
        for _ in range(2):  # the slot comes back, so the second call fails the same way
            with pytest.raises(VisionError, match="could not start"):
                backend.ask(b"", "p", "strong")
    finally:
        backend.close()


def test_the_conftest_guard_still_blocks_a_real_claude():
    backend = ClaudeCliPool(command="claude")
    try:
        with pytest.raises(AssertionError, match="Subprocess in a test"):
            backend.ask(b"", "p", "strong")
    finally:
        backend.close()


def test_a_look_carries_the_tokens_of_its_own_turn_and_none_for_the_cap(pool):
    pool.extra({"usage": USAGE, "modelUsage": MODEL_USAGE, "total_cost_usd": 0.0056889})
    backend = pool(size=1)

    replies = [look(backend)[0] for _ in range(2)]  # the second look sends ``/clear`` first

    assert [r.usage for r in replies] == [(REAL,), (REAL,)]
    assert [(r.tokens_in, r.tokens_out) for r in replies] == [(0, 0), (0, 0)]


def test_a_turn_that_used_two_models_keeps_both(pool):
    haiku = {"inputTokens": 10, "outputTokens": 3}
    pool.extra({"usage": USAGE, "modelUsage": {**MODEL_USAGE, "claude-haiku-5-5": haiku}})

    reply = look(pool())[0]

    assert reply.usage == (REAL, ModelTokens("claude-haiku-5-5", 10, 0, 0, 0, 3))


@pytest.mark.parametrize("model_usage", [None, {}, [1], {"m": None}])
def test_without_a_model_usage_the_usage_counts_under_the_backend_model(pool, model_usage):
    pool.extra({"usage": USAGE, "modelUsage": model_usage})

    reply = look(pool(model="claude-test-1"))[0]

    assert reply.usage == (replace(REAL, model="claude-test-1"),)


def test_a_result_with_no_usage_still_returns_its_text(pool):
    pool.extra({"usage": "x", "modelUsage": "y"})

    reply, body = look(pool())

    assert body["climbing"] is True and reply.usage == ()


# --- a call that is first in line (Tasks#2070) ---------------------------------------------------


class Queued:
    """Looks on threads against a busy pool. ``served`` holds, for each name, the number of looks
    its process had answered before (the child counts its ``/clear``), so it gives the order."""

    def __init__(self, backend):
        self.backend = backend
        self.served: dict[str, int] = {}
        self.errors: dict[str, str] = {}
        self.threads: list[threading.Thread] = []

    def start(self, name, *, first=False, keep=False):
        """Start a look and return once it waits for a process. ``keep``: the caller takes a
        process and does not give it back, as a look that is still in flight."""
        waiting = len(self.backend._cond._waiters)

        def run():
            try:
                with first_in_line() if first else nullcontext():
                    if keep:
                        self.served[name] = self.backend._acquire().looks
                    else:
                        self.served[name] = look(self.backend, name)[1]["clears"]
            except VisionError as exc:
                self.errors[name] = str(exc)

        thread = threading.Thread(target=run, name=name, daemon=True)
        self.threads.append(thread)
        thread.start()
        assert wait_until(lambda: len(self.backend._cond._waiters) > waiting, 20)

    def join(self):
        for thread in self.threads:
            thread.join(30)
        assert [t.name for t in self.threads if t.is_alive()] == []


@pytest.mark.parametrize("healthy", [True, False], ids=["a freed one", "a new one"])
def test_a_caller_that_is_first_in_line_gets_the_next_process(pool, healthy):
    # ``wait_s`` is far above the joins: a lost wakeup shows as a thread that is still alive.
    backend = pool(size=1, wait_s=120)
    busy = backend._acquire()
    queued = Queued(backend)
    queued.start("look-1")
    queued.start("look-2")
    queued.start("speech", first=True)  # it comes last

    backend._release(busy, healthy)
    queued.join()

    assert queued.errors == {}
    assert queued.served["speech"] == 0
    assert sorted(queued.served[n] for n in ("look-1", "look-2")) == [1, 2]
    assert look(backend)[1]["clears"] == 3  # ordinary calls go on as before


def test_a_process_left_over_by_a_first_in_line_caller_is_taken(pool):
    # Two processes free up and the first-in-line caller wakes last, so the other one goes
    # back to sleep beside an idle process: the first must wake it when it leaves.
    backend = pool(size=2, wait_s=120)
    busy = [backend._acquire(), backend._acquire()]
    wait = backend._cond.wait

    def wake_last(timeout=None):
        woken = wait(timeout)
        if threading.current_thread().name == "speech":
            wait(0.5)  # gives up the lock: the others run first
        return woken

    backend._cond.wait = wake_last
    queued = Queued(backend)
    queued.start("look-1")
    queued.start("speech", first=True, keep=True)  # its look does not end

    with backend._cond:
        for child in busy:
            backend._release(child, True)
    queued.join()

    assert queued.errors == {}
    assert sorted(queued.served) == ["look-1", "speech"]


def test_two_callers_that_are_first_in_line_both_go_before_the_others(pool):
    backend = pool(size=1, wait_s=120)
    busy = backend._acquire()
    queued = Queued(backend)
    queued.start("look-1")
    queued.start("speech-1", first=True)
    queued.start("speech-2", first=True)

    backend._release(busy, True)
    queued.join()

    assert queued.errors == {}
    assert sorted(queued.served[n] for n in ("speech-1", "speech-2")) == [0, 1]
    assert queued.served["look-1"] == 2


def test_a_first_in_line_caller_that_gives_up_lets_the_others_go_on(pool):
    backend = pool(size=1, wait_s=120)
    busy = backend._acquire()
    queued = Queued(backend)
    queued.start("look-1")
    backend.wait_s = 0.3  # for the next caller only
    queued.start("speech", first=True)
    queued.threads[-1].join(30)
    backend.wait_s = 120
    assert queued.errors == {"speech": "No claude process was free within 0.3 s"}

    backend._release(busy, True)
    queued.join()

    assert queued.served == {"look-1": 0}


def test_close_wakes_the_callers_behind_a_first_in_line_one(pool):
    backend = pool(size=1, wait_s=120)
    backend._acquire()
    queued = Queued(backend)
    queued.start("look-1")
    queued.start("speech", first=True)

    backend.close()
    queued.join()

    assert queued.errors == dict.fromkeys(("look-1", "speech"), "The claude pool is closed")


@pytest.fixture
def tiered(tmp_path):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CHILD, encoding="utf-8")
    (tmp_path / "mode.txt").write_text("ok")
    made = []

    def build(**kwargs):
        kwargs.setdefault("timeout", 20.0)
        built = ClaudeCliTieredPool(command=[sys.executable, str(script)], **kwargs)
        made.append(built)
        return built

    build.records = lambda: _records(tmp_path)
    yield build
    for built in made:
        built.close()


def _model_of(record):
    argv = record["argv"]
    return argv[argv.index("--model") + 1]


def test_each_tier_runs_on_its_own_model_and_process(tiered):
    backend = tiered(fast_model="claude-fast-1", strong_model="claude-strong-1")
    assert isinstance(backend, VisionBackend)
    fast = backend.ask(stub_jpeg(), "read the clock", "fast")
    strong = backend.ask(stub_jpeg(), "is it climbing", "strong", max_tokens=600)
    assert (fast.model, strong.model) == ("claude-fast-1", "claude-strong-1")
    records = tiered.records()
    fast_pid, strong_pid = json.loads(fast.text)["pid"], json.loads(strong.text)["pid"]
    assert fast_pid != strong_pid
    assert _model_of(records[fast_pid]) == "claude-fast-1"
    assert _model_of(records[strong_pid]) == "claude-strong-1"


def test_the_tiered_defaults_are_haiku_for_fast_and_sonnet_for_strong(tiered):
    backend = tiered()
    assert backend.ask(b"", "q", "fast").model == "claude-haiku-5-5"
    assert backend.ask(b"", "q", "strong").model == "claude-sonnet-5-5"


def test_each_tier_has_its_own_processes(tiered):
    backend = tiered(size=1)
    pids = {json.loads(backend.ask(b"", "q", tier).text)["pid"] for tier in ("fast", "strong")}
    assert len(pids) == 2  # size 1 per tier: the strong call did not wait for the fast process


def _fast_and_strong_thinking(backend, tiered):
    fast = json.loads(backend.ask(b"", "q", "fast").text)
    strong = json.loads(backend.ask(b"", "q", "strong").text)
    return _thinking_of(tiered, fast), _thinking_of(tiered, strong)


def test_the_fast_tier_runs_with_thinking_off_and_the_strong_tier_does_not(tiered, monkeypatch):
    monkeypatch.setenv(EXTRA_BODY, '{"thinking": {"type": "enabled"}}')  # reaches neither tier
    fast, strong = _fast_and_strong_thinking(tiered(), tiered)
    assert (fast, strong) == (NO_THINKING, None)


def test_fast_thinking_true_leaves_the_fast_tier_with_thinking_on(tiered, monkeypatch):
    monkeypatch.delenv(EXTRA_BODY, raising=False)
    fast, strong = _fast_and_strong_thinking(tiered(fast_thinking=True), tiered)
    assert (fast, strong) == (None, None)


def test_an_unknown_tier_is_a_vision_error(tiered):
    with pytest.raises(VisionError, match="Unknown tier"):
        tiered().ask(b"", "q", "medium")


def test_close_ends_both_tiers_and_later_calls_fail(tiered):
    backend = tiered()
    for tier in ("fast", "strong"):
        backend.ask(b"", "q", tier)
    pids = list(tiered.records())
    assert len(pids) == 2 and all(pid_alive(p) for p in pids)
    backend.close()
    assert wait_until(lambda: not any(pid_alive(p) for p in pids))
    for tier in ("fast", "strong"):
        with pytest.raises(VisionError, match="closed"):
            backend.ask(b"", "q", tier)
    backend.close()  # twice is fine


def test_the_tiered_pool_refuses_bad_settings():
    with pytest.raises(VisionError):
        ClaudeCliTieredPool(command=[sys.executable, "-c", ""], size=0)
