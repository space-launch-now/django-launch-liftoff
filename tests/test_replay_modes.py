"""``liftoff_replay`` (build plan U31): a recording through the modes runner.

The recording is made inside each test from stub frames (a plain colour and a line of text; no
webcast frame). The backend is a stub that answers by call number, so no model is called. The
timeline: the recording starts at NET - 60 s and has a frame each second to NET + 60 s. The
``COUNTDOWN`` mode opens at NET - 30 s, so look number ``n`` is for the frame at NET - 30 s + n
(the replay waits for each look, so the numbers follow the frames). The stub says yes from look
31, which is the frame at NET + 1 s, so the second yes (and the liftoff call) is the frame at
NET + 2 s.
"""

import json
import logging
import re
import threading
import time
from datetime import timedelta
from io import StringIO

import pytest
from django.core.management import CommandError, call_command
from django.db import OperationalError, connection

from launch_liftoff.engine.eventlog import read_events, replay_calls
from launch_liftoff.engine.persist import WatchRow
from launch_liftoff.engine.runner import engine_parts
from launch_liftoff.management.commands.liftoff_replay import _Settle, _SimClock
from launch_liftoff.models import LiftoffCall, LiftoffDetection, LiftoffWitnessEvent
from launch_liftoff.sources.file import FileFrameSource, frame_filename
from launch_liftoff.testing import RecordedVision, stub_frame
from launch_liftoff.types import Notification, StreamRef
from tests.helpers import NET, at, detection, posted

pytestmark = pytest.mark.django_db

FIRST = -60  # seconds from NET of the first frame
LAST = 60
FIRST_YES_LOOK = 31  # look n is for the frame at NET - 30 s + n
LIFTOFF_AT = at(2)  # the second yes: look 32
YES = json.dumps({"climbing": True, "confidence": 0.9, "why": "stub"})
NO = json.dumps({"climbing": False, "confidence": 0.9, "why": "stub"})
BACKEND = "tests.test_replay_modes.stub_backend"
BACKEND_CLASS = "tests.test_replay_modes.StubBackend"

made: list[RecordedVision] = []  # the backends the command made, to count their calls


def replies(first_yes=FIRST_YES_LOOK, total=200):
    return [YES if n >= first_yes else NO for n in range(1, total + 1)]


def stub_backend(directory) -> RecordedVision:
    """A backend function: takes the recording path, returns the stub (the form of the old
    ``recorded_vision_from_directory``)."""
    backend = RecordedVision(replies(), tokens_in=1000, tokens_out=100)
    made.append(backend)
    return backend


class StubBackend(RecordedVision):
    """A backend class: the command makes it with no arguments (the form of ``ClaudeCliVision``)."""

    def __init__(self):
        super().__init__(replies(), tokens_in=1000, tokens_out=100)
        made.append(self)


@pytest.fixture(autouse=True)
def forget_backends():
    made.clear()


def make_recording(directory, first=FIRST, last=LAST):
    """Write a generated recording: a frame each second from NET + ``first`` to NET + ``last``."""
    directory.mkdir()
    for second in range(first, last + 1):
        frame = stub_frame(at(second), "climb" if second >= 0 else "pad")
        (directory / frame_filename(frame.taken_at)).write_bytes(frame.jpeg)
    return directory


@pytest.fixture
def recording(tmp_path):
    """A generated recording: a frame each second from NET - 60 s to NET + 60 s."""
    return make_recording(tmp_path / "recording")


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    """The replay must not sleep in real time (the settle wait uses a condition, not a sleep)."""

    def refuse(seconds):
        raise AssertionError(f"A replay slept {seconds} s in real time")

    monkeypatch.setattr(time, "sleep", refuse)


def run(directory, *extra, backend=BACKEND):
    out = StringIO()
    call_command(
        "liftoff_replay",
        str(directory),
        "--net",
        NET.isoformat(),
        "--backend",
        backend,
        "--allow-near-now",  # the made-up NET is real calendar time: keep the guard out of the way
        *extra,
        stdout=out,
    )
    return out.getvalue()


def field(text: str, name: str) -> str:
    value = re.search(rf"^{name}: (.*)$", text, re.M).group(1)
    # The outcome line of a liftoff or a scrub ends with its level, "liftoff (medium)".
    return re.sub(r" \((medium|high)\)$", "", value) if name == "outcome" else value


def call_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("call: ")]


# --- Done when: the liftoff call at the expected simulated time ---------------------------------


def test_modes_replay_gives_the_liftoff_call_at_the_simulated_time(recording):
    text = run(recording, "--truth", LIFTOFF_AT.isoformat())

    assert call_lines(text) == [
        f"call: liftoff at {LIFTOFF_AT.isoformat()} (+62.0 s in the recording) signals=look seq="
        + re.search(r"seq=(\d+)", call_lines(text)[0]).group(1)
    ]
    assert field(text, "outcome") == "liftoff"
    assert field(text, "event_seen_at") == LIFTOFF_AT.isoformat()
    assert field(text, "first_climb_error_s") == "0"
    assert "engine: modes (notifier: stub, nothing is sent; NOTIFY=log)" in text
    assert "rows rolled back" in text
    assert LiftoffDetection.objects.count() == 0


def test_modes_replay_counts_the_backend_calls_and_never_sleeps_in_real_time(recording):
    text = run(recording)  # time.sleep raises in this module (see no_real_sleep)

    (backend,) = made
    assert len(backend.calls) == 32  # one look for each frame from NET - 29 s to NET + 2 s
    assert field(text, "calls").startswith("32 ")
    assert field(text, "tokens_in") == "32000"
    assert field(text, "tokens_out") == "3200"
    assert "witnesses replayed: look, look_slow" in text


def test_a_backend_class_is_made_with_no_arguments(recording):
    text = run(recording, backend=BACKEND_CLASS)
    assert field(text, "outcome") == "liftoff"
    assert len(made) == 1


def test_notify_live_prints_the_notice_the_stub_notifier_gets(recording):
    text = run(recording, "--notify", "live")
    assert "notification: liftoff" in text
    assert "NOTIFY=live" in text
    assert "notifier: stub" in text


def test_notify_log_prints_no_notice(recording):
    assert "notification:" not in run(recording)


def test_a_recording_with_no_climb_gives_no_call(recording):
    text = run(recording, "--keep", backend="tests.test_replay_modes.never_yes")
    assert call_lines(text) == ["call: none"]
    assert field(text, "outcome") != "liftoff"


def never_yes(directory) -> RecordedVision:
    return RecordedVision([NO] * 400, tokens_in=1000, tokens_out=100)


# --- Done when: the delay holds the time of each look ------------------------------------------

LOOK_TIME_S = 2.5
wall = {"now": 0.0}  # the fake real-time clock of the replay (see slow_looks)


class SlowVision(RecordedVision):
    """A backend that takes ``LOOK_TIME_S`` of real time for each look, on a fake wall clock."""

    def ask(self, *args, **kwargs):
        wall["now"] += LOOK_TIME_S
        return super().ask(*args, **kwargs)


def slow_backend(directory) -> SlowVision:
    return SlowVision(replies(), tokens_in=1000, tokens_out=100)


@pytest.fixture
def slow_looks(monkeypatch):
    from launch_liftoff.management.commands import liftoff_replay as command

    wall["now"] = 0.0
    monkeypatch.setattr(command, "_wall", lambda: wall["now"])


def test_the_delay_holds_the_time_each_look_took(recording, tmp_path, slow_looks):
    events = tmp_path / "events.jsonl"
    text = run(
        recording,
        "--keep",
        "--events-out",
        str(events),
        backend="tests.test_replay_modes.slow_backend",
    )

    # the call is still at the same frame time: the decision does not change
    assert call_lines(text)[0].startswith(
        f"call: liftoff at {LIFTOFF_AT.isoformat()} (+62.0 s in the recording)"
    )
    assert field(text, "event_seen_at") == LIFTOFF_AT.isoformat()
    assert field(text, "delay_s") == f"{LOOK_TIME_S:.1f}"
    assert field(text, "detected_at") == (LIFTOFF_AT + timedelta(seconds=LOOK_TIME_S)).isoformat()
    looks = [e.pulse for e in read_events(events).events if e.pulse.kind == "look"]
    assert len(looks) == 32
    assert all((p.arrived_at - p.frame_at).total_seconds() == LOOK_TIME_S for p in looks)


def test_a_look_that_takes_no_time_keeps_the_frame_time(recording, tmp_path, slow_looks):
    # the plain stub does not move the fake wall clock
    events = tmp_path / "events.jsonl"
    text = run(recording, "--events-out", str(events))

    assert field(text, "delay_s") == "0.0"
    looks = [e.pulse for e in read_events(events).events if e.pulse.kind == "look"]
    assert all(p.arrived_at == p.frame_at for p in looks)


# --- Done when: the command closes what it built --------------------------------------------------

closed: list[object] = []


class ClosingBackend(RecordedVision):
    def __init__(self):
        super().__init__(replies(), tokens_in=1000, tokens_out=100)

    def close(self):
        closed.append(self)


def closing_function(directory) -> ClosingBackend:
    return ClosingBackend()


ready_backend = ClosingBackend()  # a ready object: the caller owns it


@pytest.fixture(autouse=True)
def forget_closed():
    closed.clear()


@pytest.mark.parametrize("name", ["ClosingBackend", "closing_function"])
def test_a_backend_the_command_built_is_closed_once_at_the_end(recording, name):
    run(recording, backend=f"tests.test_replay_modes.{name}")
    assert len(closed) == 1


@pytest.mark.parametrize("name", ["ClosingBackend", "closing_function"])
def test_a_backend_the_command_built_is_closed_once_after_an_error(recording, monkeypatch, name):
    from launch_liftoff.management.commands import liftoff_replay as command

    def fail(*args, **kwargs):
        raise RuntimeError("the run failed")

    monkeypatch.setattr(command, "run_modes_watch", fail)
    with pytest.raises(RuntimeError, match="the run failed"):
        run(recording, backend=f"tests.test_replay_modes.{name}")
    assert len(closed) == 1


def test_a_ready_backend_is_not_closed(recording):
    text = run(recording, backend="tests.test_replay_modes.ready_backend")
    assert field(text, "outcome") == "liftoff"
    assert closed == []


# --- Done when: no look-ahead -------------------------------------------------------------------


def test_no_frame_later_than_the_simulated_time_is_read(recording, tmp_path):
    events = tmp_path / "events.jsonl"
    run(recording, "--events-out", str(events))

    looks = [e.pulse for e in read_events(events).events if e.pulse.kind == "look"]
    assert looks, "the run made no look"
    # A look is pulsed with the clock of its answer (``arrived_at``) and the time of its newest
    # frame (``frame_at``). A frame from the future would show as frame_at after arrived_at.
    assert all(p.frame_at <= p.arrived_at for p in looks)
    # The recording runs to NET + 60 s; the run ended at the liftoff call and never read on.
    assert max(p.frame_at for p in looks) == LIFTOFF_AT
    assert len(looks) == 32


def test_the_simulated_clock_shows_a_frame_only_when_it_is_due():
    """A long sleep is taken one second at a time and each frame is shown at its own second."""
    frames = [stub_frame(at(s)) for s in range(0, 20)]
    clock = _SimClock(at(0), _Settle())
    stream = FileFrameSource(frames, clock).open(StreamRef("youtube", "u"))
    feed = stream.open_feed()
    clock.feeds.append(feed)
    feed.advance()  # the frame of second 0 is already past, as when a witness starts
    seen: list[tuple] = []
    feed.subscribe(lambda frame: seen.append((clock(), frame.taken_at)))

    clock.sleep(5.5)

    assert [(now - at(0)).total_seconds() for now, _ in seen] == [1, 2, 3, 4, 5]
    assert all(taken_at <= now for now, taken_at in seen)
    assert clock() == at(5.5)


# --- Done when: the event log ---------------------------------------------------------------------


def test_events_out_is_read_by_read_events_and_replays_to_the_same_calls(recording, tmp_path):
    events = tmp_path / "out" / "events.jsonl"  # the folder is made
    text = run(recording, "--events-out", str(events))

    assert "events: " in text and str(events) in text
    read = read_events(events)
    assert read.notes == ()
    assert [e.seq for e in read.events] == list(range(1, len(read.events) + 1))

    out, err = StringIO(), StringIO()
    call_command("liftoff_replay_events", str(events), stdout=out, stderr=err)
    replayed = out.getvalue().splitlines()
    assert len(replayed) == 1
    assert replayed[0].startswith(f"{LIFTOFF_AT.isoformat()} liftoff signals=look")
    # the same call, with the same seq, as the replay command printed
    seq = re.search(r"seq=(\d+)", call_lines(text)[0]).group(1)
    assert replayed[0].endswith(f"seq={seq}")


def test_without_events_out_no_file_is_left_behind(recording, tmp_path):
    before = set(tmp_path.rglob("*.jsonl"))
    run(recording)
    assert set(tmp_path.rglob("*.jsonl")) == before


def test_events_out_refuses_a_file_that_already_holds_events(recording, tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text("{}\n")
    with pytest.raises(CommandError, match="already holds events"):
        run(recording, "--events-out", str(events))


# --- Refusals ---------------------------------------------------------------------------


@pytest.mark.parametrize("option", ["--transcript", "--engine"])
def test_the_options_of_the_removed_rules_replay_are_gone(recording, tmp_path, option):
    with pytest.raises(CommandError, match="unrecognized arguments"):
        run(recording, option, str(tmp_path / "t.json"))


def test_modes_needs_a_backend_and_a_real_recording(recording, tmp_path):
    with pytest.raises(CommandError):
        call_command("liftoff_replay", str(recording), "--net", "2026-12-20")
    with pytest.raises(CommandError, match="Cannot import"):
        run(recording, backend="launch_liftoff.testing.nothing_here")
    with pytest.raises(CommandError, match="Not a directory"):
        run(tmp_path / "missing")


def test_the_claude_command_backend_is_named_not_started(recording):
    """The real-run backend resolves by name; the guard in conftest bars starting the command."""
    from launch_liftoff.backends.claude_cli import ClaudeCliVision
    from launch_liftoff.management.commands.liftoff_replay import _modes_backend

    with _modes_backend("launch_liftoff.backends.claude_cli.ClaudeCliVision", recording) as backend:
        assert isinstance(backend, ClaudeCliVision)


def test_the_replay_waits_for_any_look_witness_the_runner_builds_the_slow_one_too(monkeypatch):
    """The builder instruments each look witness, whatever its name or arguments (the slow look
    of HOLD is a LookWitness with ``slow=True``): the clock waits for its answer."""
    from functools import partial

    from launch_liftoff.engine.params import EngineParams
    from launch_liftoff.engine.runner import WitnessContext, Witnesses
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.engine.witnesses.look import LookWitness
    from launch_liftoff.management.commands import liftoff_replay as command
    from launch_liftoff.types import Deps

    frames = [stub_frame(at(s)) for s in range(0, 40)]
    settle = _Settle(timeout_s=10.0)
    clock = _SimClock(at(0), settle)
    feed = FileFrameSource(frames, clock).open(StreamRef("youtube", "u")).open_feed()
    backend = RecordedVision([YES] * 20)
    params = EngineParams()
    ctx = WitnessContext(
        stream=None,
        deps=Deps([], backend, clock),
        params=params,
        meter=SpendMeter({}, 100),
        clock=clock,
    )
    slow = partial(LookWitness, feed, backend, ctx.meter, params, now=clock, slow=True)
    monkeypatch.setattr(
        command, "default_witnesses", lambda c: Witnesses({"look_slow": slow}, feed)
    )

    built = command._replay_witnesses(settle, clock)(ctx)
    witness = built.factories["look_slow"]()
    pulses, stop = [], threading.Event()
    thread = threading.Thread(target=witness.run, args=(pulses.append, stop))
    thread.start()
    try:
        clock.sleep(1)  # waits until the witness listens, shows frame 1, waits for the look
        assert len(pulses) == 1 and pulses[0].value["slow"] is True
        assert pulses[0].frame_at == at(1)
        clock.sleep(5)  # the slow look is one in hold_look_every_s: fewer looks than seconds
        assert len(pulses) < 6
    finally:
        stop.set()
        thread.join(5)


# --- The stored event log is off in a replay (unit U32) -----------------------------------------


@pytest.mark.parametrize("extra", [(), ("--keep",)])
def test_a_replay_starts_no_stored_writer_and_leaves_no_event_or_call_row(
    recording, monkeypatch, caplog, extra
):
    def refuse(self):
        raise AssertionError("a replay must not start the stored event writer")

    monkeypatch.setattr(WatchRow, "event_writer", refuse)
    before = {t.name for t in threading.enumerate()}

    with caplog.at_level(logging.INFO):
        text = run(recording, *extra)

    assert field(text, "outcome") == "liftoff"
    assert LiftoffWitnessEvent.objects.count() == 0
    assert LiftoffCall.objects.count() == 0
    assert {t.name for t in threading.enumerate()} == before
    assert "stored event log" not in caplog.text and "call row" not in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# --- ``--notifier``: the replay sends real notices (Tasks#1957) ---------------------------------

received: list[Notification] = []  # what the named notifier got


@pytest.fixture(autouse=True)
def forget_notices():
    received.clear()


def make_notifier():
    """A factory with no arguments: the command calls it once."""
    return received.append


class ClassNotifier:
    """A class: the command makes it with no arguments, and closes it."""

    closed = False

    def __call__(self, notification):
        received.append(notification)

    def close(self):
        ClassNotifier.closed = True


def ready_notifier(notification):
    """A ready callable: it takes the notice, so the command does not call it with none."""
    received.append(notification)


def broken_notifier(notification):
    raise RuntimeError("the host said no")


NOTIFIER = "tests.test_replay_modes.make_notifier"


def test_a_named_notifier_gets_the_liftoff_notice_with_the_picture_the_lines_and_replay(recording):
    text = run(recording, "--notifier", NOTIFIER)  # --notify is the default, log: it acts as live

    (notice,) = received
    assert notice.kind == "liftoff" and notice.replay is True
    assert notice.sheet[:2] == b"\xff\xd8"
    assert notice.reasons == (
        "14:00:01 look yes 0.90: stub",
        "14:00:02 look yes 0.90: stub",
    )
    assert "engine: modes (notifier: tests.test_replay_modes.make_notifier, replay=True" in text
    assert "NOTIFY=live" in text
    assert field(text, "outcome") == "liftoff"
    assert "(sheet " in text and ", 2 reasons)" in text


def test_a_notifier_class_is_made_with_no_arguments_and_closed(recording):
    ClassNotifier.closed = False

    run(recording, "--notifier", "tests.test_replay_modes.ClassNotifier")

    assert [n.kind for n in received] == ["liftoff"]
    assert ClassNotifier.closed is True


def test_a_ready_callable_is_used_as_it_is(recording):
    run(recording, "--notifier", "tests.test_replay_modes.ready_notifier")

    assert [n.kind for n in received] == ["liftoff"]


def test_a_notifier_error_is_printed_and_the_replay_goes_on(recording):
    text = run(recording, "--keep", "--notifier", "tests.test_replay_modes.broken_notifier")

    assert "notifier error: RuntimeError: the host said no" in text
    assert field(text, "outcome") == "liftoff"
    row = LiftoffDetection.objects.get()
    assert row.notify_error == "RuntimeError: the host said no"
    assert row.notified_at is None


def test_a_kept_replay_row_is_marked_and_holds_the_picture_and_the_lines(recording):
    run(recording, "--keep", "--notifier", NOTIFIER)

    row = LiftoffDetection.objects.get()
    assert row.progress["extra"]["replay"] is True
    assert bytes(row.evidence_sheet) == received[0].sheet
    assert row.progress["extra"]["reasons"] == list(received[0].reasons)


def test_every_replay_notice_says_replay_with_the_stub_notifier_too(recording):
    text = run(recording, "--keep", "--notify", "live")

    assert "notification: liftoff" in text
    assert LiftoffDetection.objects.get().progress["extra"]["replay"] is True


def test_without_notifier_the_stub_is_still_used_and_nothing_is_sent(recording):
    text = run(recording)

    assert "notifier: stub" in text
    assert received == []


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("nodots", "--notifier must be a dotted path"),
        ("tests.test_replay_modes.nothing_here", "Cannot import --notifier"),
        ("tests.test_replay_modes.NOT_CALLABLE", "is not callable"),
        ("tests.test_replay_modes.returns_text", "not a callable"),
    ],
)
def test_a_bad_notifier_path_stops_the_command_with_a_clear_error(recording, path, message):
    with pytest.raises(CommandError, match=message):
        run(recording, "--notifier", path)


NOT_CALLABLE = "text"


def returns_text():
    return "text"


# --- A replay and the rest of the database (fix round 2) ---------------------------------------

probed: list[dict] = []


def probe_notifier(notice: Notification) -> None:
    """A ready notifier: records, while the replay runs, whether its row is committed. A second
    thread has its own connection, so it sees a row only when it is committed."""
    seen: list[bool] = []

    def other_connection():
        try:
            seen.append(LiftoffDetection.objects.filter(launch_key="replay").exists())
        except OperationalError:  # the open transaction of a replay without --keep blocks it
            seen.append(None)
        finally:
            connection.close()

    thread = threading.Thread(target=other_connection)
    thread.start()
    thread.join(10)
    probed.append({"in_atomic_block": connection.in_atomic_block, "seen": seen})


@pytest.fixture
def clear_probed():
    probed.clear()


@pytest.mark.django_db(transaction=True)  # real commits, so a second connection can see them
def test_a_kept_replay_commits_its_row_before_the_run_ends(recording, clear_probed):
    run(recording, "--keep", "--notifier", "tests.test_replay_modes.probe_notifier")

    assert probed == [{"in_atomic_block": False, "seen": [True]}]
    assert LiftoffDetection.objects.get().progress["extra"]["replay"] is True


@pytest.mark.django_db(transaction=True)
def test_a_replay_without_keep_runs_in_one_transaction_and_keeps_nothing(recording, clear_probed):
    run(recording, "--notifier", "tests.test_replay_modes.probe_notifier")

    assert [p["in_atomic_block"] for p in probed] == [True]
    assert probed[0]["seen"] != [True]  # a second connection never sees the uncommitted row
    assert LiftoffDetection.objects.count() == 0


def _replay_near(recording, net, *extra):
    call_command(
        "liftoff_replay",
        str(recording),
        "--net",
        net.isoformat(),
        "--backend",
        BACKEND,
        *extra,
        stdout=StringIO(),
    )


@pytest.mark.parametrize("hours", [-1.5, 1.5, 0])
def test_a_net_within_two_hours_of_now_is_refused(recording, hours):
    from datetime import UTC, datetime

    net = datetime.now(UTC) + timedelta(hours=hours)

    with pytest.raises(CommandError, match="--allow-near-now"):
        _replay_near(recording, net)

    assert LiftoffDetection.objects.count() == 0


@pytest.mark.parametrize("hours", [-3, 3])
def test_a_net_beyond_two_hours_is_not_refused_by_the_guard(recording, hours):
    from datetime import UTC, datetime

    net = datetime.now(UTC) + timedelta(hours=hours)

    # The recording is of another time, so the run ends at once; the guard did not stop it.
    try:
        _replay_near(recording, net)
    except CommandError as exc:
        assert "--allow-near-now" not in str(exc)


def test_allow_near_now_lets_a_net_near_now_through(recording):
    from datetime import UTC, datetime

    try:
        _replay_near(recording, datetime.now(UTC), "--allow-near-now")
    except CommandError as exc:
        assert "--allow-near-now" not in str(exc)


# --- Tasks#1917: the clock, text and wire witnesses run in a replay too -------------------------

NO_STREAM = "stream_live (a recording has no live stream)"
NO_AUDIO = "speech (a recording has no audio)"
NOT_IN_LOOK = f"{NO_STREAM}, clock, text, light, motion (--witnesses look), {NO_AUDIO}"


def slow_never_yes(directory) -> SlowVision:
    return SlowVision([NO] * 400, tokens_in=1000, tokens_out=100)


def pulses_of(events_file, witness):
    return [e.pulse for e in read_events(events_file).events if e.pulse.witness == witness]


def test_the_default_replay_runs_the_clock_and_the_wires_and_says_speech_is_left_out(
    recording, tmp_path
):
    events = tmp_path / "events.jsonl"

    text = run(
        recording,
        "--witnesses",
        "all",
        "--events-out",
        str(events),
        backend="tests.test_replay_modes.never_yes",
    )

    assert "witnesses replayed: look, look_slow, clock, text, light, motion" in text
    assert "(not stream_live (a recording has no live stream), speech (" in text
    for name in ("clock", "light", "motion"):
        assert pulses_of(events, name), f"the {name} witness did not run"
    assert not pulses_of(events, "speech")


def test_a_wire_that_starts_late_pulses_no_frame_the_decider_drops_as_late(tmp_path):
    """Tasks#2149: the wires start when COUNTDOWN opens, at NET - 30 s here. The file feed holds
    the whole recording, so they pulsed all of it at once and the decider dropped it as late."""
    events = tmp_path / "events.jsonl"

    run(
        make_recording(tmp_path / "recording", first=-300),
        "--witnesses",
        "all",
        "--events-out",
        str(events),
        backend="tests.test_replay_modes.never_yes",
    )

    decider = engine_parts().decider()
    list(replay_calls(read_events(events).events, decider))
    assert decider.dropped_count == 0
    for wire in ("light", "motion"):
        assert pulses_of(events, wire), f"the {wire} witness did not run"


def test_the_option_look_runs_the_look_witnesses_alone(recording, tmp_path):
    events = tmp_path / "events.jsonl"

    text = run(recording, "--events-out", str(events), backend="tests.test_replay_modes.never_yes")

    assert f"witnesses replayed: look, look_slow (not {NOT_IN_LOOK})" in text
    assert not any(pulses_of(events, name) for name in ("clock", "light", "motion"))


def test_a_clock_pulse_arrives_after_the_real_seconds_of_its_model_call(
    recording, tmp_path, slow_looks
):
    events = tmp_path / "events.jsonl"

    run(
        recording,
        "--witnesses",
        "all",
        "--events-out",
        str(events),
        backend="tests.test_replay_modes.slow_never_yes",
    )

    clock_pulses = pulses_of(events, "clock")
    assert clock_pulses
    assert all((p.arrived_at - p.frame_at).total_seconds() == LOOK_TIME_S for p in clock_pulses)


def test_a_replayed_clock_reads_each_clock_read_every_s_of_simulated_time(recording, tmp_path):
    from launch_liftoff.engine.params import EngineParams

    events = tmp_path / "events.jsonl"

    run(
        recording,
        "--witnesses",
        "all",
        "--events-out",
        str(events),
        backend="tests.test_replay_modes.never_yes",
    )

    gaps = {
        round((b.frame_at - a.frame_at).total_seconds())
        for a, b in zip(pulses_of(events, "clock"), pulses_of(events, "clock")[1:], strict=False)
    }
    assert gaps == {round(EngineParams().clock_read_every_s)}


def test_the_replay_waits_for_the_text_witness_and_stamps_its_pulses(monkeypatch):
    """The builder drives a text witness on the simulated clock: it reads each ``every_s`` of
    simulated time, the clock waits for each read, and a pulse arrives after the real seconds of
    its call."""
    from functools import partial

    from launch_liftoff.engine.params import EngineParams
    from launch_liftoff.engine.runner import WitnessContext, Witnesses
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.engine.witnesses.text import TextWitness
    from launch_liftoff.management.commands import liftoff_replay as command
    from launch_liftoff.management.commands.liftoff_replay import _Tally
    from launch_liftoff.types import Deps

    frames = [stub_frame(at(s)) for s in range(0, 40)]
    settle = _Settle(timeout_s=10.0)
    clock = _SimClock(at(0), settle)
    feed = FileFrameSource(frames, clock).open(StreamRef("youtube", "u")).open_feed()
    wall["now"] = 0.0
    monkeypatch.setattr(command, "_wall", lambda: wall["now"])
    backend = _Tally(SlowVision([NO] * 20))
    ctx = WitnessContext(
        stream=None,
        deps=Deps([], backend, clock),
        params=EngineParams(),
        meter=SpendMeter({}, 100),
        clock=clock,
    )
    text = partial(TextWitness, feed, backend, 5.0, clock=clock)
    monkeypatch.setattr(command, "default_witnesses", lambda c: Witnesses({"text": text}, feed))

    built = command._replay_witnesses(settle, clock, backend)(ctx)
    witness = built.factories["text"]()
    pulses, stop = [], threading.Event()
    thread = threading.Thread(target=witness.run, args=(pulses.append, stop))
    thread.start()
    try:
        clock.sleep(1)  # waits until the first read has ended
        assert [p.frame_at for p in pulses] == [at(0)]
        clock.sleep(11)  # 12 s in all: reads at 0, 5 and 10 s
        assert [p.frame_at for p in pulses] == [at(0), at(5), at(10)]
        assert all((p.arrived_at - p.frame_at).total_seconds() == LOOK_TIME_S for p in pulses)
    finally:
        stop.set()
        thread.join(5)
    assert not thread.is_alive()


class Quiet:
    """A detector that never fires."""

    def update(self, jpeg):
        return False


def _driven(monkeypatch, factories, feed, settle, clock):
    """The witnesses of ``factories`` as the replay builds them (driven on the simulated clock)."""
    from launch_liftoff.engine.params import EngineParams
    from launch_liftoff.engine.runner import WitnessContext, Witnesses
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.management.commands import liftoff_replay as command
    from launch_liftoff.types import Deps

    ctx = WitnessContext(
        stream=None,
        deps=Deps([], None, clock),
        params=EngineParams(),
        meter=SpendMeter({}, 100),
        clock=clock,
    )
    monkeypatch.setattr(command, "default_witnesses", lambda c: Witnesses(factories, feed))
    built = command._replay_witnesses(settle, clock, None, tuple(factories))(ctx)
    return {name: make() for name, make in built.factories.items()}


def _run_threads(witnesses, pulses):
    stop = threading.Event()
    threads = [
        threading.Thread(target=w.run, args=(pulses.append, stop)) for w in witnesses.values()
    ]
    for thread in threads:
        thread.start()
    return stop, threads


def test_the_wire_witnesses_poll_on_the_simulated_clock_and_the_replay_waits_for_them(
    monkeypatch,
):
    """Tasks#1917: a wire witness polls with ``stop.wait(0.2)`` on a real thread. Driven, it polls
    once for each simulated second and the clock waits for it, so after ``clock.sleep(10)`` its
    pulses are those of frames up to the 10th second, the same in each run. Undriven, the
    pulses depend on thread timing."""
    from launch_liftoff.engine.witnesses.wires import LightWitness, MotionWitness

    frames = [stub_frame(at(i * 0.2)) for i in range(0, 300)]  # 5 frames a second to 60 s
    settle = _Settle(timeout_s=10.0)
    clock = _SimClock(at(0), settle)
    feed = FileFrameSource(frames, clock).open(StreamRef("youtube", "u")).open_feed(5.0)
    witnesses = _driven(
        monkeypatch,
        {
            "light": lambda: LightWitness(feed, Quiet(), now=clock),
            "motion": lambda: MotionWitness(feed, Quiet(), now=clock),
        },
        feed,
        settle,
        clock,
    )
    pulses = []
    stop, threads = _run_threads(witnesses, pulses)
    try:
        clock.sleep(10)
        by_wire = {name: [p.frame_at for p in pulses if p.witness == name] for name in witnesses}
    finally:
        stop.set()
        for thread in threads:
            thread.join(5)
    assert not any(thread.is_alive() for thread in threads)
    for name in witnesses:
        seen = by_wire[name]
        assert len(seen) >= 9, f"{name} pulsed {len(seen)} times in 10 simulated seconds"
        assert max(seen) <= at(10)
        assert seen == sorted(seen)


def test_two_witnesses_due_at_the_same_simulated_time_wake_in_name_order(monkeypatch):
    """Tasks#1917: the clock wakes the witnesses due at one time one by one, by name, so the
    order of their backend calls is the same in each run. ``clock`` comes before ``text``."""
    from launch_liftoff.engine.prompts_text import text_frame_prompt
    from launch_liftoff.engine.witnesses.clock import ClockWitness
    from launch_liftoff.engine.witnesses.text import TextWitness

    frames = [stub_frame(at(s)) for s in range(0, 40)]
    settle = _Settle(timeout_s=10.0)
    clock = _SimClock(at(0), settle)
    feed = FileFrameSource(frames, clock).open(StreamRef("youtube", "u")).open_feed()
    backend = RecordedVision([NO] * 40)
    witnesses = _driven(
        monkeypatch,
        {
            "text": lambda: TextWitness(feed, backend, 5.0, clock=clock),
            "clock": lambda: ClockWitness(feed, backend, every_s=5.0, now=clock),
        },
        feed,
        settle,
        clock,
    )
    stop, threads = _run_threads(witnesses, [])
    try:
        clock.sleep(1)  # both made their first read (their order is a race: not tested)
        assert len(backend.calls) == 2
        clock.sleep(4)  # both are due at 5 s
    finally:
        stop.set()
        for thread in threads:
            thread.join(5)
    kinds = ["text" if c["prompt"] == text_frame_prompt() else "clock" for c in backend.calls]
    assert kinds[2:] == ["clock", "text"]


# --- ``--post``: one summary of the replay to the host poster -----------------------------------


def live_row():
    """The row of a live run with one liftoff call, at another time than the replay's."""
    return detection(calls=[("liftoff", 5)])


def test_post_posts_one_message_after_the_rows_are_rolled_back(recording, poster):
    row = live_row()

    text = run(recording, "--post", "--detection", str(row.pk), "--name", "Test Rocket")

    (report,) = posted
    assert (report.launch, report.attempt, report.detection_id) == ("Test Rocket", 1, row.pk)
    assert [(c.kind, c.at, c.signals) for c in report.calls] == [("liftoff", LIFTOFF_AT, ("look",))]
    assert (report.final_mode, report.end_reason) == ("LIFTOFF_CONFIRMED", "liftoff")
    assert report.events_read > 32 and report.events_dropped == 0
    message = report.message()
    assert f"link: /d/sln-liftoff-run?var-run={row.pk}" in message
    assert "- same: liftoff at 14:00:02 (replay minus live: -3.0 s)" in message
    assert "stub" not in message  # no word of a model reply
    assert message in text
    assert text.splitlines()[-1] == "posted"
    assert "rows rolled back" in text
    assert LiftoffDetection.objects.count() == 1  # the live row alone


@pytest.mark.parametrize(
    ("witnesses", "skipped"),
    [
        ("look", NOT_IN_LOOK),
        ("all", f"{NO_STREAM}, {NO_AUDIO}"),
    ],
)
def test_the_summary_names_the_witnesses_a_frame_replay_did_not_run(
    recording, poster, witnesses, skipped
):
    text = run(recording, "--post", "--witnesses", witnesses)

    (report,) = posted
    lines = report.message(clean=lambda outside: f"<{outside}>").splitlines()
    start = lines.index("Run")
    assert f"not replayed: {skipped}" in lines[start : lines.index("", start)]  # as it is
    assert f"(not {skipped})" in text


def test_without_the_wires_extra_the_replay_names_light_and_motion_as_not_run(
    recording, poster, monkeypatch
):
    from launch_liftoff.engine import runner
    from launch_liftoff.management.commands import liftoff_replay as command

    for module in (runner, command):
        monkeypatch.setattr(module, "wires_installed", lambda: False)
    skipped = f"{NO_STREAM}, light, motion (the wires extra is not installed), {NO_AUDIO}"

    text = run(recording, "--post", "--witnesses", "all")

    assert f"witnesses replayed: look, look_slow, clock, text (not {skipped})" in text
    (report,) = posted
    assert f"not replayed: {skipped}" in report.message().splitlines()


def test_the_replay_knows_each_witness_a_live_watch_can_run():
    """A witness that ``default_witnesses`` can build and the command does not know would be left
    out of the replay summary in silence."""
    from types import SimpleNamespace

    from launch_liftoff.engine.params import EngineParams
    from launch_liftoff.engine.runner import WitnessContext, default_witnesses
    from launch_liftoff.engine.spend import SpendMeter
    from launch_liftoff.management.commands import liftoff_replay as command
    from launch_liftoff.types import Deps

    frames = [stub_frame(at(s)) for s in range(0, 3)]
    stream = FileFrameSource(frames, lambda: at(3)).open(StreamRef("youtube", "u"))
    everything = SimpleNamespace(  # a stream with a live check, a frame feed and audio
        live_check=stream.live_check, open_feed=stream.open_feed, audio=object()
    )
    ctx = WitnessContext(
        everything,
        Deps([], object(), lambda: at(3), transcriber=object()),
        EngineParams(),
        SpendMeter({}, 1),
        lambda: at(3),
    )

    assert set(default_witnesses(ctx).factories) == set(command.LIVE_WITNESSES)


def test_post_takes_the_live_calls_from_a_file_and_no_row_by_the_replay_key(
    recording, poster, tmp_path
):
    live_row()  # the replay below has the same key: it must not be taken
    events = tmp_path / "live.jsonl"
    run(recording, "--events-out", str(events))

    run(recording, "--post", "--key", "test-rocket", "--live", str(events))

    (report,) = posted
    assert (report.detection_id, report.attempt, report.launch) == (None, None, "Replay")
    assert report.live_calls == report.calls


def test_a_bad_live_file_stops_post_before_the_replay_runs(recording, poster, tmp_path):
    with pytest.raises(CommandError, match="--live: cannot read"):
        run(recording, "--post", "--live", str(tmp_path / "none.jsonl"))
    assert made == [] and posted == []


def test_without_post_the_replay_prints_no_summary_and_posts_nothing(recording, poster, slow_looks):
    plain = run(recording)

    assert run(recording, "--detection", "1", "--live", "none.jsonl") == plain
    assert "Replay summary" not in plain
    assert posted == []
