"""Tests of the event file and the offline replay (build plan U30).

Every event file here is hand-built from builders into ``tmp_path``; shape only. The trees are
small test trees: no rule of the design is tested, only the file, the writer and the replay.
No test waits on real time for more than a fraction of a second: a blocked file is a stream
that waits on a ``threading.Event``.
"""

from __future__ import annotations

import io
import logging
import threading

import pytest
from django.core.management import CommandError, call_command

from launch_liftoff.engine.actions import Call
from launch_liftoff.engine.eventlog import (
    EngineParts,
    EventLogError,
    EventWriter,
    no_calls,
    read_events,
    replay_calls,
)
from launch_liftoff.engine.modes import DEFAULT_ROWS
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import to_json
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from tests.engine.builders import pulse, script
from tests.engine.test_decider import two_looks_tree
from tests.helpers import at

WAIT_S = 5.0  # a limit for a thread to finish, never a sleep


def _engine_with(countdown_tree) -> EngineParts:
    trees = TreeRegistry()
    for row in DEFAULT_ROWS:
        if row.tree is not None:
            trees.register(row.tree, countdown_tree if row.tree == "countdown" else no_calls)
    return EngineParts(ModeTable(DEFAULT_ROWS, trees, start="COUNTDOWN"), trees, EngineParams())


def small_engine() -> EngineParts:
    """An engine with the two-looks test tree, for ``--engine``."""
    return _engine_with(two_looks_tree)


def wait_for(condition, limit_s=WAIT_S):
    """Poll a condition in short waits on an event, up to a limit; no real sleep."""
    pause = threading.Event()
    for _ in range(int(limit_s / 0.01)):
        if condition():
            return True
        pause.wait(0.01)
    return condition()


def run_live(events):
    parts = small_engine()
    decider = parts.decider()
    return [call for _, call in replay_calls(events, decider)]


ROWS = [(10, False), (11, True), (12, True), (13, False)]


def write_file(path, events, tail=""):
    path.write_text("".join(to_json(e) + "\n" for e in events) + tail, encoding="utf-8")
    return path


class Sink(io.StringIO):
    """A text file that keeps its text after the writer closes it."""

    kept = ""

    def close(self):
        self.kept = self.getvalue()
        super().close()


class BlockedFile(Sink):
    """A file whose write waits until released (a slow or hung disk)."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.entered = threading.Event()

    def write(self, text):
        self.entered.set()
        self.release.wait(WAIT_S)
        return super().write(text)


# -- Done when 1: a file replays to the live calls --------------------------------------------


def test_a_written_file_replays_to_the_calls_of_the_live_run(tmp_path):
    events = script(*ROWS)
    live_decider = small_engine().decider()
    live_calls = []
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        for event in events:  # the live loop: feed the decider, hand the event to the writer
            assert writer.put(event)
            live_calls.extend(a for a in live_decider.feed(event) if isinstance(a, Call))
    assert live_calls == [Call("liftoff", at(12), ("look",))]
    replayed = read_events(path)
    assert replayed.notes == ()
    assert [c for _, c in replay_calls(replayed.events, small_engine().decider())] == live_calls
    assert replayed.events == tuple(events)  # the round trip keeps every field


def test_replay_goes_in_seq_order_even_if_the_file_is_not(tmp_path):
    events = script(*ROWS)
    path = write_file(tmp_path / "events.jsonl", [events[3], events[1], events[0], events[2]])
    assert [e.seq for e in read_events(path).events] == [1, 2, 3, 4]
    assert [c for _, c in replay_calls(read_events(path).events, small_engine().decider())] == (
        run_live(events)
    )


# -- Done when 2: a blocked file never delays a pulse or a call --------------------------------


def test_a_blocked_file_does_not_delay_puts_or_calls():
    sink = BlockedFile()
    writer = EventWriter("unused", max_queue=4, batch_max=1, opener=lambda: sink).start()
    events = script(*ROWS, *[(20 + i, False) for i in range(16)])
    decider = small_engine().decider()
    calls = []

    def loop():  # the loop thread: put and feed, no wait allowed
        for event in events:
            writer.put(event)
            calls.extend(a for a in decider.feed(event) if isinstance(a, Call))

    thread = threading.Thread(target=loop)
    thread.start()
    thread.join(WAIT_S)
    try:
        assert not thread.is_alive(), "the loop thread waited on the blocked file"
        assert calls == [Call("liftoff", at(12), ("look",))]
        assert sink.entered.wait(WAIT_S)
        # 20 events; one held by the blocked write, at most 4 queued: the rest are dropped.
        assert 15 <= writer.dropped <= 16
    finally:
        sink.release.set()
    assert writer.close(WAIT_S)
    assert writer.lost == 0
    assert writer.written + writer.dropped == len(events)
    assert len(sink.kept.splitlines()) == writer.written


def test_close_gives_up_on_a_blocked_file_and_counts_the_queue_as_lost():
    sink = BlockedFile()
    writer = EventWriter("unused", batch_max=1, opener=lambda: sink).start()
    for event in script(*ROWS):
        writer.put(event)
    assert sink.entered.wait(WAIT_S)
    assert writer.close(timeout=0.05) is False
    assert writer.lost >= 1
    sink.release.set()


def test_put_after_close_is_dropped_and_counted(tmp_path):
    writer = EventWriter(tmp_path / "e.jsonl").start()
    assert writer.close()
    assert writer.put(script((1, True))[0]) is False
    assert writer.dropped == 1


def test_a_failed_write_is_counted_and_the_next_batch_opens_the_file_again():
    sinks = []

    def opener():
        if not sinks:
            sinks.append(None)
            raise OSError("disk gone")
        sink = Sink()
        sinks.append(sink)
        return sink

    first, second = script((1, True), (2, True))
    writer = EventWriter("unused", batch_max=1, opener=opener)
    writer.put(first)  # queued before the thread starts: it meets the failing opener
    writer.start()
    assert wait_for(lambda: writer.lost == 1)
    writer.put(second)
    assert writer.close(WAIT_S)
    assert writer.written == 1
    assert len(sinks[1].kept.splitlines()) == 1


def test_the_log_never_holds_a_pulse_value(caplog):
    secret = "a sentence a model wrote"
    event = script(pulse("text", "text", {"words": secret}))[0]
    sink = BlockedFile()
    caplog.set_level(logging.DEBUG)
    writer = EventWriter("unused", max_queue=1, batch_max=1, opener=lambda: sink).start()
    for _ in range(4):
        writer.put(event)  # the first is taken, the next one fills the queue, the rest drop
    sink.release.set()
    writer.close(WAIT_S)
    broken = EventWriter("unused", opener=_raising_opener).start()
    broken.put(event)
    broken.close(WAIT_S)
    assert writer.dropped >= 1 and broken.lost == 1
    assert secret not in caplog.text
    assert "dropped" in caplog.text and "write failed" in caplog.text


def _raising_opener():
    raise OSError(r"C:\private\path")


def test_an_existing_cut_line_is_ended_before_new_events_are_appended(tmp_path):
    first, second = script((1, True), (2, True))
    path = tmp_path / "e.jsonl"
    path.write_text(to_json(first) + "\n" + to_json(second)[:20], encoding="utf-8")  # a crash
    with EventWriter(path) as writer:
        writer.put(script((3, True), first_seq=3)[0])
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n") and "\n\n" not in text
    assert [e.seq for e in read_events(path, lenient=True).events] == [1, 3]


# -- Done when 3: a cut last line is skipped with a note ----------------------------------------


def test_a_cut_last_line_is_skipped_with_a_note(tmp_path):
    events = script(*ROWS)
    path = write_file(tmp_path / "e.jsonl", events[:3], tail=to_json(events[3])[:25])
    result = read_events(path)
    assert result.events == tuple(events[:3])
    assert len(result.notes) == 1 and "line 4" in result.notes[0]


def test_a_last_line_without_a_newline_that_is_whole_is_kept(tmp_path):
    events = script(*ROWS)
    path = write_file(tmp_path / "e.jsonl", events[:3], tail=to_json(events[3]))
    assert read_events(path).events == tuple(events)


def test_blank_lines_and_crlf_are_read(tmp_path):
    events = script((1, True), (2, True))
    path = tmp_path / "e.jsonl"
    path.write_bytes(("\r\n".join(to_json(e) for e in events) + "\r\n\r\n").encode())
    assert read_events(path).events == tuple(events)


def test_a_bad_middle_line_raises_with_its_number_and_not_its_text(tmp_path):
    events = script(*ROWS)
    path = tmp_path / "e.jsonl"
    path.write_text(
        to_json(events[0]) + "\nsecret words from a stream\n" + to_json(events[1]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EventLogError, match="line 2") as info:
        read_events(path)
    assert "secret" not in str(info.value)


def test_lenient_skips_a_bad_middle_line_with_a_note(tmp_path):
    events = script((1, True), (2, True))
    path = tmp_path / "e.jsonl"
    path.write_text(
        to_json(events[0]) + "\nnot json\n" + to_json(events[1]) + "\n", encoding="utf-8"
    )
    result = read_events(path, lenient=True)
    assert result.events == tuple(events) and "line 2" in result.notes[0]


def test_a_repeated_seq_raises(tmp_path):
    event = script((1, True))[0]
    path = write_file(tmp_path / "e.jsonl", [event, event])
    with pytest.raises(EventLogError, match="line 2.*seq 1"):
        read_events(path)


def test_a_missing_file_raises_the_log_error(tmp_path):
    with pytest.raises(EventLogError):
        read_events(tmp_path / "nope.jsonl")


# -- the command -------------------------------------------------------------------------------


def run_command(path, *args):
    out, err = io.StringIO(), io.StringIO()
    call_command(
        "liftoff_replay_events",
        str(path),
        "--engine",
        "tests.engine.test_eventlog:small_engine",
        *args,
        stdout=out,
        stderr=err,
    )
    return out.getvalue(), err.getvalue()


def test_the_command_prints_each_call_with_its_time(tmp_path):
    path = write_file(tmp_path / "e.jsonl", script(*ROWS))
    out, err = run_command(path)
    assert out.splitlines() == [
        f"{at(12).isoformat()} liftoff signals=look from_record=false seq=3"
    ]
    assert "4 events, 1 calls, mode LIFTOFF_CONFIRMED" in err


def test_the_command_notes_a_cut_last_line_and_still_replays(tmp_path):
    events = script(*ROWS)
    path = write_file(tmp_path / "e.jsonl", events[:3], tail=to_json(events[3])[:10])
    out, err = run_command(path)
    assert "liftoff" in out
    assert "note: line 4: cut last line" in err


def detail_engine() -> EngineParts:
    def tree(window, mode, params):
        return [Call("hold", window[-1].pulse.frame_at, ("clock",), {"why": "stopped"})]

    return _engine_with(tree)


def test_the_command_prints_detail_only_when_asked(tmp_path):
    path = write_file(tmp_path / "e.jsonl", script((1, True)))
    with_detail, plain = io.StringIO(), io.StringIO()
    for flags, out in ((("--detail",), with_detail), ((), plain)):
        call_command(
            "liftoff_replay_events",
            str(path),
            "--engine",
            "tests.engine.test_eventlog:detail_engine",
            *flags,
            stdout=out,
            stderr=io.StringIO(),
        )
    assert with_detail.getvalue().strip().endswith('detail={"why":"stopped"}')
    assert "detail=" not in plain.getvalue()


def test_the_default_engine_holds_the_real_trees(tmp_path):
    """The default engine is the runner's: a NET, a tick at NET - 30 s and two yes looks beside
    the NET give one liftoff call, with no note that the trees are missing."""
    net = {"net": at(0).isoformat(), "status": None, "open": True}
    events = script(
        pulse("record", "record.baseline", net, at(-31)),
        pulse("tick", "tick", {"second": 0}, at(-30)),
        (1, True),
        (2, True),
    )
    path = write_file(tmp_path / "e.jsonl", events)
    out, err = io.StringIO(), io.StringIO()
    call_command("liftoff_replay_events", str(path), stdout=out, stderr=err)
    assert out.getvalue().splitlines() == [
        f"{at(2).isoformat()} liftoff signals=look from_record=false seq=4"
    ]
    assert "no decision trees" not in err.getvalue()
    assert "mode LIFTOFF_CONFIRMED" in err.getvalue()


def test_the_command_refuses_a_bad_file_and_a_bad_engine(tmp_path):
    with pytest.raises(CommandError, match="cannot read"):
        call_command("liftoff_replay_events", str(tmp_path / "nope.jsonl"))
    path = write_file(tmp_path / "e.jsonl", script((1, True)))
    with pytest.raises(CommandError, match="Cannot import --engine"):
        call_command("liftoff_replay_events", str(path), "--engine", "no.such.module:f")


def broken_engine() -> EngineParts:
    def broken(window, mode, params):
        raise RuntimeError("words from a webcast")

    return _engine_with(broken)


def test_a_tree_error_text_is_not_printed(tmp_path):
    path = write_file(tmp_path / "e.jsonl", script((1, True)))
    with pytest.raises(CommandError) as info:
        call_command(
            "liftoff_replay_events",
            str(path),
            "--engine",
            "tests.engine.test_eventlog:broken_engine",
        )
    assert "RuntimeError" in str(info.value) and "webcast" not in str(info.value)
