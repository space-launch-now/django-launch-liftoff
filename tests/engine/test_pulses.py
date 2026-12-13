import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from launch_liftoff.engine.pulses import Event, Pulse, Sequencer, from_json, to_json
from tests.engine.builders import BASE, look, pulse, script


def test_event_survives_json_round_trip():
    original = Event(
        pulse=pulse(
            "speech",
            "words",
            {"text": "ab", "n": [1, 2.5, None, True], "nest": {"k": "v"}},
            frame_at=BASE + timedelta(seconds=3.25),
            arrived_at=BASE + timedelta(seconds=5),
        ),
        seq=7,
    )
    line = to_json(original)
    assert "\n" not in line
    again = from_json(line)
    assert again == original
    assert again.pulse.frame_at == original.pulse.frame_at
    assert again.pulse.value == original.pulse.value


def test_round_trip_keeps_utc_for_other_zone():
    plus2 = timezone(timedelta(hours=2))
    p = pulse(frame_at=datetime(2026, 12, 20, 16, 0, tzinfo=plus2))
    assert p.frame_at == BASE
    assert p.frame_at.utcoffset() == timedelta(0)
    assert from_json(to_json(Event(p, 1))) == Event(p, 1)


def test_naive_time_is_refused():
    naive = datetime(2026, 12, 20, 14, 0)
    with pytest.raises(ValueError, match="naive"):
        pulse(frame_at=naive)
    with pytest.raises(ValueError, match="naive"):
        pulse(arrived_at=naive)


def test_naive_time_in_json_is_refused():
    data = json.loads(to_json(Event(pulse(), 1)))
    data["frame_at"] = "2026-12-20T14:00:00"
    with pytest.raises(ValueError, match="naive"):
        from_json(json.dumps(data))


def test_value_must_be_json_safe():
    with pytest.raises(ValueError, match="JSON-safe"):
        pulse(value={"when": BASE})
    with pytest.raises(ValueError, match="JSON-safe"):
        pulse(value={"x": float("nan")})
    with pytest.raises(TypeError):
        Pulse("w", "k", [1], BASE, BASE)  # type: ignore[arg-type]


def test_pulse_keeps_its_own_copy_of_value():
    value = {"yes": True}
    p = pulse(value=value)
    value["yes"] = False
    assert p.value == {"yes": True}


def test_pulse_is_frozen():
    with pytest.raises(AttributeError):
        pulse().kind = "other"  # type: ignore[misc]


def test_seq_must_be_a_positive_int():
    for bad in (0, -1, True, 1.5, "1"):
        with pytest.raises(ValueError):
            Event(pulse(), bad)  # type: ignore[arg-type]


def test_bad_json_line_is_a_value_error():
    for bad in ("{}", "[]", "not json", '{"seq": 1}'):
        with pytest.raises(ValueError):
            from_json(bad)


def test_sequencer_counts_from_one():
    s = Sequencer()
    assert s.last == 0
    assert [s.next(), s.next(), s.next()] == [1, 2, 3]
    assert s.stamp(pulse()).seq == 4
    assert s.last == 4


def test_eight_threads_of_500_events_get_1_to_4000_once():
    sequencer = Sequencer()
    start = threading.Barrier(8)
    seen: list[list[int]] = [[] for _ in range(8)]

    def work(i: int) -> None:
        start.wait(timeout=5)
        for _ in range(500):
            seen[i].append(sequencer.stamp(pulse()).seq)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    flat = [n for part in seen for n in part]
    assert len(flat) == 4000
    assert sorted(flat) == list(range(1, 4001))
    for part in seen:
        assert part == sorted(part)


def test_builders():
    events = script((0, False), (1, True), pulse("clock", "tick", {"t": -5}))
    assert [e.seq for e in events] == [1, 2, 3]
    assert events[1].pulse == look(1, True)
    assert events[1].pulse.value == {"yes": True}
    assert events[1].pulse.frame_at == BASE + timedelta(seconds=1)
    assert script((0, True), first_seq=10)[0].seq == 10
    assert pulse().arrived_at == pulse().frame_at


def test_builder_events_round_trip():
    events = script((0, False), (1, True))
    assert [from_json(to_json(e)) for e in events] == events


def test_witness_and_kind_must_be_non_empty_str():
    for bad in (5, None, ["x"], ""):
        with pytest.raises(ValueError, match="witness"):
            Pulse(bad, "k", {}, BASE, BASE)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="kind"):
            Pulse("w", bad, {}, BASE, BASE)  # type: ignore[arg-type]


def test_value_is_stored_as_its_json_copy():
    p = pulse(value={1: 2, "t": (1, 2)})
    assert p.value == {"1": 2, "t": [1, 2]}
    assert from_json(to_json(Event(p, 1))).pulse == p


def test_script_refuses_first_seq_below_one():
    for bad in (0, -3):
        with pytest.raises(ValueError, match="first_seq"):
            script((0, True), first_seq=bad)


def test_pulse_and_event_are_not_hashable():
    with pytest.raises(TypeError):
        hash(pulse())
    with pytest.raises(TypeError):
        hash(Event(pulse(), 1))
