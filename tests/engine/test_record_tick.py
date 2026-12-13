"""The launch record and the clock tick as pulses (build unit U8)."""

import ast
import inspect
from datetime import timedelta

import pytest

from launch_liftoff.engine.pulses import Pulse, Sequencer, from_json, to_json
from launch_liftoff.engine.statuses import GO_FOR_LAUNCH, HOLD, IN_FLIGHT
from launch_liftoff.engine.witnesses import record, tick
from launch_liftoff.engine.witnesses.record import RecordSampler
from launch_liftoff.engine.witnesses.tick import Ticker
from tests.helpers import NET, at, spec


def kinds(pulses):
    return [p.kind for p in pulses]


# --- RecordSampler -----------------------------------------------------------------------


def test_first_sample_gives_one_baseline_and_no_change_pulse():
    sampler = RecordSampler()
    out = sampler.sample(spec(status=GO_FOR_LAUNCH), at(-600))
    assert kinds(out) == ["record.baseline"]
    base = out[0]
    assert base.witness == "record"
    assert base.value == {"status": GO_FOR_LAUNCH, "net": NET.isoformat(), "open": True}
    assert base.frame_at == base.arrived_at == at(-600)


def test_baseline_appears_once():
    sampler = RecordSampler()
    sampler.sample(spec(status=GO_FOR_LAUNCH), at(-600))
    for sec in (-599, -598, -597):
        assert sampler.sample(spec(status=GO_FOR_LAUNCH), at(sec)) == []


def test_no_change_gives_no_pulse():
    sampler = RecordSampler()
    sampler.sample(spec(status=GO_FOR_LAUNCH), at(-60))
    assert sampler.sample(spec(status=GO_FOR_LAUNCH), at(-59)) == []


def test_go_to_hold_gives_one_status_pulse_marked_from_the_record():
    sampler = RecordSampler()
    sampler.sample(spec(status=GO_FOR_LAUNCH), at(-60))
    out = sampler.sample(spec(status=HOLD), at(-50))
    assert len(out) == 1
    pulse = out[0]
    assert (pulse.witness, pulse.kind) == ("record", "record.status")
    assert pulse.value == {"old": GO_FOR_LAUNCH, "new": HOLD, "from_record": True}
    assert pulse.frame_at == at(-50)
    # The same status again is not a new change.
    assert sampler.sample(spec(status=HOLD), at(-49)) == []


def test_status_given_by_abbreviation_is_not_a_change():
    sampler = RecordSampler()
    sampler.sample(spec(status="Go"), at(-60))
    assert sampler.sample(spec(status=GO_FOR_LAUNCH), at(-59)) == []


def test_status_from_none_and_to_none_is_a_change():
    sampler = RecordSampler()
    sampler.sample(spec(status=None), at(-60))
    out = sampler.sample(spec(status=GO_FOR_LAUNCH), at(-59))
    assert out[0].value == {"old": None, "new": GO_FOR_LAUNCH, "from_record": True}
    out = sampler.sample(spec(status=None), at(-58))
    assert out[0].value == {"old": GO_FOR_LAUNCH, "new": None, "from_record": True}


def test_net_moved_by_40_s_gives_one_net_pulse_with_both_values():
    sampler = RecordSampler()
    sampler.sample(spec(), at(-60))
    moved = NET + timedelta(seconds=40)
    out = sampler.sample(spec(net=moved), at(-50))
    assert len(out) == 1
    pulse = out[0]
    assert (pulse.witness, pulse.kind) == ("record", "record.net")
    assert pulse.value == {"old": NET.isoformat(), "new": moved.isoformat(), "delta_s": 40.0}
    assert sampler.sample(spec(net=moved), at(-49)) == []


def test_net_moved_earlier_has_a_negative_delta():
    sampler = RecordSampler()
    sampler.sample(spec(), at(-60))
    out = sampler.sample(spec(net=NET - timedelta(seconds=20)), at(-59))
    assert out[0].value["delta_s"] == -20.0


def test_open_flag_change_gives_one_open_pulse():
    sampler = RecordSampler()
    sampler.sample(spec(), at(-60))
    out = sampler.sample(spec(open=False), at(-59))
    assert [(p.witness, p.kind) for p in out] == [("record", "record.open")]
    assert out[0].value == {"old": True, "new": False}
    assert sampler.sample(spec(open=False), at(-58)) == []


def test_several_changes_in_one_sample_give_one_pulse_each_in_fixed_order():
    sampler = RecordSampler()
    sampler.sample(spec(status=GO_FOR_LAUNCH), at(-60))
    out = sampler.sample(
        spec(status=IN_FLIGHT, net=NET + timedelta(seconds=5), open=False), at(-59)
    )
    assert kinds(out) == ["record.status", "record.net", "record.open"]


def test_a_naive_clock_is_refused():
    with pytest.raises(ValueError):
        RecordSampler().sample(spec(), NET.replace(tzinfo=None))


def test_a_naive_clock_loses_no_change():
    sampler = RecordSampler()
    sampler.sample(spec(status=GO_FOR_LAUNCH), at(-60))
    with pytest.raises(ValueError):
        sampler.sample(spec(status=HOLD), at(-50).replace(tzinfo=None))
    out = sampler.sample(spec(status=HOLD), at(-49))
    assert kinds(out) == ["record.status"]
    assert out[0].value["old"] == GO_FOR_LAUNCH


def test_record_pulses_stamp_and_round_trip():
    sampler = RecordSampler()
    sequencer = Sequencer()
    pulses = sampler.sample(spec(status=GO_FOR_LAUNCH), at(-60))
    pulses += sampler.sample(spec(status=HOLD, net=NET + timedelta(seconds=40)), at(-50))
    for item in pulses:
        assert isinstance(item, Pulse)
        event = sequencer.stamp(item)
        assert from_json(to_json(event)) == event


# --- Ticker ------------------------------------------------------------------------------


def test_first_tick_gives_a_pulse_at_the_clock_given():
    now = at(-30.25)
    pulse = Ticker().tick(now)
    assert pulse is not None
    assert (pulse.witness, pulse.kind) == ("tick", "tick")
    assert pulse.frame_at == pulse.arrived_at == now
    assert pulse.value == {"second": int(now.timestamp())}


def test_one_tick_each_second_and_none_inside_the_same_second():
    ticker = Ticker()
    assert ticker.tick(at(0.0)) is not None
    assert ticker.tick(at(0.4)) is None
    assert ticker.tick(at(0.99)) is None
    assert ticker.tick(at(1.0)) is not None
    assert ticker.tick(at(1.5)) is None


def test_ticks_rise_by_the_clock_given():
    ticker = Ticker()
    clock = [at(s * 0.25) for s in range(20)]  # 5 s at four calls a second
    pulses = [p for p in (ticker.tick(now) for now in clock) if p is not None]
    seconds = [p.value["second"] for p in pulses]
    assert seconds == [int(NET.timestamp()) + i for i in range(5)]
    assert [p.frame_at for p in pulses] == [at(i) for i in range(5)]


def test_a_late_call_gives_one_tick_for_now_and_no_catch_up():
    ticker = Ticker()
    ticker.tick(at(0))
    pulse = ticker.tick(at(5.2))
    assert pulse is not None and pulse.value["second"] == int(NET.timestamp()) + 5
    assert ticker.tick(at(5.5)) is None


def test_a_clock_that_goes_back_gives_no_tick():
    ticker = Ticker()
    ticker.tick(at(10))
    assert ticker.tick(at(9)) is None
    assert ticker.tick(at(10.5)) is None
    assert ticker.tick(at(11)) is not None


def test_a_naive_clock_is_refused_by_the_ticker():
    with pytest.raises(ValueError):
        Ticker().tick(NET.replace(tzinfo=None))


def test_tick_pulses_stamp_and_round_trip():
    ticker = Ticker()
    sequencer = Sequencer()
    for sec in range(3):
        event = sequencer.stamp(ticker.tick(at(sec)))
        assert from_json(to_json(event)) == event


# --- No database handle, no thread -------------------------------------------------------


@pytest.mark.parametrize("module", [record, tick])
def test_modules_import_no_django_thread_or_clock(module):
    tree = ast.parse(inspect.getsource(module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"django", "threading", "time", "sqlite3"}
    assert "datetime.now" not in inspect.getsource(module)


def test_the_init_file_of_the_witnesses_package_is_empty():
    assert inspect.getsourcefile(record) is not None
    init = inspect.getsourcefile(record).replace("record.py", "__init__.py")
    with open(init, "rb") as handle:
        assert handle.read() == b""


# --- the Launch Library edit time (U33) ---------------------------------------------------


def test_the_edit_time_goes_into_the_baseline_status_and_net_pulses():
    sampler = RecordSampler()
    first = at(-100)
    baseline = sampler.sample(spec(status=GO_FOR_LAUNCH, ll_updated_at=first), at(-60))[0]
    assert baseline.value["ll_updated_at"] == first.isoformat()
    later = at(-50)
    moved = NET + timedelta(seconds=30)
    out = sampler.sample(spec(status=HOLD, net=moved, ll_updated_at=later), at(-49))
    assert kinds(out) == ["record.status", "record.net"]
    assert [p.value["ll_updated_at"] for p in out] == [later.isoformat()] * 2


def test_a_spec_without_an_edit_time_leaves_the_key_out():
    sampler = RecordSampler()
    assert "ll_updated_at" not in sampler.sample(spec(), at(-60))[0].value
    assert "ll_updated_at" not in sampler.sample(spec(status=HOLD), at(-59))[0].value
