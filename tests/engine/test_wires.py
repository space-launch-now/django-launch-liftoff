"""The light and motion witnesses (build unit U22).

Every picture is made here in code: a flat textured scene, a bright patch that grows, a bar of
texture that moves up, a hard cut to another scene. No recorded frame is in the repository, no
model call, no network, no sleep. Time is the frame time; the tests pass a fake ``now``.

The picture tests need ``numpy`` and ``opencv-python-headless`` (the ``wires`` extra, also in the
dev group). Without them those tests skip, and each skip names the reason; the tests of the
named numbers, the hold, the re-arm and the import run either way. On CI (``CI`` is set) a missing
extra is a failure, not a skip.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from launch_liftoff.engine.decider import Decider
from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.engine.modes import COUNTDOWN, DEFAULT_ROWS
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.pulses import Sequencer
from launch_liftoff.engine.registry import WitnessRegistry
from launch_liftoff.engine.table import ModeTable, TreeRegistry
from launch_liftoff.engine.trees.countdown import (
    KEEP_LATEST_KINDS,
    TREE_NAME,
    countdown_tree,
)
from launch_liftoff.engine.witnesses import wires
from launch_liftoff.engine.witnesses.wires import (
    HOLD_S,
    LIGHT_NAME,
    MOTION_NAME,
    LightDetector,
    LightWitness,
    MotionDetector,
    MotionWitness,
    WiresUnavailableError,
    light_factory,
    motion_factory,
)
from launch_liftoff.types import Frame
from tests.helpers import at

try:
    import cv2
    import numpy as np
except ImportError:  # the extra is not installed
    cv2 = np = None

HAVE_WIRES = cv2 is not None
needs_wires = pytest.mark.skipif(
    not HAVE_WIRES, reason="numpy and opencv-python-headless are not installed (extra: wires)"
)
STEP = 1 / wires.FPS  # seconds between two frames
SRC = Path(__file__).resolve().parents[2] / "src"


def test_the_extra_is_installed_on_ci():
    if os.environ.get("CI"):
        assert HAVE_WIRES, "CI must install the wires extra, or its tests would skip"


# --- the named numbers: each one equals the frozen number of Tasks#1864 -------------------


def test_the_thresholds_are_the_frozen_numbers():
    assert wires.FPS == 5
    assert wires.CUT_DIFF == 12.0
    assert wires.CUT_NCC == 0.6
    assert wires.CUT_HOLDOFF_FRAMES == 15  # 3.0 s
    assert wires.BASE_WINDOW_FRAMES == 150  # 30 s
    assert wires.BASE_GAP_FRAMES == 5  # 1.0 s
    assert wires.BASE_MIN_FRAMES == 25  # 5.0 s
    assert wires.LIGHT_BRIGHT_GREY == 200
    assert wires.LIGHT_JUMP_SHARE == 0.006
    assert wires.LIGHT_JUMP_REL == 0.25
    assert wires.LIGHT_JUMP_MEAN == 40.0
    assert wires.LIGHT_SUSTAIN_FRAMES == 5  # 1.0 s
    assert wires.MOTION_UP_SHARE == 0.02
    assert wires.MOTION_VY_MEDIAN == -0.5
    assert wires.MOTION_SUSTAIN_FRAMES == 6  # 1.2 s
    assert wires.REARM_FRAMES == 15  # 3.0 s
    assert HOLD_S == 3.0  # guess G15


# --- the import and the missing extra ---------------------------------------------------------


def test_the_module_imports_without_numpy_and_opencv():
    code = (
        "import sys; sys.modules['numpy'] = None; sys.modules['cv2'] = None\n"
        "import launch_liftoff.engine.witnesses.wires as w\n"
        "try:\n"
        "    w.LightDetector()\n"
        "except w.WiresUnavailableError as exc:\n"
        "    assert 'wires' in str(exc)\n"
        "else:\n"
        "    raise SystemExit('no error')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr


def test_a_factory_without_the_extra_raises_when_it_builds(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(WiresUnavailableError):
        light_factory(FrameFeed())()
    with pytest.raises(WiresUnavailableError):
        motion_factory(FrameFeed())()


# --- the hold, the pulse rate and the re-arm on a simulated clock -------------------------------


class Scripted:
    """A detector that fires on the frames named by index; no picture is read."""

    def __init__(self, fire_on):
        self._fire_on = set(fire_on)
        self._n = -1

    def update(self, jpeg):
        self._n += 1
        return self._n in self._fire_on


def push(feed, index):
    feed.push(Frame(b"", at(index * STEP)))


def run_frames(witness, feed, count):
    """Push ``count`` frames at 5 a second, run a step after each. Return the pulses."""
    out = []
    for i in range(count):
        push(feed, i)
        pulse = witness.step()
        if pulse is not None:
            out.append(pulse)
    return out


def on_states(pulses):
    return [(round((p.frame_at - at(0)).total_seconds(), 1), p.value["on"]) for p in pulses]


def test_a_wire_pulses_each_second_and_holds_on_for_three_seconds():
    feed = FrameFeed()
    witness = LightWitness(feed, Scripted({22}), now=lambda: at(1000))  # fires at 4.4 s
    pulses = run_frames(witness, feed, 60)  # 12 s
    # a pulse each second, and one at once on the firing frame (4.4 s); the cadence counts from it
    assert [t for t, _ in on_states(pulses)] == [*range(5), *(x + 0.4 for x in range(4, 12))]
    assert all(p.witness == p.kind == LIGHT_NAME for p in pulses)
    assert [t for t, on in on_states(pulses) if on] == [4.4, 5.4, 6.4]  # 4.4 s + 3.0 s = 7.4 s
    assert {p.arrived_at for p in pulses} == {at(1000)}


def test_a_new_fire_extends_the_hold():
    feed = FrameFeed()
    witness = MotionWitness(feed, Scripted({10, 30}), now=lambda: at(1000))  # 2.0 s and 6.0 s
    states = dict(on_states(run_frames(witness, feed, 60)))
    assert [s for s in range(12) if states[float(s)]] == [2, 3, 4, 6, 7, 8]
    assert all(p.witness == MOTION_NAME for p in run_frames(witness, feed, 0))


def test_the_hold_is_a_number_of_the_witness():
    feed = FrameFeed()
    witness = LightWitness(feed, Scripted({0}), hold_s=1.0, now=lambda: at(0))
    states = dict(on_states(run_frames(witness, feed, 15)))
    assert [s for s in range(3) if states[float(s)]] == [0]


def test_a_step_with_no_new_frame_gives_no_pulse_and_no_frame_is_read_twice():
    feed = FrameFeed()
    detector = Scripted({})
    witness = LightWitness(feed, detector, now=lambda: at(0))
    assert witness.step() is None
    push(feed, 0)
    assert witness.step() is not None
    assert witness.step() is None
    assert detector._n == 0


def test_a_late_step_reads_every_frame_it_missed_in_order():
    feed = FrameFeed()
    seen = []

    class Recorder:
        def update(self, jpeg):
            seen.append(len(seen))
            return False

    witness = LightWitness(feed, Recorder(), now=lambda: at(0))
    for i in range(12):
        push(feed, i)
    # ``step`` gives the newest pulse due: pulses fall due at frames 0, 5 and 10 (1.0 s apart)
    assert witness.step().frame_at == at(10 * STEP)
    assert seen == list(range(12))


def test_a_wire_re_arms_after_three_seconds_with_the_condition_off():
    """Frame time, 5 frames a second: the condition off for 14 frames is not enough, 15 is."""
    edge = wires._Edge(sustain=5)
    fires = []

    def play(count, condition):
        for _ in range(count):
            fires.append(round(len(played) * STEP, 1) if edge.step(condition, False) else None)
            played.append(condition)

    played = []
    play(8, True)  # fires on the 5th frame, once
    play(14, False)  # 2.8 s off: still not armed
    play(8, True)  # no second fire
    play(15, False)  # 3.0 s off: armed
    play(8, True)  # fires again
    assert [f for f in fires if f is not None] == [0.8, 0.8 + (8 + 14 + 8 + 15) * STEP]


def test_a_cut_holds_a_wire_off_and_resets_the_run():
    edge = wires._Edge(sustain=3)
    assert [edge.step(True, False) for _ in range(2)] == [False, False]
    assert edge.step(True, True) is False  # blocked: the run starts again
    assert [edge.step(True, False) for _ in range(3)] == [False, False, True]


# --- pictures made in code -----------------------------------------------------------------


def texture(seed, lo, hi, block=16, h=360, w=640):
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (h // block, w // block), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(picture):
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return data.tobytes()


def scene():
    """A steady dark scene: nothing bright, nothing moves."""
    return texture(1, 30, 90)


def with_patch(picture, k):
    """The scene with a bright square that grows 10 px each frame (frame ``k`` of the event)."""
    out = picture.copy()
    half = (60 + 10 * k) // 2
    out[180 - half : 180 + half, 320 - half : 320 + half] = 255
    return out


def with_bar(picture, k):
    """The scene with a window of texture that rises 4 px each frame (1 px at 160x90)."""
    out = picture.copy()
    pattern = texture(7, 20, 160, block=12, h=240, w=120)
    out[60:300, 260:380] = np.roll(pattern, -4 * k, axis=0)
    return out


def play(witness, feed, pictures, first=0):
    """Push each picture as the next frame, step after each. Return the pulses."""
    out = []
    for i, picture in enumerate(pictures, start=first):
        feed.push(Frame(jpeg(picture), at(i * STEP)))
        pulse = witness.step()
        if pulse is not None:
            out.append(pulse)
    return out


def first_on(pulses):
    return next((t for t, on in on_states(pulses) if on), None)


@needs_wires
def test_a_bright_patch_that_grows_turns_light_on_and_not_motion():
    base = scene()
    pictures = [base] * 40 + [with_patch(base, k) for k in range(30)]
    feed, feed2 = FrameFeed(), FrameFeed()
    light = play(LightWitness(feed, now=lambda: at(0)), feed, pictures)
    motion = play(MotionWitness(feed2, now=lambda: at(0)), feed2, pictures)
    start = 40 * STEP  # 8.0 s
    assert first_on(light) is not None
    assert start <= first_on(light) <= start + 3.0
    assert not any(on for t, on in on_states(light) if t < start)
    assert first_on(motion) is None


@needs_wires
def test_a_bar_that_moves_up_turns_motion_on_and_not_light():
    base = scene()
    pictures = [base] * 15 + [with_bar(base, k) for k in range(30)]
    feed, feed2 = FrameFeed(), FrameFeed()
    motion = play(MotionWitness(feed, now=lambda: at(0)), feed, pictures)
    light = play(LightWitness(feed2, now=lambda: at(0)), feed2, pictures)
    start = 15 * STEP  # 3.0 s
    assert first_on(motion) is not None
    assert start <= first_on(motion) <= start + 3.0
    assert not any(on for t, on in on_states(motion) if t < start)
    assert first_on(light) is None


@needs_wires
def test_a_bar_that_moves_down_gives_no_motion():
    base = scene()
    pictures = [base] * 15 + [with_bar(base, -k) for k in range(30)]
    feed = FrameFeed()
    assert first_on(play(MotionWitness(feed, now=lambda: at(0)), feed, pictures)) is None


@needs_wires
def test_a_hard_cut_to_a_bright_scene_gives_no_light_pulse():
    other = texture(2, 150, 230)  # another picture, much brighter, nothing in common
    pictures = [scene()] * 40 + [other] * 35  # the cut is at frame 40 (8.0 s)
    detector = LightDetector()
    flags = [detector._pictures.is_cut(detector._pictures.grey(jpeg(p))) for p in pictures]
    assert [i for i, cut in enumerate(flags) if cut] == [40]
    feed = FrameFeed()
    light = play(LightWitness(feed, now=lambda: at(0)), feed, pictures)
    assert first_on(light) is None


@needs_wires
def test_the_same_jump_without_a_cut_gives_light():
    """The control: a uniform brightening keeps the structure, so it is no cut and light fires."""
    base = scene()
    brighter = np.clip(base.astype(int) + 90, 0, 255).astype(np.uint8)
    pictures = [base] * 40 + [brighter] * 15
    detector = LightDetector()
    assert not any(detector._pictures.is_cut(detector._pictures.grey(jpeg(p))) for p in pictures)
    feed = FrameFeed()
    light = play(LightWitness(feed, now=lambda: at(0)), feed, pictures)
    assert first_on(light) is not None


@needs_wires
def test_a_cut_holds_motion_off_for_three_seconds():
    base, other = scene(), texture(2, 150, 230)
    pictures = [base] * 20 + [with_bar(other, k) for k in range(30)]  # the cut is at 4.0 s
    feed = FrameFeed()
    motion = play(MotionWitness(feed, now=lambda: at(0)), feed, pictures)
    cut = 20 * STEP
    assert not any(on for t, on in on_states(motion) if t < cut + 3.0)
    assert first_on(motion) is not None  # the bar does turn motion on once the hold-off ends


@needs_wires
def test_a_frame_that_is_not_a_picture_is_skipped():
    for cls in (LightDetector, MotionDetector):
        assert cls().update(b"not a jpeg") is False


@needs_wires
def test_the_wires_run_on_a_thread_and_stop():
    feed = FrameFeed()
    base = scene()
    for i in range(10):
        feed.push(Frame(jpeg(with_bar(base, i)), at(i * STEP)))
    witness = MotionWitness(feed, now=lambda: at(0))
    got, stop = [], threading.Event()
    thread = threading.Thread(target=witness.run, args=(got.append, stop), daemon=True)
    thread.start()
    thread.join(0.4)  # waits on a thread that polls each 0.2 s; stop ends it
    stop.set()
    thread.join(5.0)
    assert not thread.is_alive()
    assert got and got[0].witness == MOTION_NAME


# --- the registry, the table and the real decider --------------------------------------------


def test_the_factories_register_under_the_names_the_table_lists():
    countdown_row = next(row for row in DEFAULT_ROWS if row.name == COUNTDOWN)
    assert LIGHT_NAME in countdown_row.witnesses
    assert MOTION_NAME in countdown_row.witnesses
    registry = WitnessRegistry()
    feed = FrameFeed()
    registry.register(LIGHT_NAME, light_factory(feed, now=lambda: at(0)))
    registry.register(MOTION_NAME, motion_factory(feed, now=lambda: at(0)))
    if HAVE_WIRES:
        assert isinstance(registry.get(LIGHT_NAME)(), LightWitness)
        assert isinstance(registry.get(MOTION_NAME)(), MotionWitness)


class SpyTree:
    """The real ``COUNTDOWN`` tree, and a note of each window it is given."""

    def __init__(self):
        self.windows = []

    def __call__(self, window, mode, params):
        self.windows.append(window)
        return countdown_tree(window, mode, params)


def make_decider(spy):
    trees = TreeRegistry()
    trees.register(TREE_NAME, spy)
    trees.register("pre_launch", lambda window, mode, params: [])
    trees.register("hold", lambda window, mode, params: [])
    table = ModeTable(DEFAULT_ROWS, trees, start=COUNTDOWN)
    return Decider(table, trees, EngineParams(), keep_latest=KEEP_LATEST_KINDS)


def wire_pulses(light_fires, motion_fires, frames):
    """The pulses of both witnesses over ``frames`` frames, with scripted detectors."""
    out = []
    for cls, fires in ((LightWitness, light_fires), (MotionWitness, motion_fires)):
        feed = FrameFeed()
        witness = cls(feed, Scripted(fires), now=lambda: at(0))
        out.extend(run_frames(witness, feed, frames))
    return sorted(out, key=lambda p: p.frame_at)


def test_the_countdown_tree_is_given_the_wire_pulses_through_the_real_decider():
    spy = SpyTree()
    decider = make_decider(spy)
    sequencer = Sequencer()
    pulses = wire_pulses({30}, {45}, 60)  # 6.0 s and 9.0 s; the pulses run 0 to 11 s
    for pulse in pulses:
        decider.feed(sequencer.stamp(pulse))
    window = spy.windows[-1]
    seen = {(e.pulse.witness, e.pulse.kind, e.pulse.value["on"]) for e in window}
    assert (LIGHT_NAME, LIGHT_NAME, True) in seen
    assert (MOTION_NAME, MOTION_NAME, True) in seen
    assert (LIGHT_NAME, LIGHT_NAME, False) in seen
    assert decider.dropped_count == 0
    assert decider.mode == COUNTDOWN


def test_wire_pulses_alone_make_no_liftoff_call():
    """P4: the light and motion wires take no part in the call."""
    decider = make_decider(SpyTree())
    sequencer = Sequencer()
    for pulse in wire_pulses(set(range(0, 60, 6)), set(range(0, 60, 6)), 60):
        assert decider.feed(sequencer.stamp(pulse)) == []
    assert decider.calls == ()
    assert decider.mode == COUNTDOWN
