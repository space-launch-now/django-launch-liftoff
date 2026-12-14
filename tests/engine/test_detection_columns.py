"""The columns and the JSON of a detection row (Tasks#1968).

``calls`` holds the model calls of the watch, a new row keeps only the ``progress`` keys that are
read, and a row written before the change (with the keys of the removed rules engine) still
resumes and ends. The real runner and table; the vision backend is a script, so no model call.
"""

from __future__ import annotations

import pytest

from launch_liftoff.engine import hook
from launch_liftoff.engine.runner import MODEL_CALLS_KEY
from launch_liftoff.models import LiftoffDetection
from tests.engine.test_runner_call_cap import CallingHarness, capped
from tests.engine.test_runner_evidence import liftoff_launch

pytestmark = pytest.mark.django_db

# What a modes row got from the removed rules engine, and nothing reads.
OLD_TOP_KEYS = (
    "mode",
    "tiles",
    "clock_reads",
    "clock_first_seen_at",
    "clock_last_seen_at",
    "scrub_cards",
    "hold_cards",
    "scrub_calls",
    "liftoff_calls",
    "hold",
    "hold_closed_at",
    "recycles",
    "candidate",
    "scrub_suspected",
)
# What the module and the host read at the top of ``progress`` and in ``progress.extra``.
READ_TOP_KEYS = {"signals", "extra"}


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


# --- calls -------------------------------------------------------------------------------------


@pytest.mark.parametrize("replay", [False, True], ids=["live", "kept replay"])
def test_calls_holds_the_model_calls_after_a_checkpoint(live, replay):
    harness = CallingHarness(-60, stop_after=45)

    result = harness.run(params=capped(1000), replay=replay)

    assert result.stopped  # the row is still watching: the last write was a checkpoint
    row = harness.row()
    assert row.state == LiftoffDetection.State.WATCHING
    assert harness.vision.asks > 0
    assert row.calls == harness.vision.asks
    assert row.progress["extra"]["engine"][MODEL_CALLS_KEY] == row.calls


@pytest.mark.parametrize("replay", [False, True], ids=["live", "kept replay"])
def test_calls_holds_the_model_calls_after_the_end(live, replay):
    harness = CallingHarness(-60, stop_after=200)

    result = harness.run(params=capped(5), replay=replay)

    assert result.outcome == "budget"
    row = harness.row()
    assert row.state == LiftoffDetection.State.DONE
    assert row.calls == harness.vision.asks == 5
    assert row.progress["extra"]["engine"][MODEL_CALLS_KEY] == 5


def test_calls_after_a_restart_is_the_total_of_both_runs(live):
    def stop_at_three(h):
        if h.vision.asks >= 3:
            h.stop.set()

    first = CallingHarness(-60, on_sleep=stop_at_three)
    first.run(params=capped(5))
    assert first.row().calls == 3
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = CallingHarness(-27, stop_after=200)
    second.run(params=capped(5))

    assert second.vision.asks == 2
    assert second.row().calls == 5


def test_a_checkpoint_does_not_write_calls_to_a_row_that_another_process_ended(live):
    harness = CallingHarness(-60, stop_after=45)

    def end_it(h):
        LiftoffDetection.objects.update(state=LiftoffDetection.State.DONE, calls=77)

    harness.on_sleep = end_it
    harness.run(params=capped(1000))

    assert harness.row().calls == 77  # the conditional update left the ended row alone


# --- progress keys -----------------------------------------------------------------------------


def test_a_new_modes_row_has_none_of_the_dropped_keys_and_keeps_the_read_ones(live):
    launch = liftoff_launch()

    launch.run()

    progress = launch.row().progress
    assert set(progress) == READ_TOP_KEYS
    assert progress["signals"] == ["look"]  # the notifier reads it
    extra = progress["extra"]
    for key in ("svc", "engine", "reasons", "heard", "speech"):  # the notifier and the host read
        assert key in extra
    assert not set(OLD_TOP_KEYS) & set(progress)


def test_a_new_row_at_birth_and_at_a_checkpoint_has_only_the_read_keys(live):
    harness = CallingHarness(-60, stop_after=45)

    harness.run(params=capped(1000))

    assert set(harness.row().progress) == READ_TOP_KEYS


def test_a_kept_replay_row_has_the_replay_mark_and_no_dropped_key(live):
    launch = liftoff_launch(replay=True)

    launch.run()

    progress = launch.row().progress
    assert set(progress) == READ_TOP_KEYS
    assert progress["extra"]["replay"] is True


def test_a_row_with_the_old_keys_resumes_and_ends_with_no_error(live):
    first = CallingHarness(-60, stop_after=3)
    first.run(params=capped(5))
    row = first.row()
    old = {
        "mode": "far",
        "tiles": [{"t": "x", "state": "pre", "clock": None, "clock_text": ""}],
        "hold": {"clock_text": "", "since": "x", "quote": ""},
        "candidate": {"n": 1},
        "recycles": 2,
        "scrub_suspected": True,
    }
    row.progress = {**row.progress, **old}
    row.progress["extra"]["clock_reads"] = [{"t": "x", "seconds": 1, "text": ""}]
    row.progress["extra"]["liftoff_calls"] = [{"t": "x", "quote": ""}]
    row.save()
    LiftoffDetection.objects.update(lease_until=None)

    second = CallingHarness(-27, stop_after=200)
    result = second.run(params=capped(5))

    assert result.outcome == "budget"
    ended = second.row()
    assert ended.state == LiftoffDetection.State.DONE
    assert ended.calls == 5
    assert "svc" in ended.progress["extra"] and "engine" in ended.progress["extra"]
    # An old row keeps what it had: nothing reads it, and nothing writes it again.
    assert ended.progress["mode"] == "far" and ended.progress["recycles"] == 2
    assert ended.progress["extra"]["clock_reads"] == [{"t": "x", "seconds": 1, "text": ""}]


def test_a_row_with_no_progress_resumes_and_ends(live):
    first = CallingHarness(-60, stop_after=3)
    first.run(params=capped(5))
    LiftoffDetection.objects.update(lease_until=None, progress={})

    second = CallingHarness(-27, stop_after=200)

    assert second.run(params=capped(5)).outcome == "budget"
    assert set(second.row().progress) == READ_TOP_KEYS
