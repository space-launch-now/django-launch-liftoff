"""The tokens and the API cost of a watch on its row (Tasks#2040).

The real runner, table and row. The model replies come from the real ``ClaudeCliPool`` against
the fake child of ``test_claude_cli_pool``, or from a script; no model call and no network call.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest
from django.contrib import admin
from django.db import connection
from django.db.migrations.executor import MigrationExecutor

from launch_liftoff import conf
from launch_liftoff.engine import hook
from launch_liftoff.engine.runner import WitnessContext, Witnesses
from launch_liftoff.engine.witnesses.look import LookWitness
from launch_liftoff.errors import VisionError
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.testing import stub_frame
from launch_liftoff.types import ModelTokens, VisionReply
from tests.engine.test_runner_call_cap import AskingWitness, CallingHarness, capped
from tests.helpers import NET
from tests.test_claude_cli_pool import pool  # noqa: F401  (the fixture of the pool tests)
from tests.test_model_tokens import MODEL_USAGE, REAL, USAGE

pytestmark = pytest.mark.django_db

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
COLUMNS = (
    "input_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "output_tokens",
    "model_usage",
    "api_cost_usd",
    "unpriced_calls",
)


@pytest.fixture(autouse=True)
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


@pytest.fixture
def live(liftoff_settings):
    return liftoff_settings


class Replies:
    """A backend that gives the scripted replies in order; the last one repeats. An exception
    in the script is raised."""

    def __init__(self, *script) -> None:
        self.script = list(script)
        self.asks = 0

    def ask(self, image, prompt, tier, max_tokens=None, thinking=None):
        entry = self.script[min(self.asks, len(self.script) - 1)]
        self.asks += 1
        if isinstance(entry, BaseException):
            raise entry
        return entry


def reply(*usage):
    return VisionReply("{}", 0, 0, SONNET, usage=usage)


class Recorded:
    """Keeps what each ask of ``inner`` returned or raised."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.got = []

    @property
    def asks(self):
        return len(self.got)

    def ask(self, *args, **kwargs):
        try:
            found = self.inner.ask(*args, **kwargs)
        except VisionError as exc:
            self.got.append(exc)
            raise
        self.got.append(found)
        return found


class LookingWitness(AskingWitness):
    """``AskingWitness`` with the real look for its ask, so each reply is charged to the shared
    ``SpendMeter`` as in a watch: ``begin``, the ask, ``end(reply)``."""

    def __init__(self, look: LookWitness) -> None:
        super().__init__(None)
        self._look = look

    def pump(self, now):
        if not self._ready.wait(1.0) or self._stop.is_set():
            return
        self._look.look([stub_frame(now - timedelta(seconds=ago)) for ago in (3, 2, 1, 0)])


class LookingHarness(CallingHarness):
    def witnesses(self, ctx: WitnessContext) -> Witnesses:
        def make():
            look = LookWitness(None, ctx.deps.vision, ctx.meter, ctx.params, now=ctx.clock)
            witness = LookingWitness(look)
            self.instances.append(witness)
            return witness

        return Witnesses({"look": make})


def harness_on(vision, start_s=-60, **kwargs):
    kwargs.setdefault("stop_after", 200)
    harness = LookingHarness(start_s, **kwargs)
    harness.vision = vision
    harness.deps.vision = vision
    return harness


def columns(row):
    return {name: getattr(row, name) for name in COLUMNS}


def test_a_result_event_of_the_command_reaches_the_row(live, pool):  # noqa: F811
    pool.extra({"usage": USAGE, "modelUsage": MODEL_USAGE})
    harness = harness_on(pool(model=SONNET))

    result = harness.run(params=capped(3))

    assert result.outcome == "budget"  # the cap of model calls, not of cost
    row = harness.row()
    assert columns(row) == {
        "input_tokens": 6,
        "cache_write_tokens": 4185,
        "cache_read_tokens": 1947,
        "output_tokens": 12,
        "model_usage": {
            SONNET: {
                "calls": 3,
                "input_tokens": 6,
                "cache_write_5m_tokens": 0,
                "cache_write_1h_tokens": 4185,
                "cache_read_tokens": 1947,
                "output_tokens": 12,
                "cost_usd": "0.0170667",
            }
        },
        "api_cost_usd": Decimal("0.017067"),
        "unpriced_calls": 0,
    }
    assert row.cost_usd == Decimal(0)  # the cap's own figure is as it was
    assert row.calls == 3


def test_the_columns_are_saved_at_a_checkpoint_too(live):
    harness = harness_on(Replies(reply(REAL)), stop_after=45)

    assert harness.run(params=capped(1000)).stopped

    row = harness.row()
    assert row.state == LiftoffDetection.State.WATCHING
    assert row.calls > 0
    assert row.model_usage[SONNET]["calls"] == row.calls
    assert row.output_tokens == 4 * row.calls
    assert row.unpriced_calls == 0


def test_two_models_in_a_reply_and_a_model_change_between_calls_are_kept(live):
    both = reply(REAL, ModelTokens(HAIKU, 1000, 0, 0, 0, 100))
    other = reply(ModelTokens("other-model", 7, 0, 0, 0, 1))
    harness = harness_on(Replies(both, reply(REAL), other))

    harness.run(params=capped(3))

    row = harness.row()
    assert {name: entry["calls"] for name, entry in row.model_usage.items()} == {
        SONNET: 2,
        HAIKU: 1,
        "other-model": 1,
    }
    assert row.model_usage["other-model"]["cost_usd"] is None
    assert row.input_tokens == 2 + 1000 + 2 + 7
    assert row.unpriced_calls == 1


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"usage": None, "modelUsage": None},
        {"usage": "x", "modelUsage": [1]},
        {"usage": [USAGE], "modelUsage": {}},
        {"usage": {**USAGE, "input_tokens": -1}},
        {"usage": {**USAGE, "output_tokens": 10**30}},
        {"usage": {**USAGE, "cache_read_input_tokens": True}},
        {"usage": {**USAGE, "cache_creation": [1]}},
        {"modelUsage": {"bad\x00name": MODEL_USAGE[SONNET]}},
        {"modelUsage": {SONNET: {"inputTokens": "2", "outputTokens": 4}}},
    ],
)
def test_no_or_bad_usage_keeps_the_text_and_counts_the_call_as_unpriced(live, pool, extra):  # noqa: F811
    pool.extra(extra)
    vision = Recorded(pool(model=SONNET))
    harness = harness_on(vision)

    result = harness.run(params=capped(3))

    assert result.outcome == "budget"
    assert [bool(found.text) and found.usage == () for found in vision.got] == [True] * 3
    row = harness.row()
    assert row.state == LiftoffDetection.State.DONE
    assert (row.input_tokens, row.output_tokens, row.model_usage) == (0, 0, {})
    assert (row.api_cost_usd, row.unpriced_calls) == (Decimal(0), 3)


@pytest.mark.parametrize(
    ("extra", "unpriced"),
    [
        ({}, 0),
        ({"modelUsage": {}}, 0),
        ({"modelUsage": {SONNET: None}}, 1),  # there and unreadable: a model may be missing
    ],
)
def test_the_usage_of_the_turn_stands_in_for_model_usage(live, pool, extra, unpriced):  # noqa: F811
    pool.extra({"usage": USAGE, **extra})
    harness = harness_on(pool(model=SONNET))

    harness.run(params=capped(1))

    row = harness.row()
    assert row.model_usage[SONNET]["cost_usd"] == "0.0056889"
    assert row.unpriced_calls == unpriced


def test_one_unreadable_model_of_a_turn_leaves_the_call_unpriced(live, pool):  # noqa: F811
    bad = {"inputTokens": -1, "outputTokens": 1}
    pool.extra({"usage": USAGE, "modelUsage": {**MODEL_USAGE, HAIKU: bad}})
    harness = harness_on(pool(model=SONNET))

    harness.run(params=capped(1))

    row = harness.row()
    assert list(row.model_usage) == [SONNET]  # the tokens of the turn are kept
    assert (row.output_tokens, row.unpriced_calls) == (4, 1)


def test_a_failed_call_raises_as_before_and_counts_as_unpriced(live):
    failure = VisionError("scripted failure")
    vision = Recorded(Replies(failure, reply(REAL)))
    harness = harness_on(vision)

    harness.run(params=capped(3))

    assert vision.got[0] is failure
    row = harness.row()
    assert (row.calls, row.unpriced_calls) == (3, 1)
    assert row.model_usage[SONNET]["calls"] == 2


def test_a_huge_usage_never_ends_the_watch_on_cost(live, pool):  # noqa: F811
    # $120 a call at list prices: far past the cap, and it still fits ``cost_usd`` if it leaked.
    pool.extra({"usage": {"input_tokens": 10**7, "output_tokens": 10**7}})
    harness = harness_on(pool(model=SONNET), stop_after=45)

    result = harness.run(params=capped(1000))

    assert result.outcome is None and result.stopped
    row = harness.row()
    assert row.api_cost_usd > conf.DEFAULTS["MAX_COST_USD"] * 1000
    assert row.cost_usd == Decimal(0)


def test_a_resumed_watch_adds_to_the_saved_totals(live):
    def stop_at_three(h):
        if h.vision.asks >= 3:
            h.stop.set()

    failure = VisionError("scripted failure")
    first = harness_on(Replies(failure, reply(REAL)), on_sleep=stop_at_three)
    first.run(params=capped(5))
    assert (first.row().model_usage[SONNET]["calls"], first.row().unpriced_calls) == (2, 1)
    LiftoffDetection.objects.update(lease_until=None)  # the first process died

    second = harness_on(Replies(reply(REAL)), -27)
    second.run(params=capped(5))

    row = second.row()
    assert row.calls == 5
    assert row.model_usage[SONNET]["calls"] == 4
    assert row.model_usage[SONNET]["cost_usd"] == "0.0227556"
    assert (row.output_tokens, row.api_cost_usd) == (16, Decimal("0.022756"))
    assert row.unpriced_calls == 1


def test_calls_made_before_this_upgrade_count_as_unpriced(live):
    first = harness_on(Replies(reply(REAL)), stop_after=3)
    first.run(params=capped(1000))
    old = dict.fromkeys(COLUMNS)  # what the old code leaves: it writes none of the columns
    LiftoffDetection.objects.update(lease_until=None, calls=4, **old)

    second = harness_on(Replies(reply(REAL)), -27, stop_after=45)
    second.run(params=capped(1000))

    row = second.row()
    assert row.unpriced_calls == 4
    assert row.model_usage[SONNET]["calls"] == row.calls - 4


@pytest.mark.parametrize(
    "junk",
    [
        {"model_usage": "text", "unpriced_calls": 0},
        {"model_usage": [1], "unpriced_calls": -5},
        {"model_usage": {SONNET: {"calls": "x"}}, "unpriced_calls": None},
    ],
)
def test_a_malformed_saved_value_does_not_stop_a_resumed_watch(live, junk):
    first = harness_on(Replies(reply(REAL)), stop_after=3)
    first.run(params=capped(1000))
    LiftoffDetection.objects.update(lease_until=None, calls=2, **junk)

    second = harness_on(Replies(reply(REAL)), -27, stop_after=45)

    assert second.run(params=capped(1000)).stopped
    row = second.row()
    assert row.unpriced_calls == 2
    assert row.model_usage[SONNET]["calls"] == row.calls - 2


def test_a_price_table_with_no_cache_keys_still_prices_with_the_defaults(liftoff_settings):
    liftoff_settings(PRICES={SONNET: {"input": "2.00", "output": "10.00"}})
    harness = harness_on(Replies(reply(REAL)))

    harness.run(params=capped(1))

    row = harness.row()
    assert (row.model_usage[SONNET]["cost_usd"], row.unpriced_calls) == ("0.0056889", 0)


def test_a_row_of_the_old_code_can_be_inserted():
    """The database migrates before the running watcher has the new code: its INSERT names none
    of the new columns."""
    executor = MigrationExecutor(connection)
    state = executor.loader.project_state(
        ("launch_liftoff", "0004_engine_modes_default_speech_chunk_help")
    )
    old_model = state.apps.get_model("launch_liftoff", "LiftoffDetection")
    assert not {f.name for f in old_model._meta.fields} & set(COLUMNS)

    old_model.objects.create(launch_key="old-code", started_at=NET)

    row = LiftoffDetection.objects.get(launch_key="old-code")
    assert columns(row) == dict.fromkeys(COLUMNS)


def test_the_detection_admin_shows_the_columns_read_only():
    model_admin = admin.site._registry[LiftoffDetection]

    assert set(COLUMNS) <= set(model_admin.get_readonly_fields(None))
