"""``UsageMeter``: the tokens of one watch and their cost at API list prices (Tasks#2040)."""

from __future__ import annotations

import logging
import threading
from decimal import Decimal

import pytest

from launch_liftoff import conf
from launch_liftoff.engine.spend import UsageMeter
from launch_liftoff.types import ModelTokens, VisionReply

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
DEFAULTS = conf.DEFAULTS["PRICES"]
REAL = ModelTokens(SONNET, 2, 0, 1395, 649, 4)  # the real call of the version the image pins


def reply(*usage, model=SONNET):
    return VisionReply("x", 0, 0, model, usage=usage)


def meter(prices=DEFAULTS, **kwargs):
    return UsageMeter(prices, defaults=DEFAULTS, **kwargs)


def test_the_real_call_costs_what_the_command_says():
    usage = meter()
    usage.record(reply(REAL))

    found = usage.snapshot()

    assert found.model_usage == {
        SONNET: {
            "calls": 1,
            "input_tokens": 2,
            "cache_write_5m_tokens": 0,
            "cache_write_1h_tokens": 1395,
            "cache_read_tokens": 649,
            "output_tokens": 4,
            "cost_usd": "0.0056889",
        }
    }
    assert found.api_cost_usd == Decimal("0.0056889")  # the store rounds it, not the meter
    assert (found.input_tokens, found.cache_write_tokens) == (2, 1395)
    assert (found.cache_read_tokens, found.output_tokens) == (649, 4)
    assert found.priced_calls == 1


@pytest.mark.parametrize(
    ("model", "cost"), [(SONNET, "18.6"), (HAIKU, "0.935")], ids=["sonnet", "haiku"]
)
def test_a_million_of_each_token_at_the_default_prices(model, cost):
    usage = meter()
    usage.record(reply(ModelTokens(model, *[1_000_000] * 5)))

    assert usage.snapshot().api_cost_usd == Decimal(cost)


def test_two_models_in_one_reply_and_a_change_between_calls_are_all_kept():
    usage = meter()
    usage.record(reply(REAL, ModelTokens(HAIKU, 1_000_000, 0, 0, 0, 0)))
    usage.record(reply(ModelTokens(HAIKU, 0, 0, 0, 0, 1_000_000), model=HAIKU))

    found = usage.snapshot()

    assert found.model_usage[SONNET]["calls"] == 1
    assert found.model_usage[HAIKU]["calls"] == 2
    assert Decimal(found.model_usage[HAIKU]["cost_usd"]) == Decimal("0.6")
    assert found.api_cost_usd == Decimal("0.6056889")
    assert found.input_tokens == 1_000_002
    assert found.priced_calls == 2  # calls, not entries


def test_a_model_with_no_price_keeps_its_tokens_and_no_cost():
    usage = meter()
    usage.record(reply(ModelTokens("other-model", 5, 0, 0, 0, 6)))
    usage.record(reply(REAL, ModelTokens("other-model", 1, 0, 0, 0, 0)))

    found = usage.snapshot()

    assert found.model_usage["other-model"]["cost_usd"] is None
    assert found.model_usage["other-model"]["calls"] == 2
    assert found.output_tokens == 10
    assert found.api_cost_usd == Decimal("0.0056889")  # the priced part only
    assert found.priced_calls == 0  # neither call is fully counted


def test_a_dated_model_name_is_priced_by_its_longest_prefix():
    usage = meter()
    usage.record(reply(ModelTokens(SONNET + "-20261201", 1_000_000, 0, 0, 0, 0)))

    assert usage.snapshot().api_cost_usd == Decimal(2)


def test_a_price_table_with_no_cache_keys_takes_them_from_the_defaults():
    usage = meter({SONNET: {"input": "3", "output": "10"}})
    usage.record(reply(REAL))

    found = usage.snapshot()

    # 2 x 3 + 1395 x 4 + 649 x 0.10 + 4 x 10, per million
    assert found.model_usage[SONNET]["cost_usd"] == "0.0056909"
    assert found.priced_calls == 1


def test_a_cache_key_that_no_table_has_leaves_the_call_unpriced():
    usage = meter({"own-model": {"input": "1", "output": "1"}})
    usage.record(reply(ModelTokens("own-model", 5, 0, 0, 1, 5)))

    found = usage.snapshot()

    assert found.model_usage["own-model"]["cost_usd"] is None
    assert (found.priced_calls, found.api_cost_usd) == (0, Decimal(0))


def test_a_missing_price_for_a_count_of_0_leaves_the_call_priced():
    usage = meter({"own-model": {"input": "1", "output": "1"}})
    usage.record(reply(ModelTokens("own-model", 5, 0, 0, 0, 5)))

    found = usage.snapshot()

    assert found.model_usage["own-model"]["cost_usd"] == "0.00001"
    assert found.priced_calls == 1


@pytest.mark.parametrize(
    "prices",
    [
        None,
        [],
        {SONNET: None},
        {SONNET: {"input": "abc", "output": "1"}},
        {SONNET: {"input": "NaN", "output": "1"}},
        {SONNET: {"input": "Infinity", "output": "1"}},
        {SONNET: {"input": "-1", "output": "1"}},
        {SONNET: {"input": "1e999999", "output": "1"}},
        {SONNET: {"output": "1"}},
    ],
)
def test_a_broken_price_table_never_raises_and_the_tokens_are_kept(prices):
    usage = UsageMeter(prices, defaults=DEFAULTS)
    usage.record(reply(REAL))

    found = usage.snapshot()

    assert found.input_tokens == 2
    assert (found.priced_calls, found.api_cost_usd) == (0, Decimal(0))


def test_a_cost_past_the_column_is_held_at_its_largest_value():
    usage = meter({SONNET: {"input": "1000000000", "output": "1"}})
    usage.record(reply(ModelTokens(SONNET, 10**9, 0, 0, 0, 0)))

    assert usage.snapshot().api_cost_usd == Decimal("999999.999999")


@pytest.mark.parametrize(
    "bad",
    [
        VisionReply("x", 0, 0, SONNET),  # no usage
        None,
        "reply",
        VisionReply("x", 0, 0, SONNET, usage=5),
        VisionReply("x", 0, 0, SONNET, usage=("x",)),
        reply(ModelTokens("a\x00b", 1, 0, 0, 0, 1)),
        reply(ModelTokens(SONNET, -1, 0, 0, 0, 1)),
        reply(ModelTokens(SONNET, 10**30, 0, 0, 0, 1)),
    ],
)
def test_record_never_raises_and_counts_no_bad_reply(bad):
    usage = meter()
    usage.record(bad)

    found = usage.snapshot()

    assert found.model_usage == {} and found.priced_calls == 0
    assert found.input_tokens == 0


def test_one_bad_entry_leaves_the_call_unpriced():
    usage = meter()
    usage.record(reply(REAL, ModelTokens(SONNET, -1, 0, 0, 0, 1)))

    found = usage.snapshot()

    assert found.input_tokens == 2 and found.priced_calls == 0


def test_a_broken_reply_is_warned_about_once_with_its_type_only(caplog):
    class Broken:
        @property
        def usage(self):
            raise RuntimeError("secret words")

    usage = meter()
    with caplog.at_level(logging.WARNING, logger="launch_liftoff.engine.spend"):
        usage.record(Broken())
        usage.record(Broken())

    assert len(caplog.records) == 1
    assert "RuntimeError" in caplog.text and "secret words" not in caplog.text


def test_an_earlier_run_of_the_row_is_added_to():
    first = meter()
    first.record(reply(REAL))
    saved = first.snapshot()

    second = meter(saved=saved.model_usage, priced_calls=saved.priced_calls)
    second.record(reply(REAL))
    found = second.snapshot()

    assert found.model_usage[SONNET]["calls"] == 2
    assert found.model_usage[SONNET]["cost_usd"] == "0.0113778"
    assert (found.output_tokens, found.priced_calls) == (8, 2)


def test_a_price_added_between_two_runs_counts_from_there_on():
    first = UsageMeter({}, defaults=DEFAULTS)
    first.record(reply(REAL))
    second = meter(saved=first.snapshot().model_usage, priced_calls=0)
    second.record(reply(REAL))
    third = UsageMeter({}, defaults=DEFAULTS, saved=second.snapshot().model_usage, priced_calls=1)

    found = third.snapshot()

    assert found.model_usage[SONNET]["cost_usd"] == "0.0056889"  # kept, not lost
    assert (found.model_usage[SONNET]["calls"], found.priced_calls) == (2, 1)


GOOD = {
    "calls": 1,
    "input_tokens": 1,
    "cache_write_5m_tokens": 0,
    "cache_write_1h_tokens": 0,
    "cache_read_tokens": 0,
    "output_tokens": 1,
    "cost_usd": "0.5",
}


@pytest.mark.parametrize(
    "saved",
    [
        5,
        "text",
        [],
        {"m": None},
        {"m": []},
        {"m": {}},
        {"m\x00": GOOD},
        {"m": {**GOOD, "calls": -1}},
        {"m": {**GOOD, "input_tokens": "1"}},
        {"m": {**GOOD, "output_tokens": 10**30}},
        {"m": {**GOOD, "cost_usd": "abc"}},
        {"m": {**GOOD, "cost_usd": "NaN"}},
        {"m": {**GOOD, "cost_usd": "-1"}},
        {"m": {**GOOD, "cost_usd": "1e999999"}},
    ],
)
def test_a_malformed_saved_value_never_raises_and_no_earlier_call_counts_as_priced(saved):
    usage = meter(saved=saved, priced_calls=4)

    found = usage.snapshot()

    assert found.model_usage == {} and found.priced_calls == 0


def test_a_good_saved_entry_stays_beside_a_bad_one():
    found = meter(saved={"m": GOOD, "n": None}, priced_calls=2).snapshot()

    assert list(found.model_usage) == ["m"]
    assert (found.api_cost_usd, found.priced_calls) == (Decimal("0.5"), 0)


@pytest.mark.parametrize("priced", [None, -1, "2", True])
def test_a_saved_priced_count_that_is_no_count_is_zero(priced):
    assert meter(saved={"m": GOOD}, priced_calls=priced).snapshot().priced_calls == 0


def test_record_is_safe_across_threads():
    usage = meter()

    def work():
        for _ in range(500):
            usage.record(reply(REAL))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    found = usage.snapshot()

    assert (found.priced_calls, found.input_tokens) == (4000, 8000)
    assert found.api_cost_usd == Decimal("22.755600")
