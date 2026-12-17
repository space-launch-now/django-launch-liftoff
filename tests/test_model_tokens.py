"""``ModelTokens``: the tolerant reader of a usage block, shared by both backends (Tasks#2040)."""

from types import SimpleNamespace

import pytest

from launch_liftoff.types import ModelTokens, VisionReply

# One real ``result`` event of ``claude -p`` 2.1.332 (the version the watcher image pins).
USAGE = {
    "input_tokens": 2,
    "cache_creation_input_tokens": 1395,
    "cache_read_input_tokens": 649,
    "output_tokens": 4,
    "cache_creation": {"ephemeral_1h_input_tokens": 1395, "ephemeral_5m_input_tokens": 0},
    "service_tier": "standard",
}
MODEL_USAGE = {
    "claude-sonnet-5-5": {
        "inputTokens": 2,
        "outputTokens": 4,
        "cacheReadInputTokens": 649,
        "cacheCreationInputTokens": 1395,
        "cacheCreationEphemeral5mInputTokens": 0,
        "cacheCreationEphemeral1hInputTokens": 1395,
        "costUSD": 0.0056889,
    }
}
REAL = ModelTokens("claude-sonnet-5-5", 2, 0, 1395, 649, 4)


def test_a_reply_has_no_usage_unless_a_backend_gives_it():
    assert VisionReply("x", 1, 2, "m").usage == ()


def test_the_real_usage_and_model_usage_give_the_same_entry():
    assert ModelTokens.from_usage("claude-sonnet-5-5", USAGE) == REAL
    assert ModelTokens.from_model_usage(MODEL_USAGE) == (REAL,)


def test_the_sdk_usage_object_is_read_too():
    usage = SimpleNamespace(
        input_tokens=2,
        output_tokens=4,
        cache_creation_input_tokens=1395,
        cache_read_input_tokens=649,
        cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=1395),
    )
    assert ModelTokens.from_usage("claude-sonnet-5-5", usage) == REAL


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, (0, 0, 0)),  # no cache key at all
        ({"cache_creation_input_tokens": None, "cache_read_input_tokens": None}, (0, 0, 0)),
        ({"cache_creation_input_tokens": 100}, (100, 0, 0)),  # no split: all 5 minute
        ({"cache_creation_input_tokens": 100, "cache_creation": None}, (100, 0, 0)),
        (
            {"cache_creation_input_tokens": 100,
             "cache_creation": {"ephemeral_1h_input_tokens": 60}},
            (40, 60, 0),  # the part the split does not name is 5 minute
        ),
        ({"cache_creation": {"ephemeral_5m_input_tokens": 7}}, (7, 0, 0)),
        ({"cache_read_input_tokens": 9}, (0, 0, 9)),
    ],
)  # fmt: skip
def test_the_cache_keys_are_optional_and_an_unsplit_write_is_5_minute(extra, expected):
    found = ModelTokens.from_usage("m", {"input_tokens": 1, "output_tokens": 2, **extra})
    assert found == ModelTokens("m", 1, *expected, 2)


BAD_COUNTS = [-1, 10**9 + 1, 10**30, True, 1.5, "3", [1], {}, float("nan")]


@pytest.mark.parametrize("bad", [None, *BAD_COUNTS])
@pytest.mark.parametrize("key", ["input_tokens", "output_tokens"])
def test_input_and_output_must_both_be_present_and_valid(key, bad):
    assert ModelTokens.from_usage("m", {**USAGE, key: bad}) is None
    usage = {name: value for name, value in USAGE.items() if name != key}
    assert ModelTokens.from_usage("m", usage) is None


@pytest.mark.parametrize("bad", BAD_COUNTS)
def test_a_present_but_invalid_cache_count_gives_no_entry(bad):
    for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        assert ModelTokens.from_usage("m", {**USAGE, key: bad}) is None
    split = {"ephemeral_1h_input_tokens": bad}
    assert ModelTokens.from_usage("m", {**USAGE, "cache_creation": split}) is None


@pytest.mark.parametrize("bad", [5, "x", [1], True])
def test_a_split_that_is_no_block_gives_no_entry(bad):
    assert ModelTokens.from_usage("m", {**USAGE, "cache_creation": bad}) is None


def test_the_largest_valid_count_is_kept():
    usage = {"input_tokens": 10**9, "output_tokens": 0}
    assert ModelTokens.from_usage("m", usage).input_tokens == 10**9


@pytest.mark.parametrize(
    "name", ["", "a\x00b", "a\nb", "a b", "x" * 101, "mod\u00e8le", "a\ud800", None, 5, ["m"]]
)
def test_a_model_name_must_be_short_plain_text(name):
    assert ModelTokens.from_usage(name, USAGE) is None


@pytest.mark.parametrize(
    "name", ["claude-sonnet-5-5", "claude-sonnet-5-5[1m]", "us.anthropic.claude-x-v1:0", "c@2026"]
)
def test_the_usual_model_names_pass(name):
    assert ModelTokens.from_usage(name, USAGE).model == name


@pytest.mark.parametrize("usage", [None, {}, [], "usage", 7, [USAGE]])
def test_a_usage_that_is_no_usage_gives_no_entry(usage):
    assert ModelTokens.from_usage("m", usage) is None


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
    assert ModelTokens.from_model_usage(model_usage) == ()


def test_model_usage_keeps_each_model():
    haiku = {"inputTokens": 10, "outputTokens": 3}
    found = ModelTokens.from_model_usage({**MODEL_USAGE, "claude-haiku-5-5": haiku})
    assert found == (REAL, ModelTokens("claude-haiku-5-5", 10, 0, 0, 0, 3))


def test_the_parsers_never_raise():
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("boom")

    assert ModelTokens.from_usage("m", Broken()) is None
    assert ModelTokens.from_model_usage({"m": Broken()}) == ()
