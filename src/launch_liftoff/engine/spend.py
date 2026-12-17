"""The two counts of the model calls of one watch. No Django import.

``SpendMeter`` is what the calls are billed, against the cap (build plan U11). ``UsageMeter`` is
their tokens and what those would cost at API list prices (Tasks#2040). The two share only the
price lookup: nothing ``UsageMeter`` counts ever reaches the cap.

Both are thread-safe. The host passes the price table (``conf.get("PRICES")``) and the cap
(``conf.get("MAX_COST_USD")``), so this module reads no settings. A call asks ``SpendMeter.begin``
first and reports with ``end``. ``begin`` counts a reserve for each call in flight, so four calls
that start together cannot all pass a cap that one of them would reach.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from launch_liftoff.types import ModelTokens, VisionReply

__all__ = ["CALL_RESERVE_USD", "SpendMeter", "UsageMeter", "UsageSnapshot", "price_entry"]

logger = logging.getLogger(__name__)

# What a call in flight is assumed to cost until its reply comes: the rolling-look test measured
# $0.0023 for one look and reserved $0.004.
CALL_RESERVE_USD = Decimal("0.004")

_PER_MILLION = Decimal(1_000_000)

# The token counts of ``ModelTokens`` and of a ``model_usage`` entry, each with its price key.
_TOKEN_KEYS = (
    ("input_tokens", "input"),
    ("cache_write_5m_tokens", "cache_write_5m"),
    ("cache_write_1h_tokens", "cache_write_1h"),
    ("cache_read_tokens", "cache_read"),
    ("output_tokens", "output"),
)
_MAX_RATE_USD = Decimal(10**9)  # per million tokens: a larger price is junk
_MAX_COUNT = 2**63 - 1  # a bigint column
MAX_API_COST_USD = Decimal("999999.999999")  # the ``api_cost_usd`` column
_MAX_SAVED_COST_USD = Decimal(10**18)


def price_entry(prices: Mapping[str, Any], model: str) -> Any:
    """The entry of ``model`` in a price table: its own name, else the longest name that starts
    it. None when there is none."""
    entry = prices.get(model)
    if entry is None:
        matches = [name for name in prices if model.startswith(name)]
        entry = prices[max(matches, key=len)] if matches else None
    return entry


class SpendMeter:
    def __init__(
        self,
        prices: Mapping[str, Mapping[str, Any]],
        max_cost_usd: Decimal | str | float,
        *,
        initial: Decimal | str | float = 0,
        reserve_usd: Decimal | str | float = CALL_RESERVE_USD,
    ) -> None:
        self._prices = prices
        self._max = Decimal(str(max_cost_usd))
        self._reserve = Decimal(str(reserve_usd))
        self._lock = threading.Lock()
        self._cost = Decimal(str(initial))
        self._in_flight = 0

    @property
    def cost(self) -> Decimal:
        """USD spent so far, from the replies that came back."""
        with self._lock:
            return self._cost

    @property
    def max_cost_usd(self) -> Decimal:
        return self._max

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def price(self, reply: VisionReply) -> Decimal:
        """USD for one reply, from the price table (USD per million tokens, matched by model
        name, the longest name that starts the model). A model with no price costs 0."""
        entry = price_entry(self._prices, reply.model)
        if entry is None:
            return Decimal(0)
        total = Decimal(reply.tokens_in) * Decimal(str(entry["input"])) + Decimal(
            reply.tokens_out
        ) * Decimal(str(entry["output"]))
        return total / _PER_MILLION

    def begin(self) -> bool:
        """Take a place for one call. False (and nothing taken) when the cost plus the reserve of
        every call in flight has reached the cap. Every True needs one ``end``."""
        with self._lock:
            if self._cost + self._reserve * self._in_flight >= self._max:
                return False
            self._in_flight += 1
            return True

    def end(self, reply: VisionReply | None = None) -> Decimal:
        """Give back the place of one call and add the cost of its ``reply`` (None when the call
        failed and so has no tokens to count). Returns the cost so far."""
        added = self.price(reply) if reply is not None else Decimal(0)
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._cost += added
            return self._cost


@dataclass(frozen=True)
class UsageSnapshot:
    """What ``UsageMeter`` has counted, ready for the columns of the row."""

    input_tokens: int = 0
    cache_write_tokens: int = 0  # 5 minute and 1 hour writes
    cache_read_tokens: int = 0
    output_tokens: int = 0
    # model -> calls, the five token counts, and ``cost_usd`` (text; None with no price)
    model_usage: dict[str, dict[str, Any]] = field(default_factory=dict)
    api_cost_usd: Decimal = Decimal(0)
    priced_calls: int = 0  # the calls whose cost is fully in ``api_cost_usd``


@dataclass
class _ModelTotal:
    calls: int = 0
    tokens: list[int] = field(default_factory=lambda: [0] * len(_TOKEN_KEYS))
    cost: Decimal | None = None  # None until a call of this model has a price


def _is_saved_count(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value <= _MAX_COUNT


def _saved_total(model: object, entry: Any) -> _ModelTotal | None:
    """One entry of a stored ``model_usage``, or None when it is not what ``snapshot`` writes."""
    try:
        calls = entry["calls"]
        tokens = [entry[name] for name, _ in _TOKEN_KEYS]
        if not ModelTokens(model, 0, 0, 0, 0, 0).valid:
            return None
        if not all(map(_is_saved_count, [calls, *tokens])):
            return None
        cost = entry.get("cost_usd")
        if cost is not None:
            cost = Decimal(str(cost))
            if not (cost.is_finite() and 0 <= cost <= _MAX_SAVED_COST_USD):
                return None
        return _ModelTotal(calls, tokens, cost)
    except Exception:  # noqa: BLE001 - a damaged row must not stop a watch
        return None


class UsageMeter:
    """The tokens of one watch by model, and their cost at API list prices (Tasks#2040).

    The figure is a floor and no bill: a subscription pays for the ``claude`` command. It never
    reaches ``SpendMeter``. No method raises, and ``record`` only computes, because it runs on
    the witness threads. ``priced_calls`` counts the calls whose cost is fully in the figure;
    the row stores every other call of the watch as ``unpriced_calls``.
    """

    def __init__(
        self,
        prices: Mapping[str, Mapping[str, Any]],
        *,
        defaults: Mapping[str, Mapping[str, Any]] | None = None,
        saved: object = None,
        priced_calls: object = 0,
    ) -> None:
        """``defaults`` gives the cache prices that an older stored table lacks. ``saved`` and
        ``priced_calls`` are the ``model_usage`` and the priced calls of an earlier run of the
        same row. An unreadable saved entry is dropped, and then no earlier call counts as
        priced."""
        self._prices = prices
        self._defaults = defaults or {}
        self._lock = threading.Lock()
        self._models: dict[str, _ModelTotal] = {}
        self._priced_calls = 0
        self._warned = False
        complete = True
        if saved is not None:
            entries = saved.items() if isinstance(saved, Mapping) else [(None, None)]
            for model, entry in entries:
                total = _saved_total(model, entry)
                if total is None:
                    complete = False
                else:
                    self._models[model] = total
        if complete and _is_saved_count(priced_calls):
            self._priced_calls = priced_calls

    def record(self, reply: object) -> None:
        """Add the tokens of one reply. A reply with no usage adds nothing."""
        try:
            usage = tuple(getattr(reply, "usage", None) or ())
            if not usage:
                return
            spent = [e for e in usage if isinstance(e, ModelTokens) and e.valid]
            costs = [self._cost(e) for e in spent]
            complete = getattr(reply, "usage_complete", True)
            with self._lock:
                for entry, cost in zip(spent, costs, strict=True):
                    total = self._models.setdefault(entry.model, _ModelTotal())
                    total.calls += 1
                    for i, (name, _) in enumerate(_TOKEN_KEYS):
                        total.tokens[i] += getattr(entry, name)
                    if cost is not None:
                        total.cost = cost if total.cost is None else total.cost + cost
                if complete and len(spent) == len(usage) and None not in costs:
                    self._priced_calls += 1
        except Exception as exc:  # noqa: BLE001 - never raises into a model call
            self._warn(exc)

    def _cost(self, entry: ModelTokens) -> Decimal | None:
        """USD for one entry at the list prices. None when a price is unusable, or is missing
        for a count above 0."""
        try:
            prices = price_entry(self._prices, entry.model)
            if prices is None:
                return None
            defaults = price_entry(self._defaults, entry.model) or {}
            total = Decimal(0)
            for name, key in _TOKEN_KEYS:
                count = getattr(entry, name)
                rate = prices.get(key)
                if rate is None and key.startswith("cache_"):
                    rate = defaults.get(key)
                if rate is None:
                    if count:
                        return None
                    continue
                rate = Decimal(str(rate))
                if not (rate.is_finite() and 0 <= rate <= _MAX_RATE_USD):
                    return None
                total += count * rate
            return total / _PER_MILLION
        except Exception as exc:  # noqa: BLE001 - the tokens still count with no price
            self._warn(exc)
            return None

    def _warn(self, exc: Exception) -> None:
        """One warning for the watch, with the type only: the values come from a model reply."""
        if not self._warned:
            self._warned = True
            logger.warning("the token use of a call was not counted: %s", type(exc).__name__)

    def snapshot(self) -> UsageSnapshot:
        """The totals now, each held inside its column."""
        with self._lock:
            sums = [0] * len(_TOKEN_KEYS)
            cost = Decimal(0)
            model_usage: dict[str, dict[str, Any]] = {}
            for model, total in self._models.items():
                sums = [a + b for a, b in zip(sums, total.tokens, strict=True)]
                cost += total.cost or 0
                model_usage[model] = {
                    "calls": total.calls,
                    **{name: n for (name, _), n in zip(_TOKEN_KEYS, total.tokens, strict=True)},
                    "cost_usd": None if total.cost is None else format(total.cost, "f"),
                }
            priced_calls = self._priced_calls
        read_in, write_5m, write_1h, cache_read, out = sums
        return UsageSnapshot(
            input_tokens=min(read_in, _MAX_COUNT),
            cache_write_tokens=min(write_5m + write_1h, _MAX_COUNT),
            cache_read_tokens=min(cache_read, _MAX_COUNT),
            output_tokens=min(out, _MAX_COUNT),
            model_usage=model_usage,
            api_cost_usd=min(cost, MAX_API_COST_USD).quantize(
                Decimal("0.000001"), rounding=ROUND_HALF_UP
            ),
            priced_calls=priced_calls,
        )
