"""``SpendMeter``: the cost of the model calls of one watch (build plan U11). No Django import.

Thread-safe. The host passes the price table (``conf.get("PRICES")``) and the cap
(``conf.get("MAX_COST_USD")``), so this module reads no settings. A call asks ``begin`` first and
reports with ``end``. ``begin`` counts a reserve for each call in flight, so four calls that
start together cannot all pass a cap that one of them would reach.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from launch_liftoff.types import VisionReply

__all__ = ["CALL_RESERVE_USD", "SpendMeter"]

# What a call in flight is assumed to cost until its reply comes: the rolling-look test measured
# $0.0023 for one look and reserved $0.004.
CALL_RESERVE_USD = Decimal("0.004")

_PER_MILLION = Decimal(1_000_000)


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
        entry = self._prices.get(reply.model)
        if entry is None:
            matches = [name for name in self._prices if reply.model.startswith(name)]
            entry = self._prices[max(matches, key=len)] if matches else None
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
