"""What one watch step carries: the context of a step and the result of a stream search.

Both engines use these. They sit below ``store.py`` and ``attempts.py`` so that neither of
those has to import the other (``services.py`` and ``store.py`` imported each other before).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from launch_liftoff.types import Deps, LaunchSpec, LiveStream, StreamRef

__all__ = ["Acquisition", "StepContext"]


@dataclass
class StepContext:
    spec: LaunchSpec
    deps: Deps
    now: datetime
    sleep: Callable[[float], None]
    svc: dict[str, Any]
    attempt: int = 0
    base_cost: Decimal = Decimal(0)
    cost: Decimal = Decimal(0)
    calls: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class Acquisition:
    stream: LiveStream | None = None
    ref: StreamRef | None = None
    wait_s: float = 0.0
    outcome: str | None = None  # stream_refused, stream_ended or not_live
    detail: str = ""
