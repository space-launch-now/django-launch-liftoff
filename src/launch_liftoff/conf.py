"""The one place that reads the LAUNCH_LIFTOFF settings dict (plan section 11).

Durations that the plan gives as minutes or hours are ``timedelta`` values. Durations
that the plan gives as seconds are floats in seconds. ``REFUSAL_BREAKER_H`` and
``MAX_WATCH_H`` stay in hours, as the plan names them.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Any

from django.conf import settings

NOTIFY_MODES = ("off", "log", "live")

DEFAULTS: dict[str, Any] = {
    # Off until Tasks#1794.
    "ENABLED": False,
    # off: nothing written after the live check. log: rows written, notifier not called.
    "NOTIFY": "off",
    "SITES": ["youtube", "x"],
    "LEAD": timedelta(minutes=30),
    "GRACE": timedelta(minutes=30),
    "STEP_FAR": 60.0,
    "STEP_CLOSE": 15.0,
    # Close mode runs from this long before NET until this long after NET.
    "CLOSE_BEFORE": timedelta(minutes=10),
    "CLOSE_AFTER": timedelta(minutes=10),
    "MAX_PARALLEL": 3,
    "MAX_COST_USD": Decimal("1.00"),
    "MAX_WATCH_H": 8,
    "LONG_DELAY": timedelta(hours=3),
    "MAX_FRAME_AGE": 90.0,
    "REFUSAL_BREAKER_H": 6,
    # Seconds between live checks during a watch (plan 8.3: every 5 minutes).
    "LIVE_CHECK_EVERY": 300.0,
    # A new attempt needs NET at least this long after the last row ended (plan 12).
    "NEW_ATTEMPT_GAP": timedelta(minutes=15),
    # Vision errors in a row before the row ends vision_failed (plan 15.3).
    "VISION_ERRORS_MAX": 10,
    # Days to keep a confirming sheet.
    "EVIDENCE_DAYS": 30,
    "TRANSCRIBER": "faster_whisper",
    # USD per million tokens, by model name. One place, so a price change is one edit.
    "PRICES": {
        "claude-haiku-5-5": {"input": Decimal("0.10"), "output": Decimal("0.50")},
        "claude-sonnet-5-5": {"input": Decimal("2.00"), "output": Decimal("10.00")},
    },
}


def get(name: str) -> Any:
    """Return one setting: the host's value if given, else the default."""
    if name not in DEFAULTS:
        raise KeyError(f"Unknown LAUNCH_LIFTOFF setting: {name}")
    user = getattr(settings, "LAUNCH_LIFTOFF", None) or {}
    if name in user:
        return user[name]
    return DEFAULTS[name]


def notify_mode() -> str:
    """Return the NOTIFY mode, and reject any value that is not off, log or live."""
    mode = get("NOTIFY")
    if mode not in NOTIFY_MODES:
        raise ValueError(f"LAUNCH_LIFTOFF NOTIFY must be one of {NOTIFY_MODES}, got {mode!r}")
    return mode
