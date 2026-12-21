"""The one place that reads the module settings (plan section 11).

Every setting is a field on the one ``LiftoffAdminSettings`` row. The row is made on the
first read, with its fields taken from the ``LAUNCH_LIFTOFF`` dict in the host settings over
``DEFAULTS``. After that the row wins fully: a later change to the dict is not applied.

Durations that the plan gives as minutes or hours are ``timedelta`` values. Durations
that the plan gives as seconds are floats in seconds. ``REFUSAL_BREAKER_H`` and
``MAX_WATCH_H`` stay in hours, as the plan names them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from decimal import Decimal
from typing import Any

from django.conf import settings

NOTIFY_MODES = ("off", "log", "live")
# The one engine. ``"rules"`` was the first engine; it was removed in this version.
ONLY_ENGINE = "modes"
REMOVED_ENGINES = ("rules",)
SITES = ("youtube", "x")

_admin_ignored: ContextVar[bool] = ContextVar("launch_liftoff_admin_ignored", default=False)

DEFAULTS: dict[str, Any] = {
    # Off until Tasks#1794.
    "ENABLED": False,
    # off: nothing written after the live check. log: rows written, notifier not called.
    "NOTIFY": "off",
    "SITES": list(SITES),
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
    # The engine switch and the engine numbers (build plan section 3.5).
    "ENGINE": "modes",
    "COUNTDOWN_OPENS_S": 30.0,
    "NET_MOVE_EXIT_S": 30.0,
    "CLIMB_BEFORE_S": 120.0,
    "CLIMB_AFTER_S": 120.0,
    "WATCH_START_BEFORE_S": 300.0,
    "CLOCK_STILL_S": 30.0,
    "LOOK_EVERY_S": 1.0,
    "LOOK_FRAMES": 4,
    "LOOK_FRAME_STEP_S": 1.0,
    "SPEECH_WINDOW_S": 60.0,
    "CLOCK_READ_EVERY_S": 2.0,
    "TEXT_READ_EVERY_S": 5.0,
    "MAX_LOOKS_IN_FLIGHT": 4,
    "PRELAUNCH_LIVE_CHECK_EVERY_S": 30.0,
    "SPEECH_CHUNK_S": 5.0,
    "PRELAUNCH_NET_MOVE_END_S": 300.0,
    "IN_FLIGHT_LIMIT_S": 60.0,
    "HOLD_LOOK_EVERY_S": 10.0,
    "EVENT_LOG_DAYS": 90,
    "TRUTH_TAIL_S": 600.0,
    "TRANSCRIBER": "faster_whisper",
    # USD per million tokens, by model name. One place, so a price change is one edit.
    # ``input`` and ``output`` also price the cap (``MAX_COST_USD``). The three cache keys are
    # optional in a stored table: only the API-price figure of a row reads them, and a model with
    # none takes them from here.
    "PRICES": {
        # Haiku: the rates for prompts up to 100,000 tokens, which a look never passes.
        "claude-haiku-5-5": {
            "input": Decimal("0.10"),
            "output": Decimal("0.50"),
            "cache_write_5m": Decimal("0.125"),
            "cache_write_1h": Decimal("0.20"),
            "cache_read": Decimal("0.01"),
        },
        "claude-sonnet-5-5": {
            "input": Decimal("2.00"),
            "output": Decimal("10.00"),
            "cache_write_5m": Decimal("2.50"),
            "cache_write_1h": Decimal("4.00"),
            "cache_read": Decimal("0.10"),
        },
    },
}


# Settings that the host dict sets and the admin does not show. They have no column on
# ``LiftoffAdminSettings`` (a new column needs a migration), so they stay out of ``DEFAULTS`` and
# ``get``; read them with ``host_only``.
HOST_ONLY_DEFAULTS: dict[str, Any] = {
    # A lost stream (``stream_ended``) allows a new attempt this long after the row ended, whatever
    # the NET is, while the launch is inside its watch window.
    "STREAM_LOST_RETRY_AFTER": timedelta(minutes=2),
    # At most this many such new attempts for one NET (the run of ``stream_ended`` rows). 0 = off.
    "STREAM_LOST_MAX_ATTEMPTS": 3,
    # The host's function for ``--post`` of the replay commands, as ``package.module.function``
    # or ``package.module:function``. It takes one ``replay_report.ReplayReport``. Empty = none.
    "REPLAY_POSTER": "",
}


@contextmanager
def ignore_admin() -> Iterator[None]:
    """Skip the admin row inside the block: read the dict over DEFAULTS, and never touch the row.

    ``liftoff_replay`` uses it so that its own override beats the row.
    """
    token = _admin_ignored.set(True)
    try:
        yield
    finally:
        _admin_ignored.reset(token)


def engine_error(name: object) -> ValueError:
    """The error for an engine name that is not ``modes``, with the reason in plain words."""
    if name in REMOVED_ENGINES:
        return ValueError(
            f"engine {name!r} was removed in this version of launch_liftoff; "
            f"set ENGINE to {ONLY_ENGINE!r}, the only engine"
        )
    return ValueError(f"unknown engine {name!r}; the only engine is {ONLY_ENGINE!r}")


def host_value(name: str) -> Any:
    """Return the value from the host's ``LAUNCH_LIFTOFF`` dict over ``DEFAULTS``.

    A host ``ENGINE`` other than ``modes`` is an error (``"rules"`` says it was removed).
    """
    if name not in DEFAULTS:
        raise KeyError(f"Unknown LAUNCH_LIFTOFF setting: {name}")
    user = getattr(settings, "LAUNCH_LIFTOFF", None) or {}
    value = user[name] if name in user else DEFAULTS[name]
    if name == "ENGINE" and value != ONLY_ENGINE:
        raise engine_error(value)
    return value


_host_only_warned: set[str] = set()


def _host_only_ok(name: str, value: Any) -> bool:
    """True when a host-only value has the right type and is not negative."""
    if name == "STREAM_LOST_RETRY_AFTER":
        return isinstance(value, timedelta) and value >= timedelta(0)
    if name == "REPLAY_POSTER":
        return isinstance(value, str)
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def host_only(name: str) -> Any:
    """Return a host-only setting: the host's ``LAUNCH_LIFTOFF`` dict over ``HOST_ONLY_DEFAULTS``.

    No admin row is read, so the value changes with the host settings and a restart. A value of
    the wrong type, or a negative one, never raises (this runs inside the tick): the default is
    used and one WARNING (the setting name only) goes to the log for each name and process.
    ``STREAM_LOST_MAX_ATTEMPTS`` of 0 turns the lost-stream rule off.
    """
    if name not in HOST_ONLY_DEFAULTS:
        raise KeyError(f"Unknown LAUNCH_LIFTOFF host-only setting: {name}")
    user = getattr(settings, "LAUNCH_LIFTOFF", None) or {}
    if name not in user:
        return HOST_ONLY_DEFAULTS[name]
    if _host_only_ok(name, user[name]):
        return user[name]
    if name not in _host_only_warned:
        _host_only_warned.add(name)
        logging.getLogger(__name__).warning(
            "LAUNCH_LIFTOFF %s has a wrong value; the default is used", name
        )
    return HOST_ONLY_DEFAULTS[name]


def prices_to_json(prices: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Turn the Decimal price table into JSON, with each price as a string."""
    return {
        model: {key: str(Decimal(str(value))) for key, value in entry.items()}
        for model, entry in prices.items()
    }


def prices_from_json(prices: dict[str, dict[str, str]]) -> dict[str, dict[str, Decimal]]:
    """Turn the stored JSON price table back into the Decimal shape that services uses."""
    return {
        model: {key: Decimal(str(value)) for key, value in entry.items()}
        for model, entry in prices.items()
    }


def to_stored(name: str, value: Any) -> Any:
    """Turn a dict or DEFAULTS value into the value stored on the row."""
    if name == "PRICES":
        return prices_to_json(value)
    if name == "SITES":
        return list(value)
    return value


def from_stored(name: str, value: Any) -> Any:
    """Turn a stored row value back into the shape that services uses."""
    return prices_from_json(value) if name == "PRICES" else value


def get(name: str) -> Any:
    """Return one setting.

    The value is read from the ``LiftoffAdminSettings`` row, one query by primary key on each
    call and no cache, so an admin change applies to the next watch step. A missing row is
    made first, from the host dict over ``DEFAULTS``. Inside ``ignore_admin`` the row is not
    touched and the host dict over ``DEFAULTS`` is read.
    """
    if name not in DEFAULTS:
        raise KeyError(f"Unknown LAUNCH_LIFTOFF setting: {name}")
    if _admin_ignored.get():
        return host_value(name)
    from launch_liftoff.models import LiftoffAdminSettings

    return from_stored(name, LiftoffAdminSettings.read(name.lower()))


def notify_mode() -> str:
    """Return the NOTIFY mode, and reject any value that is not off, log or live."""
    mode = get("NOTIFY")
    if mode not in NOTIFY_MODES:
        raise ValueError(f"LAUNCH_LIFTOFF NOTIFY must be one of {NOTIFY_MODES}, got {mode!r}")
    return mode


_warned_stored_rules = False


def engine_name() -> str:
    """Return the engine to run: always ``modes``.

    A settings row made before the rules engine was removed can still say ``rules`` (migration
    0003 gave that default, and the row wins once it exists). That value cannot start a
    different engine, so the watch runs ``modes`` and a warning goes to the log once per
    process. Any other name is a ``ValueError``.
    """
    global _warned_stored_rules
    name = get("ENGINE")
    if name == ONLY_ENGINE:
        return name
    if name in REMOVED_ENGINES:
        if not _warned_stored_rules:
            _warned_stored_rules = True
            logging.getLogger(__name__).warning(
                "the settings row says ENGINE %r, which was removed; running %r. "
                "Set ENGINE to %r in the admin.",
                name,
                ONLY_ENGINE,
                ONLY_ENGINE,
            )
        return ONLY_ENGINE
    raise engine_error(name)
