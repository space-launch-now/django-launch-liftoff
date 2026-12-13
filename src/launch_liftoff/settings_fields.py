"""Validators and field factories for ``LiftoffAdminSettings``."""

from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from launch_liftoff import conf
from launch_liftoff.conf import DEFAULTS, SITES

# Defaults of the settings that ``conf.DEFAULTS`` does not hold: the engine numbers of build plan
# section 3.5. Nothing reads them through ``conf`` yet; the row column is the only home.
ENGINE_DEFAULTS: dict[str, Any] = {
    "ENGINE": "rules",
    "COUNTDOWN_OPENS_S": 30.0,
    "NET_MOVE_EXIT_S": 30.0,
    "CLIMB_BEFORE_S": 120.0,
    "CLIMB_AFTER_S": 120.0,
    "WATCH_START_BEFORE_S": 300.0,
    "CLOCK_STILL_S": 3.0,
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
}

ENGINE_NAMES = ("rules", "modes")


def positive(value) -> None:
    """Reject zero and below. Used for every duration and every seconds value."""
    zero = timedelta(0) if isinstance(value, timedelta) else 0
    if value <= zero:
        raise ValidationError("Must be greater than zero.")


def known_sites(value) -> None:
    """Reject a SITES value that is not a list of known sites."""
    if not isinstance(value, list) or not all(site in SITES for site in value):
        raise ValidationError(f"Must be a list of sites from {list(SITES)}.")


def valid_prices(value) -> None:
    """Reject a PRICES value that is not {model: {"input": n, "output": n}} with n >= 0."""
    message = 'Must be {model: {"input": "0.10", "output": "0.50"}}, with prices of zero or more.'
    if not isinstance(value, dict):
        raise ValidationError(message)
    for entry in value.values():
        if not isinstance(entry, dict) or set(entry) != {"input", "output"}:
            raise ValidationError(message)
        for price in entry.values():
            if isinstance(price, bool) or not isinstance(price, (str, int, float)):
                raise ValidationError(message)
            try:
                number = Decimal(str(price))
            except InvalidOperation:
                raise ValidationError(message) from None
            if not number.is_finite() or number < 0:
                raise ValidationError(message)


def default_sites() -> list[str]:
    return conf.to_stored("SITES", DEFAULTS["SITES"])


def default_prices() -> dict[str, dict[str, str]]:
    return conf.to_stored("PRICES", DEFAULTS["PRICES"])


def _default(name: str) -> Any:
    """The default of a setting: ``conf.DEFAULTS``, else ``ENGINE_DEFAULTS``."""
    return DEFAULTS[name] if name in DEFAULTS else ENGINE_DEFAULTS[name]


def _help(name: str, unit: str, text: str) -> str:
    """Help text that names the default (from ``conf.DEFAULTS``) and the unit."""
    default = conf.to_stored(name, _default(name))
    return f"{text} Unit: {unit}. Default: {default}."


def _count(name: str, text: str, unit: str = "count") -> models.PositiveIntegerField:
    """A whole number from 1 to ten times the default."""
    return models.PositiveIntegerField(
        default=_default(name),
        validators=[MinValueValidator(1), MaxValueValidator(_default(name) * 10)],
        help_text=_help(name, unit, text),
    )


def _seconds(name: str, text: str) -> models.FloatField:
    """A float in seconds, above zero, up to ten times the default."""
    return models.FloatField(
        default=_default(name),
        validators=[positive, MaxValueValidator(_default(name) * 10)],
        help_text=_help(name, "seconds", text),
    )


def _duration(name: str, text: str) -> models.DurationField:
    """A duration above zero, up to ten times the default."""
    return models.DurationField(
        default=_default(name),
        validators=[positive, MaxValueValidator(_default(name) * 10)],
        help_text=_help(name, "duration, hh:mm:ss", text),
    )
