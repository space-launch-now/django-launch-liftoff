"""Validators and field factories for ``LiftoffAdminSettings``."""

from datetime import timedelta
from decimal import Decimal, InvalidOperation

from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from launch_liftoff import conf
from launch_liftoff.conf import DEFAULTS, SITES


def positive(value) -> None:
    """Reject zero and below. Used for every duration and every seconds value."""
    zero = timedelta(0) if isinstance(value, timedelta) else 0
    if value <= zero:
        raise ValidationError("Must be greater than zero.")


def known_sites(value) -> None:
    """Reject a SITES value that is not a list of known sites."""
    if not isinstance(value, list) or not all(site in SITES for site in value):
        raise ValidationError(f"Must be a list of sites from {list(SITES)}.")


_PRICE_KEYS = {"input", "output"}
_CACHE_PRICE_KEYS = {"cache_write_5m", "cache_write_1h", "cache_read"}


def valid_prices(value) -> None:
    """Reject a PRICES value that is not {model: {"input": n, "output": n}} with n >= 0. An entry
    may also price the three kinds of cache token."""
    message = (
        'Must be {model: {"input": "0.10", "output": "0.50"}}, with prices of zero or more. '
        'Optional keys: "cache_write_5m", "cache_write_1h", "cache_read".'
    )
    if not isinstance(value, dict):
        raise ValidationError(message)
    for entry in value.values():
        if not isinstance(entry, dict) or not (
            _PRICE_KEYS <= set(entry) <= _PRICE_KEYS | _CACHE_PRICE_KEYS
        ):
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


def _help(name: str, unit: str, text: str) -> str:
    """Help text that names the default (from ``conf.DEFAULTS``) and the unit."""
    default = conf.to_stored(name, DEFAULTS[name])
    return f"{text} Unit: {unit}. Default: {default}."


def _count(name: str, text: str, unit: str = "count") -> models.PositiveIntegerField:
    """A whole number from 1 to ten times the default."""
    return models.PositiveIntegerField(
        default=DEFAULTS[name],
        validators=[MinValueValidator(1), MaxValueValidator(DEFAULTS[name] * 10)],
        help_text=_help(name, unit, text),
    )


def _seconds(name: str, text: str) -> models.FloatField:
    """A float in seconds, above zero, up to ten times the default."""
    return models.FloatField(
        default=DEFAULTS[name],
        validators=[positive, MaxValueValidator(DEFAULTS[name] * 10)],
        help_text=_help(name, "seconds", text),
    )


def _duration(name: str, text: str) -> models.DurationField:
    """A duration above zero, up to ten times the default."""
    return models.DurationField(
        default=DEFAULTS[name],
        validators=[positive, MaxValueValidator(DEFAULTS[name] * 10)],
        help_text=_help(name, "duration, hh:mm:ss", text),
    )
