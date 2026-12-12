"""The one settings row. Fields come from ``settings_fields``."""

from decimal import Decimal
from typing import Any

from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from launch_liftoff import conf
from launch_liftoff.conf import DEFAULTS, NOTIFY_MODES
from launch_liftoff.settings_fields import (
    _count,
    _duration,
    _help,
    _seconds,
    default_prices,
    default_sites,
    known_sites,
    valid_prices,
)
from launch_liftoff.singleton import SingletonModel


class LiftoffAdminSettings(SingletonModel):
    """Every module setting, as one field each, on one row (pk 1).

    The row is made on the first read (``load``), with each field taken from the host's
    ``LAUNCH_LIFTOFF`` dict over ``conf.DEFAULTS``. After that the row wins fully: a later
    change to the host dict is not applied. The name of each field is the setting name in
    lower case. No secret or prompt is stored here. ``conf.get`` reads the row on every call,
    so a change applies to the next watch step.
    """

    enabled = models.BooleanField(
        default=DEFAULTS["ENABLED"],
        help_text=_help("ENABLED", "yes or no", "Master switch for watching launches."),
    )
    notify = models.CharField(
        max_length=8,
        default=DEFAULTS["NOTIFY"],
        choices=[(mode, mode.capitalize()) for mode in NOTIFY_MODES],
        help_text=_help(
            "NOTIFY",
            "mode",
            "off: no frame is read and no row is written. log: rows are written, no notifier "
            "runs. live: the notifier runs.",
        ),
    )
    sites = models.JSONField(
        default=default_sites,
        validators=[known_sites],
        help_text=_help("SITES", "list of sites (youtube, x)", "Sites the module may read."),
    )

    lead = _duration("LEAD", "How long before the window start a watch may begin.")
    grace = _duration("GRACE", "How long after the window end a watch may go on.")
    close_before = _duration("CLOSE_BEFORE", "Close mode starts this long before NET.")
    close_after = _duration("CLOSE_AFTER", "Close mode ends this long after NET.")
    long_delay = _duration("LONG_DELAY", "A NET move longer than this ends the watch.")
    new_attempt_gap = _duration(
        "NEW_ATTEMPT_GAP", "A new attempt needs NET at least this long after the last row ended."
    )

    step_far = _seconds("STEP_FAR", "Time between steps when NET is far.")
    step_close = _seconds("STEP_CLOSE", "Time between steps in close mode.")
    max_frame_age = _seconds("MAX_FRAME_AGE", "The newest frame may be at most this old.")
    live_check_every = _seconds("LIVE_CHECK_EVERY", "Time between live checks during a watch.")

    max_parallel = _count("MAX_PARALLEL", "Watches that may run at once.", "watches")
    max_watch_h = _count("MAX_WATCH_H", "A watch ends after this long.", "hours")
    refusal_breaker_h = _count(
        "REFUSAL_BREAKER_H", "A site that refused is not read for this long.", "hours"
    )
    vision_errors_max = _count(
        "VISION_ERRORS_MAX", "Vision errors in a row before the watch ends.", "errors"
    )
    evidence_days = _count("EVIDENCE_DAYS", "Days to keep a confirming sheet.", "days")

    max_cost_usd = models.DecimalField(
        max_digits=12,
        decimal_places=6,  # as ``LiftoffDetection.cost_usd``, so a small cap is kept
        default=DEFAULTS["MAX_COST_USD"],
        validators=[
            MinValueValidator(Decimal(0)),
            MaxValueValidator(DEFAULTS["MAX_COST_USD"] * 10),
        ],
        help_text=_help("MAX_COST_USD", "US dollars", "Model cost cap for one watch."),
    )

    transcriber = models.CharField(
        max_length=200,
        default=DEFAULTS["TRANSCRIBER"],
        help_text=_help("TRANSCRIBER", "dotted name", "Name of the transcriber."),
    )
    prices = models.JSONField(
        default=default_prices,
        validators=[valid_prices],
        help_text=_help(
            "PRICES", "USD per million tokens, as strings", "Price of input and output by model."
        ),
    )

    class Meta:
        verbose_name = "liftoff admin settings"
        verbose_name_plural = "liftoff admin settings"

    def __str__(self) -> str:
        return "Liftoff admin settings"

    @classmethod
    def setting_fields(cls) -> list[str]:
        """Names of the setting fields: every field but the key."""
        return [f.name for f in cls._meta.concrete_fields if not f.primary_key]

    @classmethod
    def seed(cls) -> dict[str, Any]:
        """The first values of a new row: the host dict over ``conf.DEFAULTS``."""
        return {
            name: conf.to_stored(name.upper(), conf.host_value(name.upper()))
            for name in cls.setting_fields()
        }

    @classmethod
    def read(cls, field: str) -> Any:
        """Return one field with one query by pk, after the row exists. No cache."""
        query = cls.objects.filter(pk=1).values_list(field, flat=True)
        found = list(query[:1])
        if not found:
            cls.load()
            found = list(query[:1])
        return found[0]
