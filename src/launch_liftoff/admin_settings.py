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
            "PRICES",
            "USD per million tokens, as strings",
            "Price of input and output by model, and optionally of cache writes and reads.",
        ),
    )

    # The engine column and the engine numbers (build plan section 3.5). The rules engine was
    # removed, but its choice stays in the column: a change to ``choices`` is a migration, and the
    # column is dropped with the other unused ones (Tasks#1942). ``conf.engine_name`` runs
    # ``modes`` for a row that still says ``rules``.
    engine = models.CharField(
        max_length=8,
        default=DEFAULTS["ENGINE"],
        choices=[("rules", "Rules"), ("modes", "Modes")],
        help_text=_help("ENGINE", "mode", "Which engine decides a watch: rules or modes."),
    )
    countdown_opens_s = _seconds(
        "COUNTDOWN_OPENS_S", "PRE_LAUNCH turns to COUNTDOWN when NET is this near."
    )
    net_move_exit_s = _seconds(
        "NET_MOVE_EXIT_S", "COUNTDOWN turns to PRE_LAUNCH when NET moves more than this."
    )
    climb_before_s = _seconds("CLIMB_BEFORE_S", "A climb counts from this long before NET.")
    climb_after_s = _seconds("CLIMB_AFTER_S", "A climb counts until this long after NET.")
    watch_start_before_s = _seconds(
        "WATCH_START_BEFORE_S", "A watch starts when NET is less than this far away."
    )
    clock_still_s = _seconds("CLOCK_STILL_S", "A clock must stand still this long to be stopped.")
    look_every_s = _seconds("LOOK_EVERY_S", "Time between looks.")
    look_frames = _count("LOOK_FRAMES", "Frames in one look.", "frames")
    look_frame_step_s = _seconds("LOOK_FRAME_STEP_S", "Time between the frames of one look.")
    speech_window_s = _seconds("SPEECH_WINDOW_S", "The speech read covers this much time.")
    clock_read_every_s = _seconds("CLOCK_READ_EVERY_S", "Time between clock reads.")
    text_read_every_s = _seconds("TEXT_READ_EVERY_S", "Time between on-screen text reads.")
    max_looks_in_flight = _count(
        "MAX_LOOKS_IN_FLIGHT", "Looks that may be in flight at once.", "looks"
    )
    prelaunch_live_check_every_s = _seconds(
        "PRELAUNCH_LIVE_CHECK_EVERY_S", "Time between live checks in PRE_LAUNCH."
    )
    speech_chunk_s = _seconds(
        "SPEECH_CHUNK_S",
        "Time between two listens of the speech witness. A value below 1 acts as 1.",
    )
    prelaunch_net_move_end_s = _seconds(
        "PRELAUNCH_NET_MOVE_END_S", "In PRE_LAUNCH a NET move beyond this ends the watch."
    )
    in_flight_limit_s = _seconds(
        "IN_FLIGHT_LIMIT_S", "The loop runs this long after In Flight with no liftoff call."
    )
    hold_look_every_s = _seconds("HOLD_LOOK_EVERY_S", "Time between looks in HOLD.")
    event_log_days = _count("EVENT_LOG_DAYS", "Days to keep the event log.", "days")
    truth_tail_s = _seconds(
        "TRUTH_TAIL_S", "The truth tracker goes on this long after a liftoff call."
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
