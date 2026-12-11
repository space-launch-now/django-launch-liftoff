from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import Q

from launch_liftoff import conf
from launch_liftoff.conf import DEFAULTS, NOTIFY_MODES, SITES
from launch_liftoff.singleton import SingletonModel


def positive(value) -> None:
    """Reject zero and below. Used for every duration and every seconds value."""
    zero = timedelta(0) if isinstance(value, timedelta) else 0
    if value <= zero:
        raise ValidationError("Must be greater than zero.")


def known_sites(value) -> None:
    """Reject a SITES value that is not a list of known sites."""
    if not isinstance(value, list) or not all(site in SITES for site in value):
        raise ValidationError(f"Must be a list of sites from {list(SITES)}.")


class LiftoffDetection(models.Model):
    """One row per launch attempt (plan section 5)."""

    class State(models.TextChoices):
        WATCHING = "watching", "Watching"
        DONE = "done", "Done"

    class Outcome(models.TextChoices):
        LIFTOFF = "liftoff", "Liftoff"
        SCRUB = "scrub", "Scrub"
        WINDOW_CLOSED = "window_closed", "Window closed"
        STREAM_ENDED = "stream_ended", "Stream ended"
        STREAM_REFUSED = "stream_refused", "Stream refused"
        NOT_LIVE = "not_live", "Not live"
        NET_MOVED = "net_moved", "NET moved"
        HOST_CLOSED = "host_closed", "Host closed"
        DISABLED = "disabled", "Disabled"
        BUDGET = "budget", "Budget"
        TIMEOUT = "timeout", "Timeout"
        VISION_FAILED = "vision_failed", "Vision failed"

    class Confidence(models.TextChoices):
        HIGH = "high", "High"
        MEDIUM = "medium", "Medium"

    launch_key = models.CharField(max_length=64)
    attempt = models.SmallIntegerField(default=1)
    state = models.CharField(max_length=16, choices=State.choices, default=State.WATCHING)
    outcome = models.CharField(max_length=24, choices=Outcome.choices, null=True, blank=True)  # noqa: DJ001
    confidence = models.CharField(max_length=8, choices=Confidence.choices, null=True, blank=True)  # noqa: DJ001
    started_at = models.DateTimeField()
    ended_at = models.DateTimeField(null=True, blank=True)
    last_step_at = models.DateTimeField(null=True, blank=True)
    lease_until = models.DateTimeField(null=True, blank=True)
    event_seen_at = models.DateTimeField(null=True, blank=True)
    lag_s = models.FloatField(null=True, blank=True)
    stream_kind = models.CharField(max_length=16, blank=True, default="")
    stream_url = models.CharField(max_length=500, blank=True, default="")
    progress = models.JSONField(default=dict, blank=True)
    evidence = models.JSONField(default=list, blank=True)
    evidence_sheet = models.BinaryField(null=True, blank=True)
    calls = models.IntegerField(default=0)
    cost_usd = models.DecimalField(max_digits=10, decimal_places=6, default=0)
    notify_claimed_at = models.DateTimeField(null=True, blank=True)
    notified_at = models.DateTimeField(null=True, blank=True)
    notify_kind = models.CharField(max_length=16, blank=True, default="")
    notify_error = models.TextField(blank=True, default="")

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["launch_key", "attempt"], name="liftoff_unique_launch_attempt"
            ),
            models.UniqueConstraint(
                fields=["launch_key"],
                condition=Q(state="watching"),
                name="liftoff_one_watching_per_launch",
            ),
        ]
        indexes = [
            models.Index(fields=["state", "lease_until"], name="liftoff_state_lease_idx"),
            models.Index(fields=["launch_key"], name="liftoff_launch_key_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.launch_key} #{self.attempt} {self.state} {self.outcome or ''}".strip()


class LiftoffEvent(models.Model):
    """One episode seen during a watch. A hold is the only kind so far.

    A hold never ends the watch and never sets an outcome. Its notification is claimed
    on this row, so it is sent at most once per episode.
    """

    class Kind(models.TextChoices):
        HOLD = "hold", "Hold"

    detection = models.ForeignKey(LiftoffDetection, on_delete=models.CASCADE, related_name="events")
    kind = models.CharField(max_length=16, choices=Kind.choices)
    clock_value = models.CharField(max_length=32, blank=True, default="")
    first_seen_at = models.DateTimeField()
    resolved_at = models.DateTimeField(null=True, blank=True)
    notify_claimed_at = models.DateTimeField(null=True, blank=True)
    notified_at = models.DateTimeField(null=True, blank=True)
    notify_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["detection", "kind"], name="liftoff_event_det_kind_idx")]

    def __str__(self) -> str:
        return f"{self.kind} {self.clock_value} ({self.detection_id})"


class LiftoffSwitch(models.Model):
    """A per-launch off switch (plan section 5). enabled=False means never watch."""

    launch_key = models.CharField(max_length=64, unique=True)
    enabled = models.BooleanField(default=True)
    reason = models.TextField(blank=True, default="")
    set_by = models.CharField(max_length=100, blank=True, default="")
    set_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"{self.launch_key} {'on' if self.enabled else 'off'}"


class LiftoffSiteBreaker(models.Model):
    """The refusal breaker for one site (plan section 8.4).

    After a refusal the module reads nothing from the site until ``until``. The staff
    notification for the period is claimed on this row, so it goes once per site per period.
    """

    site = models.CharField(max_length=16, unique=True)
    until = models.DateTimeField()
    reason = models.TextField(blank=True, default="")
    notify_claimed_at = models.DateTimeField(null=True, blank=True)
    notified_at = models.DateTimeField(null=True, blank=True)
    notify_error = models.TextField(blank=True, default="")

    def __str__(self) -> str:
        return f"{self.site} until {self.until.isoformat()}"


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
    return list(DEFAULTS["SITES"])


def default_prices() -> dict[str, dict[str, str]]:
    return conf.prices_to_json(DEFAULTS["PRICES"])


def _help(name: str, unit: str, text: str) -> str:
    """Help text that names the default (from ``conf.DEFAULTS``) and the unit."""
    default = default_prices() if name == "PRICES" else DEFAULTS[name]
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
    def seed(cls) -> dict[str, Any]:
        """The first values of a new row: the host dict over ``conf.DEFAULTS``."""
        values = {}
        for field in cls._meta.get_fields():
            if field.name == "id":
                continue
            value = conf.host_value(field.name.upper())
            if field.name == "prices":
                value = conf.prices_to_json(value)
            elif field.name == "sites":
                value = list(value)
            values[field.name] = value
        return values

    @classmethod
    def load(cls):
        """Return the row. A missing row is made from the host dict over ``conf.DEFAULTS``."""
        row, _ = cls.objects.get_or_create(pk=1, defaults=cls.seed())
        return row

    @classmethod
    def read(cls, field: str) -> Any:
        """Return one field with one query by pk, after the row exists. No cache."""
        query = cls.objects.filter(pk=1).values_list(field, flat=True)
        found = list(query[:1])
        if not found:
            cls.load()
            found = list(query[:1])
        return found[0]
