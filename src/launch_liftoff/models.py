from django.db import models
from django.db.models import Q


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


# Imported last so Django registers the model under this app.
from launch_liftoff.admin_settings import LiftoffAdminSettings  # noqa: E402,F401
