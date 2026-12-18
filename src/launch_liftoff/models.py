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
    # The model tokens of the watch and their cost at API list prices (Tasks#2040). Each column is
    # nullable with no default: the database migrates before the running watcher has this code,
    # so the old code must insert rows without them. NULL means "not recorded".
    input_tokens = models.BigIntegerField(null=True, blank=True)
    cache_write_tokens = models.BigIntegerField(null=True, blank=True)  # 5 minute and 1 hour
    cache_read_tokens = models.BigIntegerField(null=True, blank=True)
    output_tokens = models.BigIntegerField(null=True, blank=True)
    # model -> calls, the five token counts and cost_usd (text, or null with no price)
    model_usage = models.JSONField(null=True, blank=True)
    api_cost_usd = models.DecimalField(
        max_digits=12,
        decimal_places=6,
        null=True,
        blank=True,
        help_text="The tokens at API list prices (PRICES). Not a bill; never counts to the cap.",
    )
    # The model calls whose cost api_cost_usd does not fully hold.
    unpriced_calls = models.IntegerField(null=True, blank=True)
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


class CallKind(models.TextChoices):
    """The kinds of a call, shared by ``LiftoffCall`` and ``LiftoffScore``."""

    LIFTOFF = "liftoff", "Liftoff"
    HOLD = "hold", "Hold"
    SCRUB = "scrub", "Scrub"


class LiftoffWitnessEvent(models.Model):
    """One pulse of the event log, one row each (build plan section 3.5, T1).

    Replay orders by ``(frame_at, seq)``. Rows older than ``EVENT_LOG_DAYS`` are deleted by age;
    a deleted watch takes its rows with it.
    """

    detection = models.ForeignKey(
        LiftoffDetection, on_delete=models.CASCADE, related_name="witness_events"
    )
    seq = models.PositiveIntegerField()
    witness = models.CharField(max_length=24)
    kind = models.CharField(max_length=32)
    value = models.JSONField()
    frame_at = models.DateTimeField()
    arrived_at = models.DateTimeField()

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["detection", "seq"], name="liftoff_wev_det_seq_uniq")
        ]
        indexes = [
            models.Index(fields=["detection", "frame_at"], name="liftoff_wev_det_frame_idx"),
            models.Index(fields=["frame_at"], name="liftoff_wev_frame_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.witness}/{self.kind} #{self.seq} ({self.detection_id})"


class LiftoffCall(models.Model):
    """One call of one decider (build plan section 3.5, T2). Kept; never pruned."""

    class Level(models.TextChoices):
        MEDIUM = "medium", "Medium"
        HIGH = "high", "High"

    detection = models.ForeignKey(
        LiftoffDetection, on_delete=models.CASCADE, related_name="calls_made"
    )
    decider = models.CharField(max_length=32)
    kind = models.CharField(max_length=16, choices=CallKind.choices)
    called_at = models.DateTimeField()
    decided_at = models.DateTimeField()
    decided_seq = models.PositiveIntegerField()
    from_record = models.BooleanField(default=False)
    live = models.BooleanField()
    wire_light = models.BooleanField(null=True, blank=True)
    wire_motion = models.BooleanField(null=True, blank=True)
    level = models.CharField(max_length=8, choices=Level.choices, blank=True, default="")
    signals = models.JSONField(default=list, blank=True)
    event = models.ForeignKey(
        LiftoffEvent, on_delete=models.SET_NULL, null=True, blank=True, related_name="calls"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["detection", "decider", "kind", "decided_seq"],
                name="liftoff_call_decision_uniq",
            )
        ]
        indexes = [
            models.Index(fields=["detection", "kind"], name="liftoff_call_det_kind_idx"),
            models.Index(fields=["called_at"], name="liftoff_call_called_at_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.decider} {self.kind} at {self.called_at.isoformat()}"


class LiftoffTruth(models.Model):
    """One status change or NET move of Launch Library that the experiment saw (T3). Kept."""

    class Kind(models.TextChoices):
        STATUS = "status", "Status"
        NET = "net", "NET"

    launch_key = models.CharField(max_length=64)
    detection = models.ForeignKey(
        LiftoffDetection,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="truths",
    )
    kind = models.CharField(max_length=8, choices=Kind.choices)
    status_id = models.SmallIntegerField(null=True, blank=True)
    status_name = models.CharField(max_length=32, blank=True, default="")
    prev_status_id = models.SmallIntegerField(null=True, blank=True)
    net = models.DateTimeField(null=True, blank=True)
    prev_net = models.DateTimeField(null=True, blank=True)
    ll_updated_at = models.DateTimeField()
    prev_ll_updated_at = models.DateTimeField(null=True, blank=True)
    seen_at = models.DateTimeField()
    source = models.CharField(max_length=16)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        # Partial, because a null does not make two rows differ in PostgreSQL.
        constraints = [
            models.UniqueConstraint(
                fields=["launch_key", "ll_updated_at", "status_id"],
                condition=Q(kind="status"),
                name="liftoff_truth_status_uniq",
            ),
            models.UniqueConstraint(
                fields=["launch_key", "ll_updated_at", "net"],
                condition=Q(kind="net"),
                name="liftoff_truth_net_uniq",
            ),
        ]
        indexes = [
            models.Index(fields=["launch_key", "seen_at"], name="liftoff_truth_key_seen_idx")
        ]

    def __str__(self) -> str:
        return f"{self.launch_key} {self.kind} at {self.ll_updated_at.isoformat()}"


class LiftoffScore(models.Model):
    """One call or one unpaired change, scored by one version of the rule (T4). Kept."""

    class Label(models.TextChoices):
        MATCHED = "matched", "Matched"
        NOT_MATCHED = "not_matched", "Not matched"
        MISSED = "missed", "Missed"
        FALSE = "false", "False"
        FROM_RECORD = "from_record", "From record"

    detection = models.ForeignKey(LiftoffDetection, on_delete=models.CASCADE, related_name="scores")
    decider = models.CharField(max_length=32)
    call = models.ForeignKey(
        LiftoffCall, on_delete=models.CASCADE, null=True, blank=True, related_name="scores"
    )
    truth = models.ForeignKey(
        LiftoffTruth, on_delete=models.SET_NULL, null=True, blank=True, related_name="scores"
    )
    rule = models.CharField(max_length=16)
    kind = models.CharField(max_length=16, choices=CallKind.choices)
    label = models.CharField(max_length=16, choices=Label.choices)
    gap_s = models.FloatField(null=True, blank=True)
    gap_from_prev_s = models.FloatField(null=True, blank=True)
    scored_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(call__isnull=False) | Q(truth__isnull=False),
                name="liftoff_score_call_or_truth",
            ),
            models.UniqueConstraint(
                fields=["call", "rule"],
                condition=Q(call__isnull=False),
                name="liftoff_score_call_rule_uniq",
            ),
            models.UniqueConstraint(
                fields=["truth", "decider", "rule"],
                condition=Q(call__isnull=True),
                name="liftoff_score_truth_rule_uniq",
            ),
        ]
        indexes = [models.Index(fields=["detection", "decider"], name="liftoff_score_det_dec_idx")]

    def __str__(self) -> str:
        return f"{self.decider} {self.kind} {self.label} ({self.detection_id})"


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
