from django import forms
from django.contrib import admin

from launch_liftoff.conf import SITES
from launch_liftoff.models import (
    LiftoffAdminSettings,
    LiftoffCall,
    LiftoffDetection,
    LiftoffEvent,
    LiftoffSiteBreaker,
    LiftoffSwitch,
    LiftoffWitnessEvent,
)
from launch_liftoff.notify import is_replay

ENGINE_FIELDS = (
    "engine",
    "countdown_opens_s",
    "net_move_exit_s",
    "climb_before_s",
    "climb_after_s",
    "watch_start_before_s",
    "clock_still_s",
    "look_every_s",
    "look_frames",
    "look_frame_step_s",
    "hold_look_every_s",
    "speech_window_s",
    "clock_read_every_s",
    "text_read_every_s",
    "max_looks_in_flight",
    "in_flight_limit_s",
    "prelaunch_live_check_every_s",
    "speech_chunk_s",
    "prelaunch_net_move_end_s",
    "event_log_days",
    "truth_tail_s",
)


class LiftoffEventInline(admin.TabularInline):
    model = LiftoffEvent
    extra = 0
    readonly_fields = ("created_at",)


@admin.register(LiftoffDetection)
class LiftoffDetectionAdmin(admin.ModelAdmin):
    list_display = (
        "launch_key",
        "attempt",
        "state",
        "outcome",
        "confidence",
        "started_at",
        "ended_at",
        "notified_at",
        "notify_error",
        "replay",
    )
    list_filter = ("state", "outcome", "confidence")
    search_fields = ("launch_key",)
    readonly_fields = (
        "evidence_sheet",
        "input_tokens",
        "cache_write_tokens",
        "cache_read_tokens",
        "output_tokens",
        "model_usage",
        "api_cost_usd",
        "unpriced_calls",
    )
    inlines = [LiftoffEventInline]

    @admin.display(boolean=True, description="replay")
    def replay(self, obj: LiftoffDetection) -> bool:
        """True for the row of a recording (``liftoff_replay --keep``), not a live watch."""
        return is_replay(obj)

    def get_queryset(self, request):
        queryset = super().get_queryset(request)
        # The list does not show the film strip (up to 900 kB a row); the change form does.
        return (
            queryset.defer("evidence_sheet")
            if request.resolver_match.url_name.endswith("_changelist")
            else queryset
        )


@admin.register(LiftoffEvent)
class LiftoffEventAdmin(admin.ModelAdmin):
    list_display = (
        "detection",
        "kind",
        "clock_value",
        "first_seen_at",
        "resolved_at",
        "notified_at",
    )
    list_filter = ("kind",)


class ReadOnlyAdmin(admin.ModelAdmin):
    """A list to look at, never to change: the rows come from the runner."""

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(LiftoffWitnessEvent)
class LiftoffWitnessEventAdmin(ReadOnlyAdmin):
    list_display = ("detection", "seq", "witness", "kind", "frame_at", "arrived_at")
    list_filter = ("witness", "kind")
    list_select_related = ("detection",)
    show_full_result_count = False  # the table is large; a count would scan it
    ordering = ("-frame_at", "-seq")


@admin.register(LiftoffCall)
class LiftoffCallAdmin(ReadOnlyAdmin):
    list_display = (
        "detection",
        "decider",
        "kind",
        "live",
        "called_at",
        "decided_at",
        "decided_seq",
        "from_record",
        "wire_light",
        "wire_motion",
        "level",
    )
    list_filter = ("kind", "live", "decider", "from_record")
    list_select_related = ("detection",)
    ordering = ("-called_at",)


@admin.register(LiftoffSwitch)
class LiftoffSwitchAdmin(admin.ModelAdmin):
    list_display = ("launch_key", "enabled", "reason", "set_by", "set_at")
    list_filter = ("enabled",)
    search_fields = ("launch_key",)


@admin.register(LiftoffSiteBreaker)
class LiftoffSiteBreakerAdmin(admin.ModelAdmin):
    list_display = ("site", "until", "reason", "notified_at", "notify_error")


class LiftoffAdminSettingsForm(forms.ModelForm):
    """Pick SITES from a list."""

    sites = forms.MultipleChoiceField(
        required=False,
        choices=[(site, site) for site in SITES],
        widget=forms.CheckboxSelectMultiple,
        help_text=LiftoffAdminSettings._meta.get_field("sites").help_text,
    )

    class Meta:
        model = LiftoffAdminSettings
        fields = LiftoffAdminSettings.setting_fields()


@admin.register(LiftoffAdminSettings)
class LiftoffAdminSettingsAdmin(admin.ModelAdmin):
    """The one settings row. It is made on first read; it cannot be added or deleted here."""

    form = LiftoffAdminSettingsForm
    list_display = ("__str__", "enabled", "notify", "sites")
    fieldsets = (
        (
            "Switches",
            {
                "description": (
                    "The row was made on first read from the LAUNCH_LIFTOFF dict in the host "
                    "settings. It now wins: a later change to that dict is not applied. A "
                    "change here applies to the next watch step."
                ),
                "fields": ("enabled", "notify"),
            },
        ),
        (
            "Timing",
            {
                "fields": (
                    "lead",
                    "grace",
                    "close_before",
                    "close_after",
                    "long_delay",
                    "new_attempt_gap",
                    "step_far",
                    "step_close",
                    "max_frame_age",
                    "live_check_every",
                )
            },
        ),
        (
            "Limits",
            {
                "fields": (
                    "max_parallel",
                    "max_watch_h",
                    "refusal_breaker_h",
                    "vision_errors_max",
                    "evidence_days",
                    "max_cost_usd",
                )
            },
        ),
        (
            "Engine",
            {
                "description": (
                    "ENGINE names the engine (only modes exists). The numbers are read once, when "
                    "a watch starts: a change applies to the next watch, not to one in progress."
                ),
                "fields": ENGINE_FIELDS,
            },
        ),
        ("Sites", {"fields": ("sites",)}),
        ("Pricing and advanced", {"fields": ("prices", "transcriber")}),
    )

    def changelist_view(self, request, extra_context=None):
        LiftoffAdminSettings.load()  # make sure the row exists when the list opens
        return super().changelist_view(request, extra_context)

    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
