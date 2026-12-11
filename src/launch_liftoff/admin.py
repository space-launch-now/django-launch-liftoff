from django import forms
from django.contrib import admin

from launch_liftoff.conf import SITES
from launch_liftoff.models import (
    LiftoffDetection,
    LiftoffEvent,
    LiftoffSettings,
    LiftoffSiteBreaker,
    LiftoffSwitch,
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
    )
    list_filter = ("state", "outcome", "confidence")
    search_fields = ("launch_key",)
    readonly_fields = ("evidence_sheet",)
    inlines = [LiftoffEventInline]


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


@admin.register(LiftoffSwitch)
class LiftoffSwitchAdmin(admin.ModelAdmin):
    list_display = ("launch_key", "enabled", "reason", "set_by", "set_at")
    list_filter = ("enabled",)
    search_fields = ("launch_key",)


@admin.register(LiftoffSiteBreaker)
class LiftoffSiteBreakerAdmin(admin.ModelAdmin):
    list_display = ("site", "until", "reason", "notified_at", "notify_error")


class LiftoffSettingsForm(forms.ModelForm):
    """Pick SITES from a list. No pick means: use the host setting."""

    sites = forms.MultipleChoiceField(
        required=False,
        choices=[(site, site) for site in SITES],
        widget=forms.CheckboxSelectMultiple,
        help_text=LiftoffSettings._meta.get_field("sites").help_text,
    )

    class Meta:
        model = LiftoffSettings
        fields = [f.name for f in LiftoffSettings._meta.get_fields() if f.name != "id"]

    def clean_sites(self):
        return self.cleaned_data["sites"] or None


@admin.register(LiftoffSettings)
class LiftoffSettingsAdmin(admin.ModelAdmin):
    """The one settings row. An empty field falls through to the host setting, then the default."""

    form = LiftoffSettingsForm
    list_display = ("__str__", "enabled", "notify", "sites")
    fieldsets = (
        (
            "Switches",
            {
                "description": (
                    "An empty field means: use the LAUNCH_LIFTOFF value in the host settings, "
                    "then the default. A change applies to the next watch step."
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
        ("Sites", {"fields": ("sites",)}),
    )

    def has_add_permission(self, request):
        return not LiftoffSettings.objects.exists()

    def has_delete_permission(self, request, obj=None):
        return False
