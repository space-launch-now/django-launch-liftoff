from django.contrib import admin

from launch_liftoff.models import LiftoffDetection, LiftoffEvent, LiftoffSiteBreaker, LiftoffSwitch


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
