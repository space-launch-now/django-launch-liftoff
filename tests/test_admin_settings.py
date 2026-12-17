"""The singleton settings row: validation, the singleton, the admin and a live watch."""

from datetime import timedelta
from decimal import Decimal

import pytest
from django.contrib import admin
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import RequestFactory

from launch_liftoff import conf
from launch_liftoff.admin import ENGINE_FIELDS
from launch_liftoff.engine import hook
from launch_liftoff.engine.runner import register_modes_engine
from launch_liftoff.models import LiftoffAdminSettings, LiftoffDetection
from launch_liftoff.services import watch_launch
from tests.engine.test_runner import Harness, looks
from tests.test_replay_modes import recording, run  # noqa: F401

pytestmark = pytest.mark.django_db


@pytest.fixture
def model_admin():
    return admin.site._registry[LiftoffAdminSettings]


@pytest.fixture
def request_for_superuser():
    user = get_user_model().objects.create_superuser("root", "root@example.invalid", "x")
    request = RequestFactory().get("/")
    request.user = user
    return request


# --- The model -------------------------------------------------------


def test_the_row_is_a_singleton_with_pk_1():
    first = LiftoffAdminSettings(max_frame_age=30)
    first.save()
    assert first.pk == 1
    second = LiftoffAdminSettings(max_frame_age=40)
    second.save()
    assert second.pk == 1
    assert LiftoffAdminSettings.objects.count() == 1
    assert LiftoffAdminSettings.objects.get().max_frame_age == 40


def test_delete_is_a_no_op_and_load_returns_the_same_row():
    row = LiftoffAdminSettings.load()
    row.delete()
    assert LiftoffAdminSettings.objects.count() == 1
    assert LiftoffAdminSettings.load().pk == 1
    assert LiftoffAdminSettings.objects.count() == 1


def test_load_makes_the_row_from_the_dict_over_the_defaults(settings):
    settings.LAUNCH_LIFTOFF = {"MAX_FRAME_AGE": 60, "SITES": ["x"]}
    row = LiftoffAdminSettings.load()
    assert row.max_frame_age == 60
    assert row.sites == ["x"]
    assert row.live_check_every == conf.DEFAULTS["LIVE_CHECK_EVERY"]


GOOD_PRICES = {"m": {"input": "0.10", "output": "0.50"}}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_frame_age", 0),
        ("max_frame_age", -1),
        ("live_check_every", 0),
        ("max_frame_age", 901),  # above 10 x the default of 90
        ("max_cost_usd", Decimal("-1")),
        ("max_cost_usd", Decimal("10.01")),
        ("notify", "bogus"),
        ("sites", ["tiktok"]),
        ("sites", "youtube"),
        ("max_parallel", 0),
        ("max_parallel", 31),
        ("max_watch_h", 0),
        ("evidence_days", 0),
        ("vision_errors_max", 101),
        ("lead", timedelta(0)),
        ("grace", timedelta(hours=6)),
        ("prices", ["x"]),
        ("prices", {"m": 1}),
        ("prices", {"m": {"input": "1"}}),
        ("prices", {"m": {"input": "-1", "output": "1"}}),
        ("prices", {"m": {"input": "abc", "output": "1"}}),
        ("prices", {"m": {"input": "NaN", "output": "1"}}),
        ("prices", {"m": {"input": None, "output": "1"}}),
        ("prices", {"m": {"input": "1", "output": "1", "extra": "1"}}),
    ],
)
def test_full_clean_refuses_a_value_out_of_range(field, value):
    row = LiftoffAdminSettings(**{field: value})
    with pytest.raises(ValidationError) as caught:
        row.full_clean()
    assert field in caught.value.message_dict


def test_full_clean_accepts_the_defaults_and_the_edge_values():
    LiftoffAdminSettings().full_clean()
    LiftoffAdminSettings(
        max_frame_age=900,
        max_cost_usd=Decimal("0"),
        sites=["youtube", "x"],
        notify="live",
        prices=GOOD_PRICES,
        transcriber="a.b.C",
    ).full_clean()


def test_every_field_names_its_default_and_unit_in_the_help_text():
    for field in LiftoffAdminSettings._meta.get_fields():
        if field.name == "id":
            continue
        assert "Default:" in field.help_text and "Unit:" in field.help_text, field.name


# --- The admin -------------------------------------------------------


def form_for(model_admin, request, **data):
    return model_admin.get_form(request)(data=data)


def full_data(**overrides):
    row = LiftoffAdminSettings.load()
    data = {
        "enabled": "on" if row.enabled else "",
        "notify": row.notify,
        "sites": row.sites,
        "lead": "0:30:00",
        "grace": "0:30:00",
        "long_delay": "3:00:00",
        "new_attempt_gap": "0:15:00",
        "max_frame_age": "90",
        "live_check_every": "300",
        "max_parallel": "3",
        "max_watch_h": "8",
        "refusal_breaker_h": "6",
        "vision_errors_max": "10",
        "evidence_days": "30",
        "max_cost_usd": "1.00",
        "transcriber": "faster_whisper",
        "prices": '{"m": {"input": "0.10", "output": "0.50"}}',
    }
    data.update({name: str(getattr(row, name)) for name in ENGINE_FIELDS})
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"max_frame_age": "0"}, "max_frame_age"),
        ({"max_cost_usd": "-1"}, "max_cost_usd"),
        ({"notify": "bogus"}, "notify"),
        ({"sites": ["tiktok"]}, "sites"),
        ({"prices": '{"m": {"input": "-1", "output": "1"}}'}, "prices"),
        ({"prices": '["x"]'}, "prices"),
    ],
)
def test_the_admin_form_refuses_a_bad_value(model_admin, request_for_superuser, data, field):
    form = form_for(model_admin, request_for_superuser, **full_data(**data))
    assert not form.is_valid()
    assert field in form.errors


def test_the_admin_form_saves_a_good_row(model_admin, request_for_superuser):
    data = full_data(max_frame_age="30", notify="log", sites=["x"])
    form = model_admin.get_form(request_for_superuser)(
        data=data, instance=LiftoffAdminSettings.load()
    )
    assert form.is_valid(), form.errors
    row = form.save()
    assert (row.pk, row.max_frame_age, row.notify, row.sites) == (1, 30, "log", ["x"])
    assert row.prices == GOOD_PRICES
    assert conf.get("MAX_FRAME_AGE") == 30
    assert conf.get("PRICES") == {"m": {"input": Decimal("0.10"), "output": Decimal("0.50")}}


def test_the_form_has_the_six_groups_and_every_setting_field(model_admin, request_for_superuser):
    titles = [title for title, _ in model_admin.get_fieldsets(request_for_superuser)]
    assert titles == ["Switches", "Timing", "Limits", "Engine", "Sites", "Pricing and advanced"]
    fields = model_admin.get_form(request_for_superuser).base_fields
    assert sorted(fields) == sorted(LiftoffAdminSettings.setting_fields())
    assert len(fields) == 38


ENGINE_NUMBERS = [name for name in ENGINE_FIELDS if name != "engine"]


def test_the_engine_group_holds_the_engine_and_twenty_numbers(model_admin, request_for_superuser):
    groups = dict(model_admin.get_fieldsets(request_for_superuser))
    assert tuple(groups["Engine"]["fields"]) == ENGINE_FIELDS
    assert len(ENGINE_NUMBERS) == 20


@pytest.mark.parametrize("name", ENGINE_NUMBERS)
@pytest.mark.parametrize("kind", ["zero", "above_ten_times"])
def test_the_form_refuses_zero_and_above_ten_times_the_default(
    model_admin, request_for_superuser, name, kind
):
    default = conf.DEFAULTS[name.upper()]
    value = 0 if kind == "zero" else default * 10 + 1
    form = form_for(model_admin, request_for_superuser, **full_data(**{name: str(value)}))
    assert not form.is_valid()
    assert name in form.errors


@pytest.mark.parametrize("name", ENGINE_NUMBERS)
def test_the_form_accepts_ten_times_the_default(model_admin, request_for_superuser, name):
    value = conf.DEFAULTS[name.upper()] * 10
    form = form_for(model_admin, request_for_superuser, **full_data(**{name: str(value)}))
    assert form.is_valid(), form.errors


def test_the_form_refuses_an_engine_that_is_not_listed(model_admin, request_for_superuser):
    form = form_for(model_admin, request_for_superuser, **full_data(engine="fast"))
    assert not form.is_valid()
    assert "engine" in form.errors


DROPPED = ("close_before", "close_after", "step_far", "step_close")


def test_the_form_has_none_of_the_four_dropped_settings(model_admin, request_for_superuser):
    fields = model_admin.get_form(request_for_superuser).base_fields
    shown = {
        name
        for _, group in model_admin.get_fieldsets(request_for_superuser)
        for name in group["fields"]
    }
    assert not set(DROPPED) & (set(fields) | shown | set(LiftoffAdminSettings.setting_fields()))


def test_the_form_without_the_four_fields_renders_and_saves(model_admin, request_for_superuser):
    form = model_admin.get_form(request_for_superuser)(instance=LiftoffAdminSettings.load())
    html = form.as_p()
    assert 'name="max_frame_age"' in html
    assert not any(f'name="{name}"' in html for name in DROPPED)
    saved = model_admin.get_form(request_for_superuser)(
        data=full_data(lead="0:20:00"), instance=LiftoffAdminSettings.load()
    )
    assert saved.is_valid(), saved.errors
    assert saved.save().lead == timedelta(minutes=20)


def test_the_form_refuses_the_removed_rules_engine(model_admin, request_for_superuser):
    form = form_for(model_admin, request_for_superuser, **full_data(engine="rules"))
    assert not form.is_valid()
    assert "engine" in form.errors


def test_the_admin_has_no_add_and_no_delete_permission(model_admin, request_for_superuser):
    assert model_admin.has_add_permission(request_for_superuser) is False
    LiftoffAdminSettings.load()
    assert model_admin.has_add_permission(request_for_superuser) is False
    row = LiftoffAdminSettings.load()
    assert model_admin.has_delete_permission(request_for_superuser) is False
    assert model_admin.has_delete_permission(request_for_superuser, row) is False
    assert "delete_selected" not in model_admin.get_actions(request_for_superuser)


def test_opening_the_changelist_makes_the_row(model_admin, request_for_superuser, monkeypatch):
    # The page itself needs URLs; the parent view is stubbed, the row is what is checked.
    monkeypatch.setattr(admin.ModelAdmin, "changelist_view", lambda *args, **kwargs: None)
    assert not LiftoffAdminSettings.objects.exists()
    model_admin.changelist_view(request_for_superuser)
    assert LiftoffAdminSettings.objects.count() == 1


# --- Used by the module ----------------------------------------------


def run_modes(harness):
    register_modes_engine(witnesses=harness.witnesses)
    return watch_launch(
        harness.spec,
        harness.deps,
        clock=harness.clock,
        sleep=harness.sleep,
        stop=harness.stop,
    )


@pytest.fixture
def clean_registry():
    hook.unregister_engine("modes")
    yield
    hook.unregister_engine("modes")


def test_a_running_watch_uses_the_notify_mode_changed_in_the_row_between_steps(
    liftoff_settings, clean_registry
):
    liftoff_settings(NOTIFY="log")
    changed = []

    def admin_changes_the_mode(harness):
        if not changed:  # after the first step, an admin changes the mode
            LiftoffAdminSettings.objects.filter(pk=1).update(notify="live")
            changed.append(True)

    harness = Harness(
        -60, rows=looks((-5, False), (1, True), (2, True)), on_sleep=admin_changes_the_mode
    )
    result = run_modes(harness)

    assert result.outcome == "liftoff"
    assert [n.kind for n in harness.sent] == ["liftoff"]  # sent by the notifier: the new mode
    assert LiftoffDetection.objects.get().notified_at is not None


def test_the_row_beats_the_dict_in_a_watch_too(liftoff_settings, clean_registry):
    liftoff_settings(NOTIFY="live")
    LiftoffAdminSettings.load()
    LiftoffAdminSettings.objects.filter(pk=1).update(notify="off")
    harness = Harness(-60, rows=looks((-5, False), (1, True), (2, True)))
    result = run_modes(harness)
    assert result.outcome is None
    assert LiftoffDetection.objects.count() == 0
    assert harness.sent == []


def test_the_replay_override_wins_over_the_row(recording):  # noqa: F811
    directory = recording
    LiftoffAdminSettings.load()
    LiftoffAdminSettings.objects.filter(pk=1).update(
        enabled=False, notify="off", max_frame_age=1, max_cost_usd=0
    )
    text = run(directory, "--keep", "--notify", "live")
    assert "notification: liftoff" in text
    assert LiftoffDetection.objects.get(launch_key="replay").outcome == "liftoff"
    assert conf.get("NOTIFY") == "off"  # the row is back in force after the command
