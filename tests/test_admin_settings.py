"""The admin-editable settings row: validation, the singleton, the admin and a live watch."""

from datetime import timedelta
from decimal import Decimal

import pytest
from django.contrib import admin
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import RequestFactory

from launch_liftoff import conf
from launch_liftoff.models import LiftoffDetection, LiftoffSettings
from launch_liftoff.services import watch_launch
from tests.scenario import Rig, timeline
from tests.test_replay import BACKEND, recording, run  # noqa: F401

pytestmark = pytest.mark.django_db


@pytest.fixture
def model_admin():
    return admin.site._registry[LiftoffSettings]


@pytest.fixture
def request_for_superuser():
    user = get_user_model().objects.create_superuser("root", "root@example.invalid", "x")
    request = RequestFactory().get("/")
    request.user = user
    return request


# --- The model -------------------------------------------------------


def test_the_row_is_a_singleton_with_pk_1():
    first = LiftoffSettings.objects.create(step_far=30)
    assert first.pk == 1
    second = LiftoffSettings(step_far=40)
    second.save()
    assert second.pk == 1
    assert LiftoffSettings.objects.count() == 1
    assert LiftoffSettings.objects.get().step_far == 40


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_far", 0),
        ("step_far", -1),
        ("step_close", 0),
        ("max_frame_age", 0),
        ("live_check_every", 0),
        ("step_far", 601),  # above 10 x the default of 60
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
    ],
)
def test_full_clean_refuses_a_value_out_of_range(field, value):
    row = LiftoffSettings(**{field: value})
    with pytest.raises(ValidationError) as caught:
        row.full_clean()
    assert field in caught.value.message_dict


def test_full_clean_accepts_a_row_with_every_column_empty_and_the_edge_values():
    LiftoffSettings().full_clean()
    LiftoffSettings(
        step_far=600, max_cost_usd=Decimal("0"), sites=["youtube", "x"], notify="live"
    ).full_clean()


def test_every_field_names_its_default_and_unit_in_the_help_text():
    for field in LiftoffSettings._meta.get_fields():
        if field.name == "id":
            continue
        assert "Default:" in field.help_text and "Unit:" in field.help_text, field.name


# --- The admin -------------------------------------------------------


def form_for(model_admin, request, **data):
    return model_admin.get_form(request)(data=data)


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"step_far": "0"}, "step_far"),
        ({"max_cost_usd": "-1"}, "max_cost_usd"),
        ({"notify": "bogus"}, "notify"),
        ({"sites": ["tiktok"]}, "sites"),
    ],
)
def test_the_admin_form_refuses_a_bad_value(model_admin, request_for_superuser, data, field):
    form = form_for(model_admin, request_for_superuser, **data)
    assert not form.is_valid()
    assert field in form.errors


def test_the_admin_form_saves_a_good_row_and_an_empty_sites_pick_means_null(
    model_admin, request_for_superuser
):
    form = form_for(model_admin, request_for_superuser, step_far="30", notify="log", sites=["x"])
    assert form.is_valid(), form.errors
    row = form.save()
    assert (row.step_far, row.notify, row.sites) == (30, "log", ["x"])
    cleared = form_for(model_admin, request_for_superuser, step_far="30")
    assert cleared.is_valid()
    assert cleared.cleaned_data["sites"] is None


def test_the_form_has_the_four_groups_and_all_nineteen_fields(model_admin, request_for_superuser):
    titles = [title for title, _ in model_admin.get_fieldsets(request_for_superuser)]
    assert titles == ["Switches", "Timing", "Limits", "Sites"]
    assert len(model_admin.get_form(request_for_superuser).base_fields) == 19


def test_the_admin_adds_one_row_and_never_a_second(model_admin, request_for_superuser):
    assert model_admin.has_add_permission(request_for_superuser) is True
    LiftoffSettings.objects.create()
    assert model_admin.has_add_permission(request_for_superuser) is False


def test_the_admin_never_deletes(model_admin, request_for_superuser):
    row = LiftoffSettings.objects.create()
    assert model_admin.has_delete_permission(request_for_superuser) is False
    assert model_admin.has_delete_permission(request_for_superuser, row) is False
    assert "delete_selected" not in model_admin.get_actions(request_for_superuser)


# --- Used by the module ----------------------------------------------


def test_a_running_watch_uses_the_notify_mode_changed_in_the_row_between_steps(liftoff_settings):
    liftoff_settings(NOTIFY="log")
    rig = Rig(timeline())
    sleeps = []

    def sleep(seconds):
        rig.sleep(seconds)
        sleeps.append(seconds)
        if len(sleeps) == 1:  # after the first step, an admin changes the mode
            LiftoffSettings.objects.create(notify="live")

    spec = rig.spec()
    result = watch_launch(lambda: spec, rig.deps, clock=rig.clock, sleep=sleep)

    assert result.outcome == "liftoff"
    assert rig.kinds == ["liftoff"]  # sent by the notifier, so the new mode was used
    assert LiftoffDetection.objects.get().notified_at is not None


def test_the_row_beats_the_dict_in_a_watch_too(liftoff_settings):
    liftoff_settings(NOTIFY="live")
    LiftoffSettings.objects.create(notify="off")
    rig = Rig(timeline())
    result = rig.watch()
    assert result.outcome is None and result.steps == 1
    assert LiftoffDetection.objects.count() == 0


def test_the_replay_override_wins_over_the_row(recording):  # noqa: F811
    directory, _, _ = recording
    LiftoffSettings.objects.create(enabled=False, notify="off", step_far=1, max_cost_usd=0)
    text = run(directory, "--backend", BACKEND, "--keep", "--notify", "live")
    assert "notification: liftoff" in text
    assert LiftoffDetection.objects.get(launch_key="replay").outcome == "liftoff"
    assert conf.get("NOTIFY") == "off"  # the row is back in force after the command
