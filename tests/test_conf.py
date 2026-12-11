from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff import conf
from launch_liftoff.models import LiftoffSettings

pytestmark = pytest.mark.django_db


def test_defaults():
    assert conf.get("ENABLED") is False
    assert conf.get("NOTIFY") == "off"
    assert conf.get("SITES") == ["youtube", "x"]
    assert conf.get("LEAD") == timedelta(minutes=30)
    assert conf.get("GRACE") == timedelta(minutes=30)
    assert conf.get("STEP_FAR") == 60
    assert conf.get("STEP_CLOSE") == 15
    assert conf.get("MAX_PARALLEL") == 3
    assert conf.get("MAX_COST_USD") == Decimal("1.00")
    assert conf.get("MAX_WATCH_H") == 8
    assert conf.get("LONG_DELAY") == timedelta(hours=3)
    assert conf.get("MAX_FRAME_AGE") == 90
    assert conf.get("REFUSAL_BREAKER_H") == 6
    assert conf.get("TRANSCRIBER") == "faster_whisper"


def test_prices_follow_the_plan():
    prices = conf.get("PRICES")
    assert prices["claude-haiku-5-5"] == {"input": Decimal("0.10"), "output": Decimal("0.50")}
    assert prices["claude-sonnet-5-5"] == {"input": Decimal("2.00"), "output": Decimal("10.00")}


def test_override(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 30, "ENABLED": True}
    assert conf.get("STEP_FAR") == 30
    assert conf.get("ENABLED") is True
    assert conf.get("STEP_CLOSE") == 15


def test_unknown_name():
    with pytest.raises(KeyError):
        conf.get("NOPE")


def test_notify_mode_accepts_the_three_modes(settings):
    for mode in ("off", "log", "live"):
        settings.LAUNCH_LIFTOFF = {"NOTIFY": mode}
        assert conf.notify_mode() == mode


def test_notify_mode_rejects_junk(settings):
    settings.LAUNCH_LIFTOFF = {"NOTIFY": "yes"}
    with pytest.raises(ValueError):
        conf.notify_mode()


# --- Admin row, then dict, then DEFAULTS ----------------------------


def test_the_admin_row_beats_the_dict(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60}
    LiftoffSettings.objects.create(step_far=30)
    assert conf.get("STEP_FAR") == 30


def test_a_null_column_falls_through_to_the_dict_then_to_defaults(settings):
    LiftoffSettings.objects.create(step_far=30)  # step_close stays null
    settings.LAUNCH_LIFTOFF = {"STEP_CLOSE": 20}
    assert conf.get("STEP_CLOSE") == 20
    settings.LAUNCH_LIFTOFF = {}
    assert conf.get("STEP_CLOSE") == 15


def test_no_row_uses_the_dict(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60}
    assert conf.get("STEP_FAR") == 60


def test_no_row_and_no_dict_uses_the_defaults(settings):
    settings.LAUNCH_LIFTOFF = {}
    assert conf.get("STEP_FAR") == 60
    del settings.LAUNCH_LIFTOFF
    assert conf.get("STEP_FAR") == 60


def test_false_in_the_row_is_a_value_not_a_gap(settings):
    settings.LAUNCH_LIFTOFF = {"ENABLED": True}
    LiftoffSettings.objects.create(enabled=False)
    assert conf.get("ENABLED") is False


def test_each_call_reads_the_row_and_nothing_is_cached():
    assert conf.get("STEP_FAR") == 60
    row = LiftoffSettings.objects.create(step_far=30)
    assert conf.get("STEP_FAR") == 30
    row.step_far = 45
    row.save()
    assert conf.get("STEP_FAR") == 45
    LiftoffSettings.objects.all().delete()
    assert conf.get("STEP_FAR") == 60


def test_one_query_for_an_editable_name_and_none_for_the_others(django_assert_num_queries):
    with django_assert_num_queries(1):
        conf.get("STEP_FAR")
    with django_assert_num_queries(0):
        conf.get("TRANSCRIBER")
        conf.get("PRICES")


def test_the_row_cannot_set_the_dict_only_names():
    assert conf.DICT_ONLY == {"TRANSCRIBER", "PRICES"}
    fields = {f.name for f in LiftoffSettings._meta.get_fields() if f.name != "id"}
    assert "transcriber" not in fields and "prices" not in fields


def test_the_model_and_the_defaults_name_the_same_settings():
    """conf.get reads the column named by the lower-case setting name; none may be missing."""
    fields = {f.name for f in LiftoffSettings._meta.get_fields() if f.name != "id"}
    assert fields == {name.lower() for name in conf.DEFAULTS if name not in conf.DICT_ONLY}
    assert len(fields) == 19


def test_notify_mode_reads_the_row_and_still_rejects_junk(settings):
    settings.LAUNCH_LIFTOFF = {"NOTIFY": "off"}
    LiftoffSettings.objects.create(notify="log")
    assert conf.notify_mode() == "log"
    LiftoffSettings.objects.update(notify="bogus")
    with pytest.raises(ValueError):
        conf.notify_mode()


def test_ignore_admin_skips_the_row_inside_the_block_only(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60}
    LiftoffSettings.objects.create(step_far=30)
    with conf.ignore_admin():
        assert conf.get("STEP_FAR") == 60
    assert conf.get("STEP_FAR") == 30
