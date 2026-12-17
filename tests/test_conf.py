from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff import conf
from launch_liftoff.models import LiftoffAdminSettings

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
    keys = ("input", "output", "cache_write_5m", "cache_write_1h", "cache_read")
    for model, rates in (
        ("claude-haiku-5-5", ("0.10", "0.50", "0.125", "0.20", "0.01")),
        ("claude-sonnet-5-5", ("2.00", "10.00", "2.50", "4.00", "0.10")),
    ):
        assert prices[model] == dict(zip(keys, map(Decimal, rates), strict=True))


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
        LiftoffAdminSettings.objects.all().delete()  # the row wins, so make it again
        settings.LAUNCH_LIFTOFF = {"NOTIFY": mode}
        assert conf.notify_mode() == mode


def test_notify_mode_rejects_junk(settings):
    settings.LAUNCH_LIFTOFF = {"NOTIFY": "yes"}
    with pytest.raises(ValueError):
        conf.notify_mode()


# --- The row, made from the dict over DEFAULTS --------------------------


def test_the_row_is_seeded_from_the_dict(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60, "STEP_CLOSE": 20}
    assert not LiftoffAdminSettings.objects.exists()
    assert conf.get("STEP_FAR") == 60
    row = LiftoffAdminSettings.objects.get()
    assert (row.pk, row.step_far, row.step_close) == (1, 60, 20)


def test_the_dict_value_is_what_the_row_holds_for_a_non_default_key(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 75}
    assert conf.get("STEP_FAR") == 75
    assert LiftoffAdminSettings.objects.get().step_far == 75


def test_with_no_dict_key_the_row_holds_the_defaults(settings):
    settings.LAUNCH_LIFTOFF = {}
    conf.get("ENABLED")
    row = LiftoffAdminSettings.objects.get()
    for name, default in conf.DEFAULTS.items():
        if name == "PRICES":
            assert row.prices == conf.prices_to_json(default)
        else:
            assert getattr(row, name.lower()) == default, name


def test_no_dict_at_all_uses_the_defaults(settings):
    del settings.LAUNCH_LIFTOFF
    assert conf.get("STEP_FAR") == 60


def test_an_admin_edit_wins_over_the_dict_and_a_later_dict_change_is_not_applied(settings):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60}
    conf.get("STEP_FAR")  # makes the row
    LiftoffAdminSettings.objects.filter(pk=1).update(step_far=30)
    assert conf.get("STEP_FAR") == 30
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 90}  # the host changes the dict after the row exists
    assert conf.get("STEP_FAR") == 30
    LiftoffAdminSettings.objects.all().delete()  # only a new row reads the dict again
    assert conf.get("STEP_FAR") == 90


def test_false_in_the_row_is_a_value(settings):
    settings.LAUNCH_LIFTOFF = {"ENABLED": True}
    conf.get("ENABLED")
    LiftoffAdminSettings.objects.filter(pk=1).update(enabled=False)
    assert conf.get("ENABLED") is False


def test_each_call_reads_the_row_and_nothing_is_cached():
    assert conf.get("STEP_FAR") == 60
    row = LiftoffAdminSettings.load()
    row.step_far = 45
    row.save()
    assert conf.get("STEP_FAR") == 45


def test_one_query_per_call_once_the_row_exists(django_assert_num_queries):
    LiftoffAdminSettings.load()
    with django_assert_num_queries(1):
        conf.get("STEP_FAR")
    with django_assert_num_queries(1):
        conf.get("TRANSCRIBER")
    with django_assert_num_queries(1):
        conf.get("PRICES")


def test_prices_come_back_as_decimals_from_json_strings(settings):
    settings.LAUNCH_LIFTOFF = {"PRICES": {"m": {"input": Decimal("1.5"), "output": 2}}}
    assert conf.get("PRICES") == {"m": {"input": Decimal("1.5"), "output": Decimal("2")}}
    assert LiftoffAdminSettings.objects.get().prices == {"m": {"input": "1.5", "output": "2"}}


def test_the_model_and_the_defaults_name_the_same_settings():
    fields = {f.name for f in LiftoffAdminSettings._meta.get_fields() if f.name != "id"}
    assert fields == {name.lower() for name in conf.DEFAULTS}
    assert len(fields) == 42


def test_no_field_can_be_null():
    for field in LiftoffAdminSettings._meta.get_fields():
        assert not getattr(field, "null", False), field.name


def test_notify_mode_reads_the_row_and_still_rejects_junk(settings):
    settings.LAUNCH_LIFTOFF = {"NOTIFY": "off"}
    row = LiftoffAdminSettings.load()
    row.notify = "log"
    row.save()
    assert conf.notify_mode() == "log"
    LiftoffAdminSettings.objects.update(notify="bogus")
    with pytest.raises(ValueError):
        conf.notify_mode()


def test_ignore_admin_reads_the_dict_and_never_touches_the_row(settings, django_assert_num_queries):
    settings.LAUNCH_LIFTOFF = {"STEP_FAR": 60}
    with django_assert_num_queries(0), conf.ignore_admin():
        assert conf.get("STEP_FAR") == 60
        assert conf.get("PRICES")["claude-haiku-5-5"]["input"] == Decimal("0.10")
    assert not LiftoffAdminSettings.objects.exists()
    LiftoffAdminSettings.load()
    LiftoffAdminSettings.objects.filter(pk=1).update(step_far=30)
    with conf.ignore_admin():
        assert conf.get("STEP_FAR") == 60
    assert conf.get("STEP_FAR") == 30
