from datetime import timedelta
from decimal import Decimal

import pytest

from launch_liftoff import conf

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
