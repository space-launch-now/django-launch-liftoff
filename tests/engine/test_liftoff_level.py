"""The confidence level of a liftoff row (Tasks#1968).

``high`` when two kinds of signal agree on the liftoff (the look plus a wire that is on, or plus
commentary that agrees); ``medium`` when the look alone made the call. The runs are the real
runner with scripted witnesses: no frame, no model call, no network call.
"""

from __future__ import annotations

import pytest

from launch_liftoff.engine.persist import liftoff_level
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.notify import retry_notification
from tests.engine.test_call_level import LIFTOFF, WireHarness
from tests.engine.test_commentary import SpokenLaunch, say
from tests.engine.test_end_to_end import look

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def live(liftoff_settings):
    return liftoff_settings


@pytest.mark.parametrize(
    ("wires", "verdict", "level"),
    [
        ({"light": None, "motion": None}, "", "medium"),
        ({"light": False, "motion": False}, "silent", "medium"),
        ({"light": None, "motion": None}, "disagrees", "medium"),
        ({"light": None, "motion": None}, "not_run", "medium"),
        (None, "", "medium"),
        ({"light": True, "motion": None}, "", "high"),
        ({"light": False, "motion": True}, "silent", "high"),
        ({"light": None, "motion": None}, "agrees", "high"),
        ({"light": True, "motion": True}, "agrees", "high"),
    ],
)
def test_the_level_is_high_only_when_a_wire_or_the_speech_agrees_with_the_look(
    wires, verdict, level
):
    assert liftoff_level(wires, verdict) == level


def test_the_look_alone_gives_medium_on_the_row_and_the_notice():
    harness = WireHarness(-60, rows=LIFTOFF)

    harness.run()

    assert harness.row().confidence == "medium"
    assert harness.sent[0].confidence == "medium"


def test_the_look_and_a_wire_give_high_on_the_row_and_the_notice():
    harness = WireHarness(-60, rows=LIFTOFF, wires={"motion": [(1, True)]})

    harness.run()

    assert harness.row().confidence == "high"
    assert harness.sent[0].confidence == "high"


def test_the_look_and_the_speech_give_high_on_the_row_and_the_notice():
    launch = SpokenLaunch(
        -60,
        {"look": [look(1, True), look(2, True)]},
        words=say("and liftoff of the rocket", 1),
    )

    launch.run()

    assert launch.sent[0].speech_verdict == "agrees"
    assert launch.row().confidence == "high"
    assert launch.sent[0].confidence == "high"


def test_speech_that_disagrees_leaves_the_level_medium():
    launch = SpokenLaunch(
        -60,
        {"look": [look(1, True), look(2, True)]},
        words=say("we are in a hold", 1),
    )

    launch.run()

    assert launch.sent[0].speech_verdict == "disagrees"
    assert launch.row().confidence == "medium"


def test_a_resumed_watch_gives_the_level_of_its_own_call():
    first = WireHarness(-60, stop_after=3)
    first.run()
    assert first.row().confidence in (None, "")
    LiftoffDetection.objects.update(lease_until=None)

    second = WireHarness(-27, rows=LIFTOFF, wires={"light": [(1, True)]})
    result = second.run()

    assert result.outcome == "liftoff"
    assert second.row().confidence == "high"
    assert second.sent[0].confidence == "high"


def test_a_restart_after_the_call_keeps_the_level_and_a_retry_sends_it():
    harness = WireHarness(-60, rows=LIFTOFF, wires={"light": [(1, True)]})
    harness.run()
    assert harness.row().confidence == "high"

    again = WireHarness(-20, rows=LIFTOFF)  # no wire this time: it must not change the row
    again.run()

    assert again.row().confidence == "high"
    assert retry_notification(again.row().pk, again.deps) is True
    assert again.sent[-1].confidence == "high"


def test_a_resumed_watch_counts_only_the_wires_that_it_saw_itself():
    """The wire log is in memory: a wire that pulsed before a resume is not known after it, so a
    liftoff that the resumed watch calls on the look alone reads ``medium`` (``liftoff_level``)."""
    first = WireHarness(-60, stop_after=3, wires={"light": [(-40, True)]})
    first.run()
    LiftoffDetection.objects.update(lease_until=None)

    second = WireHarness(-27, rows=LIFTOFF, wires={"light": []})
    result = second.run()

    assert result.outcome == "liftoff"
    assert second.calls()[0]["wires"] == {"light": None, "motion": None}
    assert second.row().confidence == "medium"
