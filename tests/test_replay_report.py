"""The one summary message of a replay (``--post``), and the host poster that gets it.

Every name, time and event line here is made up. The event files are built by hand in
``tmp_path`` and replayed through a small test tree: a look pulse says which call it brings.
"""

from __future__ import annotations

import io
import subprocess
from importlib import metadata

import pytest
from django.core.management import CommandError, call_command
from django.db import OperationalError

from launch_liftoff import conf, replay_report, replay_runs, replay_version
from launch_liftoff.engine.actions import Call, EndWatch
from launch_liftoff.engine.eventlog import EngineParts
from launch_liftoff.engine.pulses import to_json
from launch_liftoff.models import LiftoffDetection
from launch_liftoff.replay_report import ReplayCall, ReplayReport
from tests.engine.builders import pulse, script
from tests.engine.test_eventlog import _engine_with
from tests.helpers import POSTER, at, detection, fake_poster, posted

ENGINE = "tests.test_replay_report:say_engine"
SENTINEL = "SENTINEL-PULSE-VALUE"


def broken_poster(report: ReplayReport) -> None:
    raise RuntimeError("no route")


def _say_tree(window, mode, params):
    """A look pulse brings the call it names (``say``), or ends the watch (``end``). The call
    detail holds the sentinel: it must never leave the module."""
    actions = []
    for event in window:
        value = event.pulse.value
        if value.get("say") == "end":
            actions.append(EndWatch("net_moved"))
        elif "say" in value:
            detail = {"level": value.get("level"), "why": SENTINEL}
            actions.append(Call(value["say"], event.pulse.frame_at, ("speech",), detail))
    return actions


def say_engine() -> EngineParts:
    return _engine_with(_say_tree)


def said(second: float, say: str | None = None, **extra):
    value = {"heard": SENTINEL, **extra}
    if say is not None:
        value["say"] = say
    return pulse("look", "look", value, at(second))


def events_file(tmp_path, *pulses, name="run.jsonl"):
    path = tmp_path / name
    path.write_text("".join(to_json(e) + "\n" for e in script(*pulses)), encoding="utf-8")
    return path


def run(path, *args, engine=ENGINE):
    out, err = io.StringIO(), io.StringIO()
    call_command(
        "liftoff_replay_events", str(path), "--engine", engine, *args, stdout=out, stderr=err
    )
    return out.getvalue(), err.getvalue()


@pytest.fixture(autouse=True)
def forget_posts():
    posted.clear()


# --- a) one post, with the three parts, the link and no pulse value ------------------------------


@pytest.mark.django_db
def test_post_hands_one_report_to_the_host_poster(tmp_path, poster):
    row = detection(calls=[("hold", 10)])
    path = events_file(tmp_path, said(10, "hold"), said(20, "liftoff"))

    out, err = run(path, "--post", "--detection", str(row.pk), "--name", "Test Rocket")

    (report,) = posted
    message = report.message("https://grafana.invalid/")
    lines = message.splitlines()
    assert lines[0] == "TEST (replay) Replay summary: Test Rocket (attempt 1)"
    assert [x for x in lines if x.startswith(("Run", "Summary", "Analysis"))] == [
        "Run",
        "Summary (times are UTC, 2026-12-20)",
        "Analysis",
    ]
    assert f"detection: {row.pk}" in lines
    assert f"module: {replay_version.module_version()}" in lines
    assert f"link: https://grafana.invalid/d/sln-liftoff-run?var-run={row.pk}" in lines
    assert "- hold at 14:00:10 (signals speech)" in lines
    assert "- liftoff at 14:00:20 (signals speech)" in lines
    assert "final mode: COUNTDOWN" in lines
    assert "events read: 2" in lines
    assert "events dropped as late: 0" in lines
    assert SENTINEL not in message + out + err
    assert "not replayed" not in message  # recorded events: every witness that ran is in them
    assert message.count("2026-12-20") == 1
    assert report.message() in out  # the printed message, with no link base
    assert out.count("Replay summary") == 1
    assert out.splitlines()[-1] == "posted"


@pytest.mark.django_db
def test_without_a_launch_name_the_key_of_the_row_names_the_launch(tmp_path, poster):
    row = detection()
    run(events_file(tmp_path, said(1)), "--post", "--detection", str(row.pk))

    assert posted[0].launch == "test-rocket"


@pytest.mark.django_db
def test_the_name_of_the_event_file_finds_the_live_row(tmp_path, poster):
    detection(attempt=1)
    row = detection(attempt=2, calls=[("liftoff", 20)])
    path = events_file(tmp_path, said(20, "liftoff"), name="test-rocket-a2.jsonl")

    run(path, "--post")

    (report,) = posted
    assert (report.detection_id, report.attempt, report.launch) == (row.pk, 2, "test-rocket")
    assert report.live_calls == (ReplayCall("liftoff", at(20), ("speech",)),)


@pytest.mark.django_db
def test_with_no_row_the_live_calls_are_not_known(tmp_path, poster):
    path = events_file(tmp_path, said(20, "liftoff"), name="test-rocket-a3.jsonl")

    run(path, "--post")

    (report,) = posted
    assert (report.detection_id, report.attempt, report.live_calls) == (None, 3, None)
    lines = report.message("https://grafana.invalid").splitlines()
    assert "detection: none (no link)" in lines
    assert not [x for x in lines if x.startswith(("link:", "- same", "- new", "- missing"))]
    assert "The live calls are not known, so nothing is compared." in lines


@pytest.mark.django_db
def test_a_detection_that_is_not_in_the_database_is_noted(tmp_path, poster):
    _, err = run(events_file(tmp_path, said(1)), "--post", "--detection", "99")

    assert "note: no detection 99 in the database" in err
    assert (posted[0].detection_id, posted[0].live_calls) == (99, None)


NOT_KNOWN = "The live calls are not known, so nothing is compared."


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("columns", "calls", "why"),
    [
        ({"state": "watching"}, [], "is still watching"),
        ({"state": "watching"}, [("hold", 10)], "is still watching"),
        ({"outcome": "liftoff"}, [], "ended with liftoff but has no liftoff call row"),
        ({"outcome": "scrub"}, [], "ended with scrub but has no scrub call row"),
        ({"outcome": "liftoff"}, [("hold", 10)], "ended with liftoff but has no liftoff call row"),
        ({"outcome": "scrub"}, [("hold", 10)], "ended with scrub but has no scrub call row"),
    ],
)
def test_a_row_without_the_whole_live_run_has_no_known_calls(tmp_path, poster, columns, calls, why):
    row = detection(calls=calls, **columns)

    _, err = run(events_file(tmp_path, said(20, "liftoff")), "--post", "--detection", str(row.pk))

    (report,) = posted
    assert (report.detection_id, report.live_calls) == (row.pk, None)
    assert f"note: the stored calls are not known: detection {row.pk} {why}" in err
    assert analysis(report) == [NOT_KNOWN]


@pytest.mark.django_db
@pytest.mark.parametrize("outcome", ["window_closed", "stream_ended", "net_moved"])
def test_a_finished_row_with_another_outcome_and_no_calls_made_no_call(tmp_path, poster, outcome):
    row = detection(outcome=outcome)

    _, err = run(events_file(tmp_path, said(1)), "--post", "--detection", str(row.pk))

    assert posted[0].live_calls == ()
    assert "not known" not in err
    assert analysis(posted[0])[0] == (
        "The replay did not change the result (no liftoff and no scrub)."
    )


def test_a_database_error_does_not_fail_the_replay(tmp_path, poster, monkeypatch):
    def fail(*args, **kwargs):
        raise OperationalError("host=db.invalid password=hidden")

    monkeypatch.setattr(LiftoffDetection.objects, "filter", fail)
    path = events_file(tmp_path, said(1), name="test-rocket-a1.jsonl")

    out, err = run(path, "--post", "--detection", "4")

    assert "note: the detection was not read from the database: OperationalError" in err
    assert "password" not in out + err
    assert (posted[0].detection_id, posted[0].attempt, posted[0].launch) == (4, 1, "test-rocket")
    assert out.splitlines()[-1] == "posted"


@pytest.mark.django_db
def test_without_post_nothing_changes_and_no_database_is_read(
    tmp_path, poster, monkeypatch, django_assert_num_queries
):
    # ``find_live_run`` swallows a database error, so a refused database would hide a read:
    # the database is open here, the queries are counted and the lookup is watched.
    looked: list[tuple] = []
    monkeypatch.setattr(replay_runs, "find_live_run", lambda *args: looked.append(args))
    path = events_file(tmp_path, said(20, "liftoff"), name="test-rocket-a1.jsonl")

    with django_assert_num_queries(0):
        plain = run(path)
        with_options = run(
            path, "--detection", "1", "--live", str(tmp_path / "none.jsonl"), "--name", "Rocket"
        )

    assert looked == []
    assert with_options == plain
    assert "Replay summary" not in plain[0]
    assert posted == []


# --- b) and d) no poster, a poster that fails ---------------------------------------------------


@pytest.mark.django_db
def test_with_no_poster_set_the_message_is_printed_and_nothing_is_called(tmp_path, settings):
    settings.LAUNCH_LIFTOFF = {}

    out, _ = run(events_file(tmp_path, said(1)), "--post")

    assert "TEST (replay) Replay summary: unknown launch" in out
    assert out.splitlines()[-1] == "not posted: no REPLAY_POSTER is set"
    assert posted == []


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("tests.test_replay_report.broken_poster", "RuntimeError: no route"),
        ("tests.test_replay_report:broken_poster", "RuntimeError: no route"),
        ("tests.test_replay_report.no_such_poster", "ImportError: "),
        ("no_such_module:poster", "ModuleNotFoundError: "),
        ("poster", "ImportError: "),
    ],
)
def test_a_poster_error_is_printed_and_the_command_goes_on(tmp_path, settings, path, error):
    settings.LAUNCH_LIFTOFF = {"REPLAY_POSTER": path}

    out, _ = run(events_file(tmp_path, said(1)), "--post")

    assert out.splitlines()[-1].startswith(f"not posted: {error}")


def test_the_poster_setting_is_host_only_and_typed(settings, caplog):
    settings.LAUNCH_LIFTOFF = {}
    assert conf.host_only("REPLAY_POSTER") == ""
    settings.LAUNCH_LIFTOFF = {"REPLAY_POSTER": POSTER}
    assert conf.host_only("REPLAY_POSTER") == POSTER
    settings.LAUNCH_LIFTOFF = {"REPLAY_POSTER": fake_poster}
    conf._host_only_warned.clear()
    assert conf.host_only("REPLAY_POSTER") == ""
    assert "REPLAY_POSTER" in caplog.text
    conf._host_only_warned.clear()


# --- c) the analysis against the live calls -----------------------------------------------------


def analysis(report: ReplayReport) -> list[str]:
    lines = report.message().splitlines()
    return lines[lines.index("Analysis") + 1 :]


def report_of(calls, live_calls, **over) -> ReplayReport:
    def made(rows):
        return tuple(ReplayCall(kind, at(second), ("speech",), *lv) for kind, second, *lv in rows)

    fields = {
        "launch": "Test Rocket",
        "attempt": 1,
        "detection_id": 7,
        "module_version": "0.0.0",
        "calls": made(calls),
        "final_mode": "COUNTDOWN",
        "end_reason": "none",
        "events_read": 1,
        "events_dropped": 0,
        "live_calls": None if live_calls is None else made(live_calls),
    }
    return ReplayReport(**{**fields, **over})


@pytest.mark.django_db
def test_calls_that_differ_from_the_rows_are_named_new_and_missing(tmp_path, poster):
    row = detection(calls=[("hold", 10)])
    path = events_file(tmp_path, said(20, "scrub", level="high"))

    run(path, "--post", "--detection", str(row.pk))

    assert analysis(posted[0]) == [
        "The replay changed the result (live: no liftoff and no scrub; "
        "replay: scrub at 14:00:20, level high).",
        "- missing: hold at 14:00:10 (live only)",
        "- new: scrub at 14:00:20, level high (in the replay only)",
    ]
    assert "- scrub at 14:00:20 (signals speech; level high)" in posted[0].message()


def test_the_time_gap_is_replay_minus_live():
    report = report_of([("hold", 8), ("liftoff", 33.5)], [("hold", 10), ("liftoff", 30)])

    assert analysis(report) == [
        "The replay did not change the result (liftoff at 14:00:33).",
        "- same: hold at 14:00:08 (replay minus live: -2.0 s)",
        "- same: liftoff at 14:00:33 (replay minus live: +3.5 s)",
    ]


def test_calls_of_one_kind_are_paired_by_the_nearest_time():
    report = report_of([("hold", 100)], [("hold", 0), ("hold", 90)])

    assert analysis(report) == [
        "The replay did not change the result (no liftoff and no scrub). The hold calls differ.",
        "- missing: hold at 14:00:00 (live only)",
        "- same: hold at 14:01:40 (replay minus live: +10.0 s)",
    ]


@pytest.mark.parametrize(("second", "changed"), [(130, False), (130.5, True)])
def test_a_result_further_than_the_window_is_another_result(second, changed):
    report = report_of([("liftoff", second)], [("liftoff", 10)])

    assert replay_report.MATCH_WINDOW_S == 120
    assert analysis(report)[0].startswith("The replay changed the result") is changed


def test_another_scrub_level_is_another_result():
    report = report_of([("scrub", 5, "high")], [("scrub", 5, "medium")])

    assert analysis(report) == [
        "The replay changed the result (live: scrub at 14:00:05, level medium; "
        "replay: scrub at 14:00:05, level high).",
        "- same: scrub at 14:00:05, level high (live: level medium) (replay minus live: +0.0 s)",
    ]


def test_notes_that_have_no_call_row_stay_out_of_the_analysis():
    report = report_of([("scrub_pending", 5), ("count_resumed", 9)], [])

    assert analysis(report) == [
        "The replay did not change the result (no liftoff and no scrub).",
        "- no calls to compare",
    ]
    assert "- scrub_pending at 14:00:05 (signals speech)" in report.message()


def test_no_calls_and_a_date_on_another_day():
    assert "- no calls" in report_of([], None).message().splitlines()

    report = report_of([("hold", 0), ("liftoff", 86400)], None)

    assert "- liftoff at 2026-12-21 14:00:00 (signals speech)" in report.message()


def test_clean_is_applied_to_outside_text_only():
    report = report_of([("hold", 5)], [("hold", 5)], end_reason="status_exit:Success")

    message = report.message("https://grafana.invalid", clean=lambda text: f"<{text}>")

    assert "TEST (replay) Replay summary: <Test Rocket> (attempt 1)" in message
    assert "(signals <speech>)" in message
    assert "end reason: <status_exit:Success>" in message
    assert message.count("<") == 3


# --- The cap on the lines: a host channel cuts a long message from the end -----------------------


def call_part(report: ReplayReport) -> list[str]:
    lines = report.message().splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("Summary")) + 1
    return lines[start : next(i for i, x in enumerate(lines) if x.startswith("final mode:"))]


def test_a_watch_with_many_calls_keeps_the_message_short_and_keeps_the_verdict():
    replayed = [("hold", 200 * n) for n in range(59)] + [("liftoff", 12000)]
    live = [("hold", 200 * n + 1) for n in range(59)] + [("liftoff", 12001)]
    report = report_of(replayed, live)

    message = report.message("https://grafana.invalid")

    assert len(message) < 2000
    assert "The replay did not change the result (liftoff at 17:20:00)." in message.splitlines()
    assert len(call_part(report)) == 13
    assert call_part(report)[-1] == "- and 48 more"
    assert len(analysis(report)) == 14  # the verdict, 12 compared calls and the count
    assert analysis(report)[-1] == "- and 48 more"


def test_twelve_lines_are_all_shown():
    calls = [("hold", 200 * n) for n in range(12)]
    report = report_of(calls, calls)

    assert len(call_part(report)) == 12
    assert len(analysis(report)) == 13
    assert "more" not in report.message()


def test_the_cap_keeps_new_and_missing_calls_before_same_ones_in_time_order():
    same = [("hold", 200 * n) for n in range(20)]
    report = report_of([*same, ("hold", 9000)], [*same, ("hold", 8000)])

    lines = analysis(report)[1:]

    assert [x.split(":")[0] for x in lines[:-1]] == ["- same"] * 10 + ["- missing", "- new"]
    assert lines[0] == "- same: hold at 14:00:00 (replay minus live: +0.0 s)"
    assert lines[9] == "- same: hold at 14:30:00 (replay minus live: +0.0 s)"
    assert lines[10] == "- missing: hold at 16:13:20 (live only)"
    assert lines[11] == "- new: hold at 16:30:00 (in the replay only)"
    assert lines[12] == "- and 10 more"


# --- The end of the watch -----------------------------------------------------------------------


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("say", "end_reason", "mode"),
    [
        (None, "none: the events end with the watch open", "COUNTDOWN"),
        ("end", "net_moved", "ENDED"),
    ],
)
def test_the_end_reason(tmp_path, poster, say, end_reason, mode):
    run(events_file(tmp_path, said(1, say)), "--post")

    assert (posted[0].end_reason, posted[0].final_mode) == (end_reason, mode)


@pytest.mark.django_db
def test_a_watch_that_reached_a_final_mode_ended_with_its_call(tmp_path, poster):
    path = events_file(tmp_path, (1, True), (2, True))

    run(path, "--post", engine="tests.engine.test_eventlog:small_engine")

    assert (posted[0].end_reason, posted[0].final_mode) == ("liftoff", "LIFTOFF_CONFIRMED")


@pytest.mark.django_db
def test_late_events_are_counted(tmp_path, poster):
    run(events_file(tmp_path, said(100), said(1)), "--post")

    assert (posted[0].events_read, posted[0].events_dropped) == (2, 1)


# --- e) the live calls from a second event file --------------------------------------------------


@pytest.mark.django_db
def test_a_live_file_gives_the_live_calls_and_wins_over_the_rows(tmp_path, poster):
    row = detection(calls=[("hold", 10)])
    live = events_file(tmp_path, said(21, "liftoff"), name="live.jsonl")
    path = events_file(tmp_path, said(20, "liftoff"))

    run(path, "--post", "--detection", str(row.pk), "--live", str(live))

    (report,) = posted
    assert report.live_calls == (ReplayCall("liftoff", at(21), ("speech",)),)
    assert "- same: liftoff at 14:00:20 (replay minus live: -1.0 s)" in analysis(report)


@pytest.mark.django_db
def test_a_live_file_that_cannot_be_read_is_an_error(tmp_path, poster):
    with pytest.raises(CommandError, match="--live: cannot read"):
        run(events_file(tmp_path, said(1)), "--post", "--live", str(tmp_path / "none.jsonl"))
    assert posted == []


# --- The module version -------------------------------------------------------------------------


class _Distribution:
    def __init__(self, direct_url):
        self.direct_url = direct_url

    def read_text(self, name):
        return self.direct_url


def installed(monkeypatch, direct_url=None, package_file=None):
    monkeypatch.setattr(metadata, "version", lambda name: "1.2.3")
    monkeypatch.setattr(metadata, "distribution", lambda name: _Distribution(direct_url))
    if package_file is not None:
        monkeypatch.setattr(replay_version, "__file__", str(package_file))


def no_git(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("git must not be asked")

    monkeypatch.setattr(subprocess, "run", refuse)


def test_the_commit_of_a_git_install_comes_from_direct_url(monkeypatch):
    installed(monkeypatch, '{"vcs_info": {"vcs": "git", "commit_id": "0123456789abcdef"}}')
    no_git(monkeypatch)

    assert replay_version.module_version() == "1.2.3 (commit 0123456)"


@pytest.mark.parametrize("folder", ["src", "site-packages"])
def test_git_is_not_asked_outside_the_source_checkout(monkeypatch, tmp_path, folder):
    (tmp_path / "host" / ".git").mkdir(parents=True)  # the host's repository holds the package
    package = tmp_path / "host" / "venv" / folder / "launch_liftoff" / "replay_version.py"
    installed(monkeypatch, package_file=package)
    no_git(monkeypatch)

    assert replay_version.module_version() == "1.2.3"


def test_a_source_checkout_gives_its_commit(monkeypatch, tmp_path):
    (tmp_path / ".git").mkdir()
    installed(monkeypatch, package_file=tmp_path / "src" / "launch_liftoff" / "replay_version.py")
    seen = []

    def fake_git(args, **kwargs):
        seen.append(kwargs["cwd"])
        return subprocess.CompletedProcess(args, 0, stdout="abc1234\n")

    monkeypatch.setattr(subprocess, "run", fake_git)

    assert replay_version.module_version() == "1.2.3 (commit abc1234)"
    assert seen == [tmp_path.resolve()]


def test_a_failure_gives_the_version_alone(monkeypatch):
    installed(monkeypatch, "not json")

    assert replay_version.module_version() == "1.2.3"
