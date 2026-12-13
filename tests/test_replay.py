"""The liftoff_replay command: a recording through the whole path, strictly no look-ahead."""

import json
import re
from datetime import timedelta
from io import StringIO

import pytest
from django.core.management import CommandError, call_command

from launch_liftoff.models import LiftoffDetection
from launch_liftoff.sources.file import frame_filename
from tests.scenario import NET, Rig, timeline

pytestmark = pytest.mark.django_db

BACKEND = "launch_liftoff.testing.recorded_vision_from_directory"


SPEECH = [(0, "ten, nine, three, two, one and liftoff")]


def save(rig, directory):
    """Save the frames, the model replies and the speech of a run of the rig as a recording."""
    for frame in rig.source.frames:
        (directory / frame_filename(frame.taken_at)).write_bytes(frame.jpeg)
    (directory / "replies.json").write_text(json.dumps(rig.vision.replies))
    origin = (NET - rig.source.frames[0].taken_at).total_seconds()  # seconds from the first frame
    segments = [{"start_s": origin + s - 2, "end_s": origin + s, "text": t} for s, t in rig.speech]
    (directory / "transcript.json").write_text(json.dumps({"segments": segments}))


@pytest.fixture
def recording(tmp_path, liftoff_settings):
    """Run the scripted launch once, with no speech, and save it as a recording."""
    rig = Rig(timeline())
    rig.watch()
    first_run = LiftoffDetection.objects.get()
    save(rig, tmp_path)
    LiftoffDetection.objects.all().delete()
    return tmp_path, rig, first_run


@pytest.fixture
def speech_recording(tmp_path, liftoff_settings):
    """The same launch with commentary that says "and liftoff" at NET."""
    rig = Rig(timeline(), speech=SPEECH)
    rig.watch()
    first_run = LiftoffDetection.objects.get()
    save(rig, tmp_path)
    LiftoffDetection.objects.all().delete()
    return tmp_path, rig, first_run


def run(directory, *extra):
    out = StringIO()
    call_command(
        "liftoff_replay",
        str(directory),
        "--net",
        NET.isoformat(),
        "--start",
        (NET - timedelta(seconds=90)).isoformat(),
        *extra,
        stdout=out,
    )
    return out.getvalue()


def field(text: str, name: str) -> str:
    return re.search(rf"^{name}: (.*)$", text, re.M).group(1)


def test_replay_prints_the_delay_tokens_and_cost(recording, settings):
    settings.LAUNCH_LIFTOFF = {}  # the command switches the module on for itself
    directory, rig, first_run = recording
    text = run(directory, "--backend", BACKEND, "--truth", NET.isoformat())

    assert field(text, "outcome") == "liftoff (medium)"  # no speech: the picture must hold
    assert field(text, "first_climb_error_s") == "0"
    calls = len(rig.vision.calls)
    assert field(text, "calls").startswith(str(calls))
    assert field(text, "tokens_in") == str(1000 * calls)
    assert field(text, "tokens_out") == str(100 * calls)
    assert field(text, "cost_usd") == f"{first_run.cost_usd:.6f}"
    assert "rolled back" in text
    assert LiftoffDetection.objects.count() == 0  # nothing is left behind by default


def test_replay_keep_saves_the_rows_and_live_prints_the_notification(recording):
    directory, _, _ = recording
    text = run(directory, "--backend", BACKEND, "--keep", "--notify", "live")
    assert "notification: liftoff" in text
    assert LiftoffDetection.objects.get(launch_key="replay").outcome == "liftoff"


def test_replay_with_log_calls_no_notifier_and_prints_no_notification(recording):
    directory, _, _ = recording
    text = run(directory, "--backend", BACKEND)
    assert "notification:" not in text
    assert field(text, "outcome") == "liftoff (medium)"


def test_replay_with_a_transcript_plays_the_speech_as_if_live(speech_recording, settings):
    settings.LAUNCH_LIFTOFF = {}
    directory, rig, first_run = speech_recording
    text = run(
        directory,
        "--backend",
        BACKEND,
        "--transcript",
        str(directory / "transcript.json"),
        "--truth",
        NET.isoformat(),
    )
    assert field(text, "outcome") == "liftoff (high)"
    assert field(text, "delay_s") == "30"
    assert field(text, "first_climb_error_s") == "0"
    assert field(text, "cost_usd") == f"{first_run.cost_usd:.6f}"


def test_replay_without_the_transcript_does_not_hear_the_speech(speech_recording):
    directory, _, _ = speech_recording
    # The recorded replies include the speech read; without the transcript no read is made, so
    # the replies run out of step. The point: the speech file is not read by itself.
    text = run(directory, "--backend", BACKEND)
    assert field(text, "outcome") != "liftoff (high)"


def test_replay_reads_a_bad_transcript_as_an_error(recording, tmp_path):
    directory, _, _ = recording
    bad = tmp_path / "bad.json"
    bad.write_text('{"segments": [{"text": "no times"}]}')
    with pytest.raises(CommandError, match="Cannot read --transcript"):
        run(directory, "--backend", BACKEND, "--transcript", str(bad))
    with pytest.raises(CommandError, match="Cannot read --transcript"):
        run(directory, "--backend", BACKEND, "--transcript", str(tmp_path / "missing.json"))


def test_replay_needs_a_backend_and_a_real_one(recording, tmp_path):
    directory, _, _ = recording
    with pytest.raises(CommandError):
        call_command("liftoff_replay", str(directory), "--net", NET.isoformat())
    with pytest.raises(CommandError, match="Cannot import"):
        run(directory, "--backend", "launch_liftoff.testing.nothing_here")
    with pytest.raises(CommandError, match="Not a directory"):
        run(tmp_path / "missing", "--backend", BACKEND)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CommandError, match="No JPEG frames"):
        run(empty, "--backend", BACKEND)


def test_replay_engine_rules_is_the_old_path_and_prints_no_modes_line(recording):
    directory, _, _ = recording
    text = run(directory, "--backend", BACKEND, "--engine", "rules")
    assert field(text, "outcome") == "liftoff (medium)"
    assert "engine: modes" not in text
    assert "call:" not in text
