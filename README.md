# django-launch-liftoff

Watch one live launch webcast and record one result for each launch attempt: `liftoff`,
`scrub`, or the reason why the module saw neither. It sends a notification for a liftoff, a
scrub, a hold (once for each hold episode) and a `no_result`. It never changes a launch
status, and it has no job runner and no host model inside it. The host says which launches to
watch and supplies the notifier.

Supported: Python 3.13 and 3.14, Django 5.2.

## Install

From a Git tag (not on PyPI). The tag below is a placeholder; use the newest tag. The extras
are `[anthropic]` (vision backend), `[ytdlp]` (stream source) and `[whisper]` (transcriber).

uv:

```toml
# pyproject.toml
[project]
dependencies = ["django-launch-liftoff[anthropic,ytdlp,whisper]"]

[tool.uv.sources]
django-launch-liftoff = { git = "https://github.com/space-launch-now/django-launch-liftoff", tag = "v0.1.0" }
```

Poetry:

```toml
[tool.poetry.dependencies]
django-launch-liftoff = { git = "https://github.com/space-launch-now/django-launch-liftoff.git", tag = "v0.1.0", extras = ["anthropic", "ytdlp", "whisper"] }
```

The build needs `git` and network access to GitHub. Leave out any extra you do not use.

Then add the app and migrate:

```python
INSTALLED_APPS = [
    # ...
    "launch_liftoff",
]
```

```sh
python manage.py migrate launch_liftoff
```

## Parts

| Part | What it does |
|---|---|
| `types`, `rules`, `sheet`, `prompts`, `parse`, `phrases` | Pure code: the rules, the contact sheet and the model prompts. |
| `backends.anthropic.AnthropicVision` | Vision backend (extra `[anthropic]`). |
| `sources.ytdlp.YtDlpFrameSource` | Reads a YouTube or X live stream with `yt-dlp` and `ffmpeg` (extra `[ytdlp]`). No cookie, proxy, login, header or user-agent option exists. |
| `sources.file.FileFrameSource` | For tests and replays: a directory of JPEGs named by wall time, on a simulated clock. |
| `live_check` | The live test of plan 8.3: the source says live, time moves, the start time fits, the newest frame is fresh. |
| `services` | `due_watches`, `watch_step`, `watch_launch`, `retry_notification`, `retry_event_notification`, `disable_launch`, `enable_launch`, `purge_evidence`, `streams_from_vid_urls`. |
| `testing` | `RecordedVision`, `FakeStream`, `FakeFrameSource`, `FakeTranscriber`, stub frames. |

## Run a watch

```python
from launch_liftoff.services import due_watches, watch_launch
from launch_liftoff.types import Deps

deps = Deps(
    frame_sources=[YtDlpFrameSource("youtube"), YtDlpFrameSource("x")],
    vision=AnthropicVision(api_key=KEY),
    clock=utcnow,
    notifier=post_to_staff,
)
for spec in due_watches(specs, utcnow()):  # each minute
    watch_launch(lambda: current_spec(spec.key), deps, clock=utcnow, sleep=time.sleep)
```

Run `watch_launch` in its own child process, not on a normal job queue (plan 6.1).
`streams_from_vid_urls(vid_urls)` turns Launch Library's `vid_urls` (a list of objects with a
`url` key, or plain strings) into stream references: YouTube first, then X broadcast or status
links; anything else is dropped.

## Settings (`LAUNCH_LIFTOFF`)

Set one dict, `LAUNCH_LIFTOFF`, in the host settings. Every key is optional. The keys are:

`ENABLED` (default `False`), `NOTIFY` (`off`, `log` or `live`; default `off`), `SITES`, `LEAD`,
`GRACE`, `STEP_FAR`, `STEP_CLOSE`, `MAX_PARALLEL`, `MAX_COST_USD`, `MAX_WATCH_H`, `LONG_DELAY`,
`MAX_FRAME_AGE`, `REFUSAL_BREAKER_H`, `LIVE_CHECK_EVERY`, `NEW_ATTEMPT_GAP`, `VISION_ERRORS_MAX`,
`EVIDENCE_DAYS`, `TRANSCRIBER` and `PRICES`. See `launch_liftoff/conf.py`.

- `off`: the switches and the live check run; no frame is read, no model is called and no
  detection row is written.
- `log`: rows are written, the notifier never runs and `notify_error` is `log_only`.
- `live`: the notifier runs.

## How a liftoff, a scrub and a hold are decided

No decision uses the launch clock on the screen. The model may read it, and the module saves
it as evidence, but it never decides a liftoff, a scrub or a hold, and it does not pick close
mode. The module uses the picture, the speech and the schedule (the NET and the launch window).

- **Liftoff** needs the picture and a second witness. The picture: three tiles in a row where
  the rocket is rising or flying, after two pad or ignition tiles, and the first of them is
  from 2 minutes before to 2 minutes after the NET of the launch record (read again at each
  step, so a NET that moves after a hold moves the span; the launch window does not widen it;
  a climb outside the span is saved as evidence with its distance from the NET in seconds);
  then the strong model reads
  the sheet twice, a step apart, and both reads must show the climb. A replay, a graphic, a
  render or an animation is not a climb (the prompt tells the model to call such a tile
  `none`). The second witness is the speech (the commentary says the rocket lifted off, no
  more than 2 minutes before the climb began: confidence `high`) or, when no one says it, a
  picture that holds (the rocket stays airborne for 60 seconds in at least 60% of the tiles:
  confidence `medium`). Speech alone never gives a liftoff: a pre-show reel can say "liftoff".
  A candidate whose picture stalls (30 seconds with no airborne tile) is dropped.
- **Scrub** needs two signals, or one and support (the stream ended or the window closed). The
  signals are scrub text on the screen (two looks, 15 seconds apart) and a speech call
  ("we are scrubbing today", with the words as a quote).
- **Hold** comes from speech ("hold, hold, hold", with the quote) or from hold text on the
  screen (two looks, 15 seconds apart). A clock that has only stopped is not a hold. The module
  writes one `LiftoffEvent` and sends one notification of kind `hold` for each episode. A
  speech call that the count resumed sets `resolved_at`; a liftoff closes an open hold; a hold
  still open when the watch ends is closed with it. A hold never ends the watch, never gives
  the outcome `scrub` and never counts as a scrub signal. The plan text says a hold sends no
  notification; this replaces that line.

The speech comes from the host's `Transcriber` (`Deps.transcriber`; the stream's `audio()`
gives the clip). The module sends the strong model a text read of the last two minutes when new
speech holds a liftoff, scrub, hold or resume phrase (`phrases.py`), at most once in 30
seconds. A call counts only with its quote, and the module places the quote in time, so an old
call in a later read does not count twice.

## When a site refuses a stream

A 403, a 429, a sign-in or bot check or a captcha ends the step with `StreamRefused`. The
module reads nothing from that site for `REFUSAL_BREAKER_H` hours, sends one `no_result`
notification for each site for each period, does not retry in this watch and goes on to a
stream on another site. There is no setting to get around a refusal.

## Replay a recording

```
python manage.py liftoff_replay RECORDING_DIR --net 2026-12-20T14:00:00Z \
    --backend launch_liftoff.testing.recorded_vision_from_directory
```

The directory holds JPEGs named by wall time (`20261220T135930Z.jpg`) and a `replies.json`.
The command needs a named backend, so nothing live runs by default. It reveals no frame after
the simulated now, prints the delay (detected minus first climbing frame), tokens in and out
and the cost, and rolls its rows back unless you pass `--keep`.

Add `--transcript FILE` to play speech: a JSON list (or an object with `segments`) of timed
segments `{"start_s": 12.0, "end_s": 15.5, "text": "..."}`, in seconds from the first frame.
The watch hears a segment only when it has ended by the simulated now, so the speech has no
look-ahead either. Make the file with any speech-to-text tool; the accuracy test of Tasks#1792
used `faster-whisper` (model `small`, int8, on the CPU, language found from the first 30 seconds
of each clip, voice-activity filter on). Keep recordings and transcripts of a webcast out of a
repository: the material is not ours.

## Tests

`uv run pytest`. No test opens a network connection or starts `yt-dlp` or `ffmpeg`.

Licence: Apache 2.0.
