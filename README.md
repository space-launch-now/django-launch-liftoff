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

The names `post_to_staff`, `current_spec`, `specs` and `KEY` are host code. The stubs below
only show their shape.

```python
import time

from django.utils import timezone

from launch_liftoff.backends.anthropic import AnthropicVision
from launch_liftoff.services import due_watches, watch_launch
from launch_liftoff.sources.ytdlp import YtDlpFrameSource
from launch_liftoff.types import Deps, LaunchSpec, Notification

KEY = "..."  # host code: the Anthropic API key, read from the host's secret store


def utcnow():
    return timezone.now()


def post_to_staff(notification: Notification) -> None:
    """Host code: send the notification, for example to a webhook."""


def specs() -> list[LaunchSpec]:
    """Host code: one LaunchSpec for each launch to consider (use streams_from_vid_urls)."""
    return []


def current_spec(key: str) -> LaunchSpec | None:
    """Host code: the launch as it is now, or None if the host no longer wants a watch."""
    return next((s for s in specs() if s.key == key), None)


deps = Deps(
    frame_sources=[YtDlpFrameSource("youtube"), YtDlpFrameSource("x")],
    vision=AnthropicVision(api_key=KEY),
    clock=utcnow,
    notifier=post_to_staff,
)
for spec in due_watches(specs(), utcnow()):  # each minute
    watch_launch(lambda: current_spec(spec.key), deps, clock=utcnow, sleep=time.sleep)
```

Run `watch_launch` in its own child process, not on a normal job queue (plan 6.1).
`streams_from_vid_urls(vid_urls)` turns Launch Library's `vid_urls` (a list of objects with a
`url` key, or plain strings) into stream references: YouTube first, then X broadcast or status
links; anything else is dropped.

## Settings

Edit the settings in Django admin: **Liftoff admin settings** is one row (a singleton, pk 1)
with one field for each setting below. You cannot add or delete the row in the admin.

The row is made on the first read of any setting, from the `LAUNCH_LIFTOFF` dict in the host
settings over the defaults in `launch_liftoff/conf.py`. **Once the row exists it wins fully.**
A later change to the `LAUNCH_LIFTOFF` dict is ignored; change the row in the admin instead.
To seed again from the dict, delete the row in a shell
(`LiftoffAdminSettings.objects.all().delete()`).

The module reads the row on every call, with one query by primary key and no cache, so a
change applies to the next watch step and needs no restart. Each field refuses a value out of
range: counts and durations from 1 (above zero), `MAX_COST_USD` from 0, and no value above ten
times its default. `SITES` is a multiple choice of `youtube` and `x`. `PRICES` must be a dict
of model names, each with an `input` and an `output` price of zero or more.

| Setting | Default | Admin | Meaning |
|---|---|---|---|
| `ENABLED` | `False` | yes | Master switch. Off until you turn it on. |
| `NOTIFY` | `off` | yes | `off`, `log` or `live` (see below). |
| `SITES` | `["youtube", "x"]` | yes | Sites the module may read: `youtube`, `x`. |
| `LEAD` | 30 minutes | yes | How long before the window start a watch may begin. |
| `GRACE` | 30 minutes | yes | How long after the window end a watch may go on. |
| `CLOSE_BEFORE` | 10 minutes | yes | Close mode starts this long before NET. |
| `CLOSE_AFTER` | 10 minutes | yes | Close mode ends this long after NET. |
| `LONG_DELAY` | 3 hours | yes | A NET move longer than this ends the watch. |
| `NEW_ATTEMPT_GAP` | 15 minutes | yes | A new attempt needs NET this long after the last row ended. |
| `STEP_FAR` | 60 seconds | yes | Time between steps when NET is far. |
| `STEP_CLOSE` | 15 seconds | yes | Time between steps in close mode. |
| `MAX_FRAME_AGE` | 90 seconds | yes | The newest frame may be at most this old. |
| `LIVE_CHECK_EVERY` | 300 seconds | yes | Time between live checks during a watch. |
| `MAX_PARALLEL` | 3 | yes | Watches that may run at once. |
| `MAX_WATCH_H` | 8 hours | yes | A watch ends after this long. |
| `REFUSAL_BREAKER_H` | 6 hours | yes | A site that refused is not read for this long. |
| `VISION_ERRORS_MAX` | 10 | yes | Vision errors in a row before the row ends `vision_failed`. |
| `EVIDENCE_DAYS` | 30 days | yes | Days to keep a confirming sheet. |
| `MAX_COST_USD` | `1.00` | yes | Model cost cap for one watch, in US dollars. |
| `TRANSCRIBER` | `"faster_whisper"` | yes | Name of the transcriber. |
| `PRICES` | Haiku and Sonnet | yes | USD per million tokens, by model name. Stored as JSON with each price as a string, for example `{"model": {"input": "0.10", "output": "0.50"}}`. |

The Anthropic key and the webhook URL stay in the host's secret store; the admin never holds a
secret or a prompt.

```python
# Host settings. Only the seed for the first row; the admin row wins after that.
LAUNCH_LIFTOFF = {"STEP_FAR": 60, "NOTIFY": "log"}
```

Run `python manage.py migrate launch_liftoff` after each upgrade: the settings row needs its
table, and `conf.get` reads it.

`NOTIFY`:

- `off`: the switches and the live check run; no frame is read, no model is called and no
  detection row is written.
- `log`: rows are written, the notifier never runs and `notify_error` is `log_only`.
- `live`: the notifier runs.

`liftoff_replay` ignores the admin row (it reads the dict over the defaults and never touches
the row), so its own `--notify` and `ENABLED` always apply.

## Holds (a change from the plan text)

A hold is a kind of detection, not a result: a hold never counts as a scrub. When the clock shows the same T- value on three reads at
least 20 seconds apart, the module writes one `LiftoffEvent` and sends one notification of kind
`hold` for that episode. The clock moving again sets `resolved_at`; a hold still open when the
watch ends is closed with it. A hold never ends the watch, never gives the outcome `scrub` and
never counts as a scrub signal. It does not use up the once-only liftoff or scrub notification.
The plan text says a hold sends no notification; this replaces that line.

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

## Tests

`uv run pytest`. No test opens a network connection or starts `yt-dlp` or `ffmpeg`.

Licence: Apache 2.0.
