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
django-launch-liftoff = { git = "https://github.com/space-launch-now/django-launch-liftoff", tag = "v0.3.11" }
```

Poetry:

```toml
[tool.poetry.dependencies]
django-launch-liftoff = { git = "https://github.com/space-launch-now/django-launch-liftoff.git", tag = "v0.3.11", extras = ["anthropic", "ytdlp", "whisper"] }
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
| `types`, `prompts`, `parse`, `phrases` | Pure code: the types, the model prompts, the parsers of the model replies and the speech phrases that start a speech read. |
| `backends.anthropic.AnthropicVision` | Vision backend (extra `[anthropic]`). |
| `backends.claude_cli.ClaudeCliVision` | Development backend on the `claude` command: one process for each call, about 7.5 s a look. |
| `backends.claude_cli.ClaudeCliPool` | Backend on the `claude` command with long-lived processes: about 1 s a look (see below). |
| `backends.claude_cli.ClaudeCliTieredPool` | Two `ClaudeCliPool`s, one per tier: fast reads on Haiku, strong reads on Sonnet (see below). |
| `sources.ytdlp.YtDlpFrameSource` | Reads a YouTube or X live stream with `yt-dlp` and `ffmpeg` (extra `[ytdlp]`). No cookie, proxy, login, header or user-agent option exists. Each `ffmpeg` (the two frame feeds and the audio) is watched: an end or a stall of 15 s is logged with its cause (no address), an ended one is opened again up to 5 times in a row (pauses of 2, 5, 10, 20 and 30 s; a process must run 60 s to give the tries back), and the watch ends with the cause when the look feed cannot be brought back. |
| `sources.file.FileFrameSource` | For tests and replays: a directory of JPEGs named by wall time, on a simulated clock. |
| `live_check` | The live test of plan 8.3: the source says live, time moves, the start time fits, the newest frame is fresh. |
| `services` | `due_watches`, `watch_launch`, `retry_notification`, `retry_event_notification`, `disable_launch`, `enable_launch`, `purge_evidence`, `streams_from_vid_urls`. |
| `testing` | `RecordedVision`, `FakeStream`, `FakeFrameSource`, `FakeTranscriber`, stub frames. |
| `api` | The names a host imports, in one place (`from launch_liftoff import api`). Import it after `django.setup()` (in `AppConfig.ready` or later); before that, the import passes but the first read of a model or services name raises `AppRegistryNotReady`. It does not import the Django admin, so it works without `django.contrib.admin`: a host with the admin imports `LiftoffAdminSettingsAdmin` from `launch_liftoff.admin`. Each name loads on first use (PEP 562), so `import launch_liftoff.api` loads no Pillow, numpy, OpenCV, whisper or engine runner. A name is not cached: `api.<name>` returns what its home module holds at the time of the read. To patch a name, read `api.<name>` at call time, or patch it in your own module: `from launch_liftoff.api import x` binds `x` once, at import, and a later patch at the home module does not reach it. `from launch_liftoff.api import *` imports every name, heavy ones included, so a host that wants a light start-up imports names one by one. The old paths keep working. |
| `store`, `attempts`, `context`, `notify` | The row, the lease and the stream search, the step context and the notices. Public names; `engine/persist.py` is the only engine file that imports them. |

### The `claude` command pool

`ClaudeCliPool(command="claude", model="claude-sonnet-5-5", size=4, timeout=30.0, wait_s=10.0,
recycle_after=200, think=True)` has the same `ask(image, prompt, tier, max_tokens, thinking)` as the other
backends. It keeps `size` long-lived `claude` processes that speak stream-JSON. A look takes a free
process, clears its context with `/clear` (not on its first use), sends the prompt and the picture
inline, and reads events until the result. If no process is free after `wait_s`, the call fails
with `VisionError`. A speech read of the `modes` engine goes first: while it waits, no other call
takes a process. A process that fails, times out or ends is killed (its own process tree) and
the next look starts a new one; each process is also replaced after `recycle_after` looks. Call
`close()` (or use `with`) to end every process. It is safe to call from several threads.

The model is the `model` argument; `tier`, `max_tokens` and `thinking` are ignored. The child has
no tool and no MCP server, saves no session, runs in an empty folder and gets the same allowlisted
environment as `ClaudeCliVision` (never an `ANTHROPIC_*` name) plus `DISABLE_AUTOUPDATER=1` and
`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`. With `think=False` the child also gets
`CLAUDE_CODE_EXTRA_BODY={"thinking": {"type": "disabled"}}`, which the `claude` command merges into
each API request, so the model writes no thinking text. The pool sets this value itself; a
`CLAUDE_CODE_EXTRA_BODY` or `MAX_THINKING_TOKENS` in the parent never reaches the child. The
backend reports 0 `tokens_in` and `tokens_out`, so it never counts to `MAX_COST_USD`; the tokens of
each model go in `VisionReply.usage`, for the API-price figure of the detection row (below). The `claude` command must be signed in on the
host, or the host must give it a subscription token (below). No `ANTHROPIC_API_KEY` in the parent
reaches the child.

**The subscription token.** One secret name may reach the child: `CLAUDE_CODE_OAUTH_TOKEN`. When
the parent process has it set (and not empty), `ClaudeCliPool` and `ClaudeCliVision` pass it to
their `claude` processes; when it is not set, nothing is passed. A host sets it as an environment
variable of the server process, from its secret store (for example a Kubernetes secret or a Vault
value); the backend never reads a secret store and never writes the value to a log, an error or a
stored field. With no sign-in and no token, the call raises `NotLoggedIn`, and its text names the
variable. The weekly limit of the plan is shared with the owner's own sessions: a heavy watch can
use the room the owner needs, and the owner's own use can end a watch with `LimitReached`.

Errors: `LimitReached` (a plan limit: a `rate_limit_event` with status `rejected`, or a result
that starts "You've hit your") and `NotLoggedIn` (no sign-in) are `VisionError`s that are never
retried. No error message or log line holds what the child printed.

**One pool per tier.** `ClaudeCliPool` runs every call on its one model, so on the subscription
the fast reads (clock and text) would run on the strong model. `ClaudeCliTieredPool(command="claude",
fast_model="claude-haiku-5-5", strong_model="claude-sonnet-5-5", size=4, timeout=30.0, wait_s=10.0,
recycle_after=200, fast_thinking=False)` keeps one `ClaudeCliPool` per tier and sends each call to the pool of its tier,
as `AnthropicVision` does. Each pool has `size` processes, so it runs up to `2 * size`. A reply
names the model of the pool that answered, so the API-price figure uses the right prices. An
unknown tier raises `VisionError`. The fast pool runs with thinking off (`think=False`, set through
`CLAUDE_CODE_EXTRA_BODY` as above): its answers are short JSON, and Haiku with thinking wrote a
median of about 300 tokens for one, against about 57 without it. Pass `fast_thinking=True` to turn
thinking back on. The strong pool does not change; it still thinks.
`close()` ends both pools. With no arguments it is a valid
`liftoff_replay --backend` target: `launch_liftoff.backends.claude_cli.ClaudeCliTieredPool`.

A host names the backend in code: it builds the pool and passes it where `AnthropicVision` goes.
For `liftoff_replay`, `--backend` takes a dotted path (see "Replay a recording" for
the three forms and which one the command closes), for example a function that returns
`ClaudeCliPool(...)`; the modes replay closes that pool at the end.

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
of model names, each with an `input` and an `output` price of zero or more, and optionally
`cache_write_5m`, `cache_write_1h` and `cache_read`. Only `api_cost_usd` reads the three cache
prices. A model whose entry has none takes them from the defaults for the same model; with no
default either, a call of it that used those cache tokens counts in `unpriced_calls`.

| Setting | Default | Admin | Meaning |
|---|---|---|---|
| `ENABLED` | `False` | yes | Master switch. Off until you turn it on. |
| `NOTIFY` | `off` | yes | `off`, `log` or `live` (see below). |
| `SITES` | `["youtube", "x"]` | yes | Sites the module may read: `youtube`, `x`. |
| `LEAD` | 30 minutes | yes | How long before the window start a watch may begin. |
| `GRACE` | 30 minutes | yes | How long after the window end a watch may go on. |
| `CLOSE_BEFORE` | 10 minutes | yes | Not read since the rules engine was removed. |
| `CLOSE_AFTER` | 10 minutes | yes | Not read since the rules engine was removed. |
| `LONG_DELAY` | 3 hours | yes | A NET move longer than this ends the watch. |
| `NEW_ATTEMPT_GAP` | 15 minutes | yes | A new attempt needs NET this long after the last row ended (a lost stream has its own rule: see "A new attempt" below). |
| `STEP_FAR` | 60 seconds | yes | Not read since the rules engine was removed. |
| `STEP_CLOSE` | 15 seconds | yes | Not read since the rules engine was removed. |
| `MAX_FRAME_AGE` | 90 seconds | yes | The newest frame may be at most this old. |
| `LIVE_CHECK_EVERY` | 300 seconds | yes | Time between live checks during a watch. |
| `MAX_PARALLEL` | 3 | yes | Watches that may run at once. |
| `MAX_WATCH_H` | 8 hours | yes | A watch ends after this long. |
| `REFUSAL_BREAKER_H` | 6 hours | yes | A site that refused is not read for this long. |
| `VISION_ERRORS_MAX` | 10 | yes | Vision errors in a row before the row ends `vision_failed`. |
| `EVIDENCE_DAYS` | 30 days | yes | Days to keep a confirming sheet. |
| `MAX_COST_USD` | `1.00` | yes | Model cost cap for one watch, in US dollars. |
| `TRANSCRIBER` | `"faster_whisper"` | yes | Name of the transcriber. |
| `PRICES` | Haiku and Sonnet | yes | USD per million tokens, by model name. Stored as JSON with each price as a string, for example `{"model": {"input": "0.10", "output": "0.50", "cache_write_5m": "0.125", "cache_write_1h": "0.20", "cache_read": "0.01"}}` (the cache keys are optional). |
| `ENGINE` | `modes` | yes | The engine that decides a watch. `modes` is the only engine; a watch needs its runner registered (`register_modes_engine`). `"rules"` (the first engine) was removed: see below. |
| `COUNTDOWN_OPENS_S` | 30 seconds | yes | `PRE_LAUNCH` turns to `COUNTDOWN` when NET is this near. |
| `NET_MOVE_EXIT_S` | 30 seconds | yes | `COUNTDOWN` turns to `PRE_LAUNCH` when NET moves more than this. |
| `CLIMB_BEFORE_S` | 120 seconds | yes | A climb counts from this long before NET. |
| `CLIMB_AFTER_S` | 120 seconds | yes | A climb counts until this long after NET (after a late entry into `COUNTDOWN`: after the entry). From this long after NET, with status Go, the late state looks slowly. |
| `WATCH_START_BEFORE_S` | 300 seconds | yes | A `modes` watch starts when NET is less than this far away. |
| `CLOCK_STILL_S` | 30 seconds | yes | A clock must stand still this long to be stopped. |
| `LOOK_EVERY_S` | 1 second | yes | Time between looks. |
| `LOOK_FRAMES` | 4 frames | yes | Frames in one look. |
| `LOOK_FRAME_STEP_S` | 1 second | yes | Time between the frames of one look. |
| `HOLD_LOOK_EVERY_S` | 10 seconds | yes | Time between looks in `HOLD` and in the late `PRE_LAUNCH`. |
| `SPEECH_WINDOW_S` | 60 seconds | yes | The speech read covers this much time. |
| `CLOCK_READ_EVERY_S` | 2 seconds | yes | Time between clock reads. |
| `TEXT_READ_EVERY_S` | 5 seconds | yes | Time between on-screen text reads. |
| `MAX_LOOKS_IN_FLIGHT` | 4 looks | yes | Looks that may be in flight at once. |
| `IN_FLIGHT_LIMIT_S` | 60 seconds | yes | The loop runs this long after In Flight with no liftoff call. |
| `PRELAUNCH_LIVE_CHECK_EVERY_S` | 30 seconds | yes | Time between live checks in `PRE_LAUNCH`. |
| `SPEECH_CHUNK_S` | 5 seconds | yes | Time between two listens of the speech witness. A value below 1 acts as 1. |
| `PRELAUNCH_NET_MOVE_END_S` | 300 seconds | yes | In `PRE_LAUNCH` a NET move beyond this ends the watch. |
| `EVENT_LOG_DAYS` | 90 days | yes | Days to keep the event log. Not read by an engine yet. |
| `TRUTH_TAIL_S` | 600 seconds | yes | The truth tracker goes on this long after a liftoff call. Not read by an engine yet. |

`ENGINE` and the numbers after it sit in the **Engine** group of the form. The numbers become
the `EngineParams` of a watch once, when the watch starts, so a change applies to the next watch
and not to one in progress. `modes` is the only engine, so `ENGINE` has one valid value. The
`rules` engine was removed in this version:

- `"ENGINE": "rules"` (or any other name) in the host's `LAUNCH_LIFTOFF` dict is a `ValueError`
  that says the engine was removed. It is raised when the settings row is made from the dict, and
  whenever the dict is read directly (`liftoff_replay`).
- A settings row that already says `rules` (migration 0003 made `rules` the default; a host that
  never changed the row has it) cannot name a second engine. `watch_launch` and `due_watches`
  run `modes` for it and write one warning to the log for each process. The admin form still
  lists `Rules` for that row (the column keeps its old choices; a later release drops the unused
  columns): pick `Modes` there to clear the warning.
- A host that never calls `register_modes_engine()` at start-up gets `LiftoffError` ("the modes
  engine is not built") from `watch_launch`.

`EVENT_LOG_DAYS` and `TRUTH_TAIL_S` are stored but no engine reads them yet. The settings for the
rules engine (`CLOSE_BEFORE`, `CLOSE_AFTER`, `STEP_FAR`, `STEP_CLOSE`) stay in the row and in the
form, and no engine reads them.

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

### A new attempt

`attempts.may_start_attempt(spec, row, now)` decides whether a launch whose latest row is
done gets a new attempt (`due_watches` and `watch_launch` ask it). By the outcome of that row:

- `liftoff`: never. `disabled`, `host_closed` and `net_moved`: at once.
- `stream_refused` and every other outcome (`not_live`, `timeout`, `scrub`, `window_closed`,
  `vision_failed`, `budget`): only when NET is at least `NEW_ATTEMPT_GAP` after the row ended.
  A webcast that is still upcoming does not end a watch (see "The live check" below), so a watch
  does not need a new attempt for a webcast that goes live after the NET: the same watch waits
  for it. A watch whose webcast never goes live ends `window_closed` at `window_end + GRACE`
  and sends one `no_result` notice.
- `stream_ended` (a lost stream): the same gap rule, **or** `STREAM_LOST_RETRY_AFTER` (2 minutes)
  after the row ended, whatever the NET is, so a stream lost in the last 15 minutes before NET,
  or after NET, does not leave the launch unwatched. This holds only while `now` is not past
  `window_end + GRACE`. The cap is `STREAM_LOST_MAX_ATTEMPTS` (3) new attempts for one NET: the
  rule counts the unbroken run of live `stream_ended` rows at the newest end of the launch key's
  history that watched this NET. A row counts as this NET when its stored NET (`net0`) is within
  `LONG_DELAY` of the spec's NET and on the same UTC day (the same test that ends a watch
  `net_moved`). A row with any other outcome (for example `net_moved`), another NET or no stored
  NET breaks the run, and a kept replay row is skipped (it neither counts nor breaks the run). A
  run longer than the cap gives no attempt through this rule, and one INFO line in the
  `launch_liftoff.attempts` log says so, once for each attempt number. A cap of 0 turns the rule
  off.

`due_watches` still decides when a watch may start (`NET - LEAD` to `window_end + GRACE`, Go for
Launch, less than `WATCH_START_BEFORE_S` before NET). `now` is the caller's clock (a required
argument).

`STREAM_LOST_RETRY_AFTER` (`timedelta`, default 2 minutes) and `STREAM_LOST_MAX_ATTEMPTS`
(`int`, default 3) are host settings only: they have no admin field and no database column. Set
them in the host's `LAUNCH_LIFTOFF` dict; they change with a restart. Read them with
`conf.host_only(name)`. A value of the wrong type or a negative one is not an error: the default
is used and one WARNING with the setting name goes to the log.

### Scheduled commands

- `python manage.py liftoff_score <id>... [--launch-key KEY] [--all] [--rule RULE] [--decider NAME]`
  scores detections again, for example after a rule change. The default rule and decider are the
  live ones; a new `--rule` adds score rows and keeps the old rule's rows. Name ids, a launch
  key or `--all`. A liftoff call more than 180 s before the In Flight change scores `false` (and the
  In Flight change `missed`), not `matched`; a NET move in the same Launch Library edit as In
  Flight is not a scrub change.
- `python manage.py liftoff_prune_events` deletes the witness events older than `EVENT_LOG_DAYS`
  and prints the count. The module has no scheduler: run it from the host's own (for example once
  a day). Calls, truth rows and scores stay.

## How a liftoff, a scrub and a hold are decided

The full tree (every mode, exit, guard and constant) is in [docs/decision-tree.md](docs/decision-tree.md).

The `modes` engine decides (see "The modes engine" below for its modes, witnesses and calls). In
short: two yes looks in a row on the newest frames give a liftoff (before the NET the call also
needs a wire that is on or a third yes, and a look with fewer than four frames does not count); a
hold comes from the clock standing still (only whether it moves, never the time it shows), the
speech, hold text on the screen or the Launch Library status, and sends one `hold` notification
for each episode. A scrub read of the speech sends a `scrub_pending` notice and moves the watch to
`HOLD`; a second signal (the words again, a scrub card, a NET move to another day, or the end of
the broadcast) confirms it and ends the watch with `scrub`. A hold never ends the watch and never
counts as a scrub. When the count is on again for less than 20
seconds and then holds again, it is the same episode: no second notification. A yes from the slow
look ends a hold even while the clock shows `stopped`, because a clock graphic can freeze while
the rocket climbs; when a hold follows within 120 seconds of a move that the slow look alone made,
it is the same episode too.

The speech comes from the host's `Transcriber` (`Deps.transcriber`; the stream's `audio()`
gives the clip). A `Transcriber` is `transcribe(clip, *, stream=None)`: `stream` names the stream of the clip (the speech witness passes its own name), so a transcriber with state keeps it for each stream. The speech witness sends the strong model a text read of the last minutes when
new speech holds a liftoff, scrub, hold or resume phrase (`phrases.speech_triggers`). A call
counts only with its quote. The transcriber is forced to English and writes English for any speech, so the words cannot tell that the commentary is not English. A `Transcriber` may also have `spoken_language(stream)` (`FasterWhisperTranscriber` does): it runs one language-detection pass about each 60 s of audio on the speech that the voice filter keeps, and says "not English" only after 3 passes in a row agree on one other language, each above 0.6; the speech note of a `silent` verdict then reads `commentary is not English (<language>)`.

## When a site refuses a stream

A 403, a 429, a sign-in or bot check or a captcha ends the step with `StreamRefused`. The
module reads nothing from that site for `REFUSAL_BREAKER_H` hours, sends one `no_result`
notification for each site for each period, does not retry in this watch and goes on to a
stream on another site. There is no setting to get around a refusal.

## Replay a recording

```
python manage.py liftoff_replay RECORDING_DIR --net 2026-12-20T14:00:00Z \
    --backend launch_liftoff.backends.claude_cli.ClaudeCliVision --events-out run1.jsonl
```

The directory holds JPEGs named by wall time (`20261220T135930Z.jpg`). The command needs a named
backend, so nothing live runs by default. It runs the recording through `run_modes_watch`. The
frames come from the file feed of `sources.file`: a frame is visible only at or before the
simulated now, and the clock moves only by the runner's own sleeps, one second at a time, so the
run sleeps no real time. After each second the command waits (in real time) until every look it
started has answered, so a slow backend only makes the run longer and the result does not change
from run to run. It reads no speech. Keep recordings of a webcast out of a repository: the
material is not ours.

`--backend` is a dotted path to one of three things. A class is called with no arguments (such
as `ClaudeCliVision`, the `claude` command). A function (an object with no `ask`) is called with
the recording path and returns the backend. Both are built by the command, so the command calls
their `close()` (if they have one, as `ClaudeCliPool` has) once at the end of the run, also after
an error. A ready object with `ask` is used as it is and is never closed: whoever made it closes
it. There is no default.

The delay is what a live watch would see. The simulated clock does not move while a look waits
for the model, so the command times each backend call in real (wall) time and adds it to the
`arrived_at` of that look's pulse in the event file (`frame_at` and the calls do not change).
`delay_s` is the detection time minus the first climbing frame, plus the wait of the look that
brought the call, in seconds with one decimal; `detected_at` includes it. By default the notifier
is a stub: nothing is sent or posted, and `--notify live` only prints the notice it would send.
The rows roll back unless you pass `--keep`. A kept row is marked `progress.extra["replay"] = true`
(`launch_liftoff.notify.is_replay(row)` reads it), so scores and a person can tell it from a live
watch. Every notice of a replay has `replay=True`.

### Send the notices of a replay to the host's notifier

```
python manage.py liftoff_replay RECORDING_DIR --net 2026-12-20T14:00:00Z \
    --backend myhost.vision.make_backend --notifier myhost.notify.make_notifier
```

`--notifier` takes a dotted path, as `--backend` does, to a class (made with no arguments), to a
function that takes no argument and returns a notifier (called once; for example
`myhost.notify.make_notifier`), or to a ready callable that takes one `Notification`. Each notice
then goes to that notifier with `replay=True`, and `NOTIFY` acts as `live` for the run, whatever
`--notify` says. What the notifier does (a post to a chat room, for example) is real. Without
`--notifier` nothing changes. A notifier error is printed (type and text) and does not end the
replay; with `--keep` the row holds it in `notify_error`. A class or factory result with a
`close()` is closed at the end.

### One summary of a replay (`--post`)

```
python manage.py liftoff_replay_events run1.jsonl --post --detection 123 --name "Test Rocket"
```

Both replay commands take `--post`. The command then prints one message (the run, a summary of the
replay, and an analysis against the live run) and hands it to the host's poster. `--detection ID`
names the live run that was replayed; `liftoff_replay_events` without it looks for the row that the
file name `<key>-a<attempt>.jsonl` names. `--live FILE` takes the live calls from an event file of
the live run instead of the stored `LiftoffCall` rows. Without `--live`, the message says that the live
calls are not known when there is no row, when the row is still `watching`, or when its outcome is
`liftoff` or `scrub` and it has no `LiftoffCall` row of that kind. Without `--post` nothing changes.
The message of `liftoff_replay` names the witnesses that it did not run, such as speech (a recording
has no audio). A change from the live result can come from a witness that did not run.

The poster is host code. Name it in `LAUNCH_LIFTOFF["REPLAY_POSTER"]` (`package.module.function`
or `package.module:function`; a host setting only, not in the admin). It is called once with the
`launch_liftoff.replay_report.ReplayReport` and raises when it cannot post.
`report.message(link_base, clean)` gives the text: `link_base` goes before `/d/sln-liftoff-run`, and
`clean` escapes the launch name, the signals and the end reason for your channel. The message
shows at most 12 calls of the replay and 12 compared calls (new and missing ones first), each part
with a count of the rest. The command prints the error of a poster and goes on, so keep secrets
(a webhook address) out of that text.

## What a notice carries

`Notification` has these fields at the end, both optional, so a host written for the older shape
works unchanged:

- `sheet`: one JPEG film strip of the run-up to the call, in time order (left to right, then top to
  bottom): up to 8 frames one second apart, the frame of the call last. Each frame is 480 pixels
  wide with a caption under it: its time (UTC, `HH:MM:SS`) and, when a look read that frame, the
  answer and its confidence (`no 0.90`, `yes 0.95`). A frame that a look read as yes has a bright
  border, and the last caption ends in `CALL`. Up to four frames stay in one row; more go in two
  rows (eight frames: 1920 by about 600 pixels). The strip is at most 900 000 bytes (a hold's
  strip, kept inside the row, at most 200 000): the JPEG quality falls from 80 to 40 first, then
  the frames shrink. A liftoff, a hold and a scrub get a
  strip when the look feed holds a frame near the call (a hold or a scrub that came from speech or
  the record alone still shows the frames, which may show nothing); a no-result shows the newest
  frames. With no frame at hand, `None`. The strip reads the look feed's own buffer (the newest 60
  seconds, one frame a second) when the call is made and keeps no frame of its own.
- `reasons`: one readable line for each signal behind the call, in time order, at most 8 lines of
  200 characters, for example `07:26:08 look yes 0.95: <the model's reason>`. Speech gives the
  words heard, an on-screen card its text, the Launch Library record its status (a hold that only
  the record gave says so). The clock witness never keeps the clock's reading, so a clock line says
  that the clock stopped. A no-result shows its last three looks.
- `replay`: `True` when the watch read a recording.
- `mode_changes`: the newest mode changes of the watch, oldest first, at most 20, one line each
  (`07:25:10 COUNTDOWN -> HOLD (launch record status changed)`, time in UTC; the cause is plain
  words: `NET moved`, `launch record status changed`, or the witness and kind that moved the
  watch). The first mode of a watch is not a change. The same list is in
  `progress.extra["engine"]["mode_changes"]` (a list of dicts with `at`, `from`, `to`, `cause`,
  `by`), so a replay carries it too. A move that a resumed watch derives again is not listed
  twice. A hold notice shows the list as it stands when the notice is built (a retry can show
  later moves).
- `heard`: the last lines of commentary the speech witness heard, oldest first, each with its time
  (`07:26:03 "...the words..."`): at most 6 lines of 160 characters, none older than 90 s before the
  call.
- `speech_verdict`: `agrees` (the audio gave the same event near the call: liftoff words for a
  liftoff, hold words or a hold read for a hold, called-off words for a scrub), `disagrees` (it
  gave another event: hold or scrub words near a liftoff; liftoff words or a count running on after
  a hold; liftoff, resume or counting words for a scrub; any event words when the watch ended with
  no call), `silent` (it listened and heard nothing that bears on the call), `not_run` (it never
  finished a listen: no audio, no transcriber, a recording with no sound) or `""` (a row with no
  such data). `speech_note` is one plain line of why. The verdict uses the phrase lists and the
  `read` and `countdown` pulses of the speech witness, no model call, and only what was heard before
  the notice went out; speech that comes later changes nothing and sends no second notice. The
  window for words that name another event is 15 s before to 10 s after the frame of the call
  (audio and frames are two time lines, measured 0.4 to 1.6 s apart, and a commentator speaks a few
  seconds either side of the first movement). Words that agree count only from 6 s before the
  frame to 10 s after it: a bare "liftoff" in early talk ("ten seconds to liftoff") must not agree,
  and the audio runs later than the frames, so real words land after the frame. The phrase lists are English, and so is the transcriber's default language (`"en"`).

The row keeps them in the columns and JSON it already had, so `retry_notification` and
`retry_event_notification` send the same notice: the picture of a liftoff or a scrub in
`evidence_sheet`, its lines in `progress.extra["reasons"]`, its commentary in `["heard"]` and
`["speech"]` (`[verdict, note]`), and the same for each hold in `progress.extra["hold_reasons"]`,
`["hold_sheets"]` (base64; only the newest hold keeps its picture: an older hold keeps its reasons
and its commentary, not its picture), `["hold_heard"]` and
`["hold_speech"]`. The commentary adds about 1 KB to a row. The picture is made by `engine/evidence.py`, which
imports Pillow inside the function that draws it: the host's API process, which imports `types` and `notify`, never loads
Pillow.

### Replay in a database that also runs live watches

`liftoff_replay --keep` keeps the detection row of the replay. The row is marked: its
`progress.extra["replay"]` is `True` (the admin list has a read-only `replay` column), and so is
`Notification.replay` in each notice the replay sends. The live paths ignore a marked row:
`due_watches` does not count a replay's liftoff as the end of the launch, `attempts.latest_rows`
(the retry and the refusal checks) never returns it, and `WatchRow.begin` does not adopt it. A
live watch of the same launch key starts, finishes and notifies as if the replay had not run.

A replay never touches a live row. It always makes a new row of its own, with the next free attempt
number for the key (the highest attempt of any row, replay or live, plus one), so an older row,
live or replay, never refuses it and two kept replays of one key both run. The only refusal is a
watch that is running for the key (the database allows one `watching` row for a key); a replay
leaves that row alone. Attempt numbers of live rows can therefore have gaps. Nothing in the app
assumes they do not.

What blocks and what does not:

- With `--keep` the command does not wrap the run in one transaction: the rows commit as a live
  watch commits them. Nothing waits on the replay, a live watch of the same key sees the marked row
  and skips it, and a replay that dies leaves a `watching` replay row that the next live watch of
  the key closes as `host_closed` before it starts its own row.
- Without `--keep` one open transaction holds the whole run, so it can roll back and keep nothing.
  The row is not visible to any other connection, and on PostgreSQL a live watch of the same key
  that inserts its own row during the run waits for the run to end. So the command refuses to start
  when `--net` is within 2 hours of the real time now, before or after (`NEAR_NOW_HOURS` in
  `liftoff_replay.py`), unless `--allow-near-now` is given: a replay of a launch in its live window
  has no use. A replay of a launch with a `--net` farther away, or any replay with `--keep`, does
  not meet a live watch.
- A live watch whose insert still fails on the unique key with no `watching` row to be seen (a row
  that has not committed) does not crash. It reads again once, then returns a refusal (no outcome,
  no steps, detail `contended`), the same shape as a lease held by another watch. The host's
  supervisor sees a watch that did not run and starts it again at its next tick.

`liftoff_replay` stores no event rows (`store_events=False`), so the command writes no `LiftoffCall`
or score row. A host that calls `run_modes_watch(replay=True)` with the default writes the calls of
the replay, and their scores, on the replay's own detection row and never on a live row. A replay
writes no truth. A host notifier that sends to real people must look at `Notification.replay` and
decide (`liftoff_replay --notifier` is how a replay sends at all).

### The log of a watch

The runner logs at INFO: the start of the watch (launch key, attempt, mode), the stream bound
(stream kind and the witnesses that run), each mode change with its cause (the witness and kind of
the pulse), each call with its signals, a request to end the watch, and the end (outcome and
reason, loop steps, frames, calls, model calls). A line holds the launch key and never a webcast
address or a launch name.

The output has one line for each call (`call: liftoff at <frame time> (+62.0 s in the recording)
signals=look seq=N`; hold, scrub and `climb_out_of_span` calls too) and then the result lines
(outcome, delay, calls, tokens, cost). The calls come from the event log replayed through a
fresh decider, so they are the live calls. `--events-out FILE` keeps that log (a new file or an
empty one) for `liftoff_replay_events`. `--status` sets the Launch Library status of the record
(default `Go for Launch`).
By default only the look witnesses run in a replay (`--witnesses look`: `look`, and the slow `look_slow` of `HOLD`); a recording whose replies are in call order (`replies.json`) needs this default. `--witnesses all` also runs the clock, text, light and motion witnesses (light and motion need the `wires` extra) on the simulated clock, and their reads use the backend too (a real backend is paid for them). The `stream_live` and speech witnesses never run: a recording has no live stream and no audio. The command prints the witnesses it replays and those it does not.

## The engine

`watch_launch(spec_for, deps, *, clock=None, sleep=time.sleep, stop=None)` hands the watch to the
runner that the host registered with `launch_liftoff.engine.hook.register_engine("modes",
runner)` (in practice `register_modes_engine()`, below). The runner gets the same `spec_for`,
`deps`, `clock`, `sleep` and `stop` as keyword arguments (after the first two), and its
`WatchResult` is returned. With no runner registered, `watch_launch` raises `LiftoffError`
("the modes engine is not built"). `watch_launch` has no `engine` argument; the `rules` engine,
and the `engine` argument that picked it, were removed.

### The modes engine

The runner is `launch_liftoff.engine.runner.run_modes_watch`. The host registers it once, for
example in `AppConfig.ready`:

```python
from launch_liftoff.engine.runner import register_modes_engine

register_modes_engine()  # options: params=EngineParams(...), event_dir="/var/log/liftoff"
```

`params` is the `EngineParams` of the design, passed on unchanged (a host that runs the look
slower sets `look_every_s` and `max_looks_in_flight`, and the `COUNTDOWN` tree reads the same
number when it pairs two yes looks). `event_dir` is optional: no setting names a folder for the event logs, so the host that wants them
gives one here. The runner writes one file for each launch and attempt,
`<event_dir>/<key>-a<attempt>.jsonl` (the key keeps `A-Z a-z 0-9 . _ -`; any other character
becomes `_`, so a key never leaves the folder), for `liftoff_replay_events`. A restart of the same
attempt appends to the same file and goes on from the last event number.

Each mode change is one more event in that log (file and table), with witness `engine`, kind
`mode` and a value `{"at", "from", "to", "cause", "by"}`. It takes the next number. It is not a
pulse of a witness: no tree reads it and `replay_calls` skips it, so it changes no call. A watch
with `store_events=False` stores no such event but keeps the list in `progress.extra["engine"]`.

A watch makes or takes the `LiftoffDetection` row and its lease, finds a
stream with the stream search (live check, dead list, site breaker), and then runs one loop, each
second, on one thread. That thread is the only one that touches the database:

- `PRE_LAUNCH` (the start): the record and the tick run. At NET - 30 s the time rule opens
  `COUNTDOWN`; a countdown heard in the speech opens it earlier. Neither opens it two minutes or
  more after the NET, with one exception, the late state below.
- The late state: two minutes or more after the NET, with the record status Go for Launch and a
  stream bound. Launch Library often moves the NET only after a late liftoff, so the watch goes
  on looking: in `PRE_LAUNCH` the slow look runs (`look_slow`, one look each `hold_look_every_s`,
  10 s) and the clock witness does not (it reads each `clock_read_every_s`, 2 s, so with it the
  cap below would end the watch about 55 minutes into the state). A hold then comes from the
  record or from speech only; a clock that stands still is not read. The clock runs again when
  the state ends (a NET move, a status other than Go), in `HOLD`, and in a `COUNTDOWN` that is
  not a late entry with status Go (see below). A slow
  yes, or a countdown heard in the speech, opens `COUNTDOWN`. Only a yes or a count newer than
  the entry into `PRE_LAUNCH` and not older than the start of the late state counts, so the yes
  that opened the last `COUNTDOWN` cannot open it again. With any other status (Hold, In
  Flight, TBD and so on) nothing changes. The state ends with the watch: the window end plus
  `GRACE`, a NET move, the host closes the launch, or the cap of model calls (`max_model_calls`,
  2000; the row then ends `budget`). One slow look is one model
  call, 360 an hour, so three hours of the late state cost 1080 calls, and a watch from NET - 60 s
  with three late hours about 1300 in all; the cap ends a late state after about 5 hours.
- `COUNTDOWN`: the strong-look witness runs, one look each second on the newest frames. Two yes
  looks in a row give one `liftoff` call. The row ends `liftoff`, the one notice goes out, and
  the liftoff time on it is the frame time of the second yes. A climb counts from two minutes
  before to two minutes after the NET. Two guards keep a weak first look from making the call
  (Tasks#2176). A look whose strip had fewer than four frames (the first looks after the witness
  starts: black tiles; the `frames` key of the look pulse) does not count, as a yes or as a no.
  Before the NET, two yes looks are not enough: the call needs a wire that is on, or a third yes
  in a row, and then comes at the third yes. From the NET on, two yes looks are enough. Two minutes after the NET with no call, the mode goes back
  to `PRE_LAUNCH`. A `COUNTDOWN` entered two minutes or more after the NET (from the late state,
  or from `HOLD`) counts its two minutes from the entry. When the record status at the entry was
  Go for Launch, the climb counts from the entry too, and an In Flight status set later in that
  `COUNTDOWN` does not change this; with any other status at the entry (Hold, In Flight) the
  climb counts around the NET only, so a late pair gives no call. A `COUNTDOWN` entered late
  with status Go runs no clock witness: past the NET the clock on screen often stands still, and
  a clock witness that starts at the entry would read it as stopped and give a hold during the
  climb. A hold from the record or from speech still works there.
- `HOLD`: a hold signal (the clock stopped, a hold read of the speech, a hold card of the text,
  or a Hold status in the record) moves the watch here from either mode. The call writes one
  `LiftoffEvent` (kind `hold`, `first_seen_at` = the frame time of the call) and sends one
  `hold` notice; a second hold in one watch is a second row. A hold that only the record gave
  carries the signal `from the record`. Leaving `HOLD` sets `resolved_at`. In `HOLD` the strong
  look is replaced by the slow look (`look_slow`, one look each `hold_look_every_s`); a slow yes
  moves the watch back to `COUNTDOWN`, where the fast look runs again. So does a spoken resume,
  the clock moving after a stop, or a clock that runs for 20 s. A scrub read of the speech sends
  a `scrub_pending` notice and opens a scrub; a second signal confirms it and ends the row with the
  outcome `scrub` (level `high` when a signal that is not speech agrees, `medium` when the second
  signal is the words again); the one notice shows the level (as the confidence) and the
  signals. A `record.net` pulse ends the watch with the outcome `net_moved`, except with a scrub
  open, where a move to another day confirms the scrub. A `climb_out_of_span` call is
  logged and never a notice.
- `EndWatch` ends the row with an outcome the module has (`net_moved`, `stream_ended`,
  `timeout`, `host_closed`, `window_closed`; an unknown reason gives `window_closed`).

**The live check.** The stream search tries each link of the launch in turn (YouTube first),
with the links, NET and window end of the record as it reads them at that step, so a link that
Launch Library adds during the wait is found by the same watch; a list left with no usable link
is a wait too (a watch starts only with one). A link is live when the site says live, its start time lies between NET - 12 h and the latest start
(NET + 1 h, or `window_end + GRACE` when that is later), its newest frame is not older than
`MAX_FRAME_AGE` and, when the site gives a position, two probes 30 s apart show time moving. The
12 h limit keeps out old recordings and 24/7 streams; a webcast that starts late inside the watch
passes. A link that is still upcoming, before or after the NET, is no failure: the watch waits
and probes again each 60 s (one request a minute for each link; a site that is asked too often
refuses, and a refusal stops the site for `REFUSAL_BREAKER_H` hours). A link that fails (a replay
or recording, a start time outside the limits, a stalled or ended stream, a refusal) goes on the
dead list of the watch and is not probed again; the other links are still tried, so a 24/7 link
does not stop the watch from waiting for the launch webcast.

The stream is searched for only while none is bound. The live check sleeps 30 s, and a second
check near the NET would stop the loop in the countdown, so a bound stream is not checked again
by the loop: a stream that dies shows as an ended frame feed (`stream_ended`) and as look errors
(`VISION_ERRORS_MAX`). The periodic live check moves to the `stream_live` witness on its own
thread (a later unit).

The limits are `MAX_WATCH_H`, `MAX_COST_USD` (the cost of the look calls, from the
reply tokens and `PRICES`), `VISION_ERRORS_MAX` (look errors in a row) and the stream failures
and the breaker. The `claude` command backend reports 0 `tokens_in` and `tokens_out`, so
`MAX_COST_USD` never stops a watch that uses it; `MAX_WATCH_H` is then the only limit. A decision tree that breaks its
contract is logged once for each message; after 100 events in a row the watch ends as
`vision_failed`. The engine saves `progress["extra"]["engine"]` (name, mode, event number)
every 15 s; after a restart the watch enters the saved mode with an empty window.

The columns of a detection row, as the modes engine fills them: `launch_key`, `attempt`, `state`
and `outcome` (the key, the try, `watching` or `done`, and how it ended); `started_at`,
`last_step_at`, `lease_until` and `ended_at` (the lease moves at each 15 s checkpoint);
`event_seen_at` and `lag_s` (the frame time of the call and the delay to it); `confidence` (the
level of a scrub call; a liftoff row has none); `stream_kind` and `stream_url`; `evidence` (the
last 20 end notes) and `evidence_sheet` (the picture of the call); `cost_usd` (the cost of the
model calls so far); **`calls`, the count of model calls of the watch** (look, slow look, clock,
text and speech reads, a failed call too), written at each checkpoint and at the end, live or
kept replay, and carried over a restart of the same attempt (a restart counts on from the larger of this column and `model_calls`, so the column never goes down); the same number is in
`progress["extra"]["engine"]["model_calls"]`; and `notify_*` (the one notice and its claim).

The row also holds the model tokens of the watch and what they would cost at API list prices,
written with `calls`: `input_tokens`, `cache_write_tokens` (5 minute and 1 hour writes),
`cache_read_tokens`, `output_tokens`, `model_usage` (for each model its calls, its five token
counts and `cost_usd` as text, or null with no price), `api_cost_usd` and `unpriced_calls`.
`api_cost_usd` is no bill (a subscription pays for the `claude` command), it never counts to
`MAX_COST_USD`, and it is a floor: `unpriced_calls` counts the model calls whose cost it does not
fully hold (a failed or unanswered call, a reply with no readable tokens or with tokens by model
that cannot all be read, a model with no price, a call made before these columns). All seven are null on a row that did not record them.
`progress` has two keys: `signals` (the signals of the call, for the notice) and `extra`
(`svc`, `engine`, `replay`, `reasons`, `heard`, `speech` and the hold keys). The keys of the
removed rules engine (`mode`, `tiles`, `hold`, `candidate` and the like) are not written to a
new row; an older row still holds them, nothing reads them, and nothing writes them again.

The default witnesses are the look, the slow look, the clock, the text witness (they need a
frame feed) and the speech witness (it needs `stream.audio` and `Deps.transcriber`; the
`whisper` extra is optional). A witness that the stream or the host cannot give is skipped with
one warning and the watch goes on. The live check (`stream_live`) and the `light` and `motion`
wires are built too; the wires need the `wires` extra.

**Blind wires and dead feeds.** A wire whose feed is stalled or has ended is blind, not off. The
light and motion witnesses then pulse `light.blind` and `motion.blind` (at once, again when the
state changes from `stalled` to `ended`, and then every 10 s of wall time: at most 360 pulses an
hour for each wire). While a wire is blind, the `COUNTDOWN` tree moves its `climb_after_s` no-wire
deadline later, by at most `BLIND_DEADLINE_EXTRA_S` (300 s, a constant in `trees/countdown.py`),
counted from the plain deadline (NET + `climb_after_s`, or entry + `climb_after_s` if later), not
from the start of the blindness. After that it leaves `COUNTDOWN` for `PRE_LAUNCH` as the deadline does, with a `wires_blind_exit`
note that says the wires were blind. From the first state pulse after the feed is back, the plain
deadline applies. A call row stores `null` for a wire with no pulse since its feed went blind. When
a feed was dead or stalled as a call was decided, the call carries one more signal, `feeds:` and
the feeds joined with `+` (`look_stalled`, `look_ended`, `light_stalled`, `motion_ended`,
`audio_ended`), for example `feeds:light_stalled+motion_stalled`; the notice and the call row show
it. A watch with healthy feeds has no such signal. `PRE_LAUNCH` and `HOLD` run no wire, so
blindness changes nothing there. The speech witness logs one INFO line when its audio ends for good.

## Tests

`uv run pytest`. No test opens a network connection or starts `yt-dlp` or `ffmpeg`.

`make lint` runs `ruff` and `lint-imports`. The import rules are in `pyproject.toml`
(`[tool.importlinter]`):

- The engine imports no Django and no persistence module (`engine/persist.py` is the one
  exception, until Tasks#1861). The rule checks direct imports only: `engine.hook` and
  `engine.runner` still reach Django through `conf`, `scorer` and `truth`. Tasks#1861 ends this limit.
- Sources, transcribers and backends import nothing from the engine but its feeds.
- No import cycles, checked between the siblings of each package. Four named cycles are listed in
  the file with their owners; the `persist.py` one is the real cycle engine, attempts, engine.

Licence: Apache 2.0.
