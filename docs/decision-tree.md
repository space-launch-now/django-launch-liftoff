# The decision tree of the modes engine

The modes engine decides liftoff, hold and scrub. A watch is always in one mode. The mode table
(`src/launch_liftoff/engine/modes.py`, `DEFAULT_ROWS`) names, for each mode, the witnesses that
run, the tree that decides and the modes it may move to. The trees are in
`src/launch_liftoff/engine/trees/`. The runner (`src/launch_liftoff/engine/runner.py`,
`engine_parts`) joins them, and adds some rules of its own. The decider
(`src/launch_liftoff/engine/decider.py`) feeds each event to the tree of the current mode.

The code is the truth. `tests/test_decision_tree_doc.py` compares the diagram and the
constants table of this page with the code, and fails when they drift apart.

The same trees are drawn on the whiteboard
[Liftoff detector state map](https://claude.ai/artifact/HL6tLDsE5jVhRdrRhxJ8Jx), with the
reasons and the measured figures behind each rule. When a rule changes, change the whiteboard
first, then this page.

## The modes and their moves

Each arrow is an exit of the mode table. The label says what causes it.

```mermaid
stateDiagram-v2
    [*] --> PRE_LAUNCH
    PRE_LAUNCH --> COUNTDOWN : NET 30 s away, a count heard, or a late slow yes
    PRE_LAUNCH --> HOLD : hold signal or scrub words
    PRE_LAUNCH --> ENDED : end status, or NET moved over 5 min ahead
    COUNTDOWN --> LIFTOFF_CONFIRMED : two yes looks in a row in the climb span
    COUNTDOWN --> HOLD : hold signal or scrub words
    COUNTDOWN --> PRE_LAUNCH : NET moved over 30 s ahead, or 2 min past NET with no wire on
    COUNTDOWN --> ENDED : end status
    HOLD --> COUNTDOWN : count on again, or a slow yes
    HOLD --> SCRUBBED : second scrub signal
    HOLD --> LIFTOFF_CONFIRMED : two yes looks in a row while a scrub is open
    HOLD --> ENDED : end status, or NET moved
    LIFTOFF_CONFIRMED --> [*]
    SCRUBBED --> [*]
    ENDED --> [*]
```

`PRE_LAUNCH` is the start mode (`ModeTable.start`). `LIFTOFF_CONFIRMED`, `SCRUBBED` and `ENDED`
are final: they run no witness and have no tree, and the decider takes no more events.

"End status" is the status exit: the Launch Library record turns to Success, Failure, Partial
Failure, TBD or TBC (see "Rules outside the trees").

## How a tree runs

- The decider sorts events by frame time, not by arrival (`decider.py`, `Decider.feed`).
- An event more than `LATE_LIMIT_S` (30 s) older than the newest frame is dropped.
- The window holds the last 30 s of events. The newest pulse of each kind in `keep_latest` stays
  longer: `record.baseline`, `record.net`, `record.status` and the clock `stopped`
  (`runner.py`, `engine_parts`).
- The tree reads the whole window again on each event. The decider gives each call once and drops
  repeats. A call is final.
- One event can move the watch more than once (for example, `COUNTDOWN` to `HOLD` and then the
  `HOLD` tree runs on the same window). A run that enters one mode twice is a loop and raises
  `TreeError`.
- `PRE_LAUNCH` and `COUNTDOWN` are rule lists joined by `prelaunch.compose`: the rules run in
  order, and the first rule that moves the mode ends the run. So a hold wins over a liftoff in
  the same run.
- `HOLD` runs the status exit first (also `compose`), then `hold_tree`. `hold_tree` collects every
  exit that is true and takes the one with the earliest frame time. A tie goes by rank: liftoff,
  scrub, NET move, count on again, slow look.

"Newer than the entry" below means: newer than `ModeState.entered_at`, the time the watch entered
the mode. For speech, the time of the words counts (`pulses.said_at`), not the time of the read.

## PRE_LAUNCH

The start mode. No look runs here, and no liftoff call is possible.

| Witness | Rate |
| --- | --- |
| `stream_live` | one live check each `prelaunch_live_check_every_s` (30 s) |
| `speech` | audio in chunks of `speech_chunk_s` (5 s); a read on a phrase, on a request, or each `speech_timed_read_s` (30 s) while words come |
| `clock` | one read each `clock_read_every_s` (2 s) |
| `record`, `tick` | the runner loop, each second (not witnesses of the row) |

In the late state the runner changes this list (see "Rules outside the trees").

Exits, in the order the rules run (`runner.py`, `engine_parts`, then `trees/prelaunch.py`,
`register`):

| Exit | Signal(s) | Guards | Target mode | Call | Notice / row outcome |
| --- | --- | --- | --- | --- | --- |
| Status exit (`trees/signals.py`, `status_exit`) | `record.status` turns to an end status | the oldest end status in the window | `ENDED` | none; `EndWatch("status_exit:<status>")` | row ends `host_closed` |
| Scrub notice (`trees/scrub.py`, `pending_rule`) | a speech read with `called_off` true | newer than the last `count_resumed`; no scrub open | `HOLD` | `scrub_pending` | hold row with the "Scrub called (not confirmed)" notice |
| Hold (`runner.py`, `_hold_rule`; `trees/signals.py`, `hold_exit`) | clock `stopped`; speech read with `hold` true; text with `hold_card` true; record status Hold | one signal is enough; newer than the entry (in the start mode every signal counts); signals within `SAME_SECOND_S` (1 s) of the first are one call | `HOLD` | `hold` (`from_record` when only the record gave it) | hold row and one hold notice |
| NET moved far (`trees/prelaunch.py`, `net_move_end_rule`) | the newest NET pulse is a `record.net` move | new NET more than `prelaunch_net_move_end_s` (300 s) after the tick | `ENDED` | none; `EndWatch("net_moved")` | row ends `net_moved` |
| Count heard (`trees/prelaunch.py`, `heard_countdown_rule`) | speech `countdown` pulse (three numbers in a row, `COUNT_MIN_RUN`) | newer than the entry; past the climb span only in the late state, and not older than its start | `COUNTDOWN` | none | none |
| Late slow yes (`trees/prelaunch.py`, `late_look_rule`) | a look with `yes` and `slow` true | late state only; not older than NET + `climb_after_s`; newer than the entry | `COUNTDOWN` | none | none |
| Time rule (`trees/prelaunch.py`, `time_rule`) | the tick and the NET of the newest record pulse | `-climb_after_s < NET - now <= countdown_opens_s` (30 s) | `COUNTDOWN` | none | none |

"Now" is the frame time of the newest `tick` pulse.

The row does not name the `text` witness, so a hold card reaches this mode only if a text pulse
comes in anyway. The code does not say whether that can happen.

## COUNTDOWN

| Witness | Rate |
| --- | --- |
| `look` | one look each `look_every_s` (1 s), over `look_frames` (4) frames `look_frame_step_s` (1 s) apart |
| `light`, `motion` | the wires, on their own feed at 5 frames a second (`witnesses/wires.py`, `FPS`); they need the `wires` extra |
| `clock` | one read each `clock_read_every_s` (2 s) |
| `speech` | as in `PRE_LAUNCH`; from T-0 to the end of the climb span the runner also asks for a read each `speech_hold_read_s` (10 s) (`read_requests.py`) |

A `COUNTDOWN` entered `climb_after_s` or more after the NET, with record status Go for Launch at
the entry, runs no clock (`trees/prelaunch.py`, `witnesses_for`).

Exits, in the order the rules run (`runner.py`, `engine_parts`, then
`trees/countdown.py`, `countdown_tree`):

| Exit | Signal(s) | Guards | Target mode | Call | Notice / row outcome |
| --- | --- | --- | --- | --- | --- |
| Status exit (`trees/signals.py`, `status_exit`) | `record.status` turns to an end status | as in `PRE_LAUNCH` | `ENDED` | none; `EndWatch("status_exit:<status>")` | row ends `host_closed` |
| Scrub notice (`trees/scrub.py`, `pending_rule`) | a speech read with `called_off` true | as in `PRE_LAUNCH` | `HOLD` | `scrub_pending` | hold row with the scrub notice |
| Hold (`runner.py`, `_hold_rule`) | as in `PRE_LAUNCH` | newer than the entry; the same-hold rule can drop the call | `HOLD` | `hold`, or none for the same hold | hold row and one hold notice; for the same hold, the last hold row opens again with no notice |
| Liftoff (`trees/countdown.py`, `liftoff_rule`) | two `look` pulses with `yes` true | in a row: 0 s < gap <= `look_every_s` x `LOOK_GAP_FACTOR` (1.5 s); a look with fewer than `look_frames` (4) frames does not count; second yes inside the climb span, from `climb_before_s` (120 s) before to `climb_after_s` (120 s) after the NET; before the NET, a wire that is on or `EARLY_YES_RUN` (3) yes in a row, and the call comes at the third yes | `LIFTOFF_CONFIRMED` | `liftoff`, at the frame time of the second (or third) yes | row ends `liftoff`; one notice |
| Climb out of span (`trees/countdown.py`, `liftoff_rule`) | a yes pair outside the climb span, and no pair inside | none | no move | `climb_out_of_span` (a note) | logged only; no notice |
| NET moved (`trees/countdown.py`, `_net_moved`) | a `record.net` pulse newer than the entry | the newest NET is more than `net_move_exit_s` (30 s) after the tick | `PRE_LAUNCH` | none | none |
| No wire on (`trees/countdown.py`, `_wire_exit`) | the tick | now >= NET + `climb_after_s` (or entry + `climb_after_s` for a late entry); no wire on; no wire blind | `PRE_LAUNCH` | none | none |
| Wires blind (`trees/countdown.py`, `_wire_exit`) | `light.blind` or `motion.blind` | as above, but a blind wire moves the deadline later by up to `BLIND_DEADLINE_EXTRA_S` (300 s) | `PRE_LAUNCH` | `wires_blind_exit` (a note) | kept in `progress`; no notice, no call row |

The climb span after a late entry: when the mode was entered `climb_after_s` or more after the
NET and the record status at the entry was Go for Launch, the span runs from the entry to the
entry plus `climb_after_s` (`trees/prelaunch.py`, `late_go_entry`). With any other status at the
entry, the span stays around the NET.

A wire is on when its newest `light` or `motion` pulse says `on`. With no pulse it is off. A wire
that is on keeps the mode open.

## HOLD

| Witness | Rate |
| --- | --- |
| `look_slow` | one look each `hold_look_every_s` (10 s), marked `slow` |
| `clock` | one read each `clock_read_every_s` (2 s) |
| `speech` | a read each `speech_hold_read_s` (10 s) while words come; `READ_GAP_S` (10 s) is the floor |
| `text` | one read each `text_read_every_s` (5 s); it gives `hold_card` and `scrub_card` |
| `stream_live` | one live check each `prelaunch_live_check_every_s` (30 s) |

While a scrub is open, the runner also runs `look` (one look each second) beside the slow look
(`runner.py`, `_wanted`).

A scrub is "open" from a `scrub_pending` call until the next `count_resumed` call
(`trees/scrub.py`, `pending`). The state lives in the calls, so it outlives the 30 s window.

First, the status exit runs (`runner.py`, `_hold_tree_with_status_exit`). Then `hold_tree`
(`trees/hold.py`) gives the scrub notice, if any, and then the exit with the earliest frame time.
The rows below are in the rank order that settles a tie at the same frame time.

| Exit | Signal(s) | Guards | Target mode | Call | Notice / row outcome |
| --- | --- | --- | --- | --- | --- |
| Status exit (`trees/signals.py`, `status_exit`) | `record.status` turns to an end status | runs before the tree | `ENDED` | none; `EndWatch("status_exit:<status>")` | row ends `host_closed` |
| Scrub notice (`trees/scrub.py`, `pending_call_in_hold`) | a speech read with `called_off` true | no scrub open; newer than the last `count_resumed` | no move | `scrub_pending` | hold row with the scrub notice |
| 0 Liftoff (`trees/hold.py`, `_liftoff_exit`) | two fast `look` pulses with `yes` true | a scrub is open; the same rule and guards as `COUNTDOWN`; slow looks are left out of the pair | `LIFTOFF_CONFIRMED` | `liftoff` | row ends `liftoff`; one notice |
| 1 Scrub (`trees/hold.py`, `_scrub_exit`; `trees/scrub.py`, `confirmations`) | a second signal: the called-off words again in a later sentence; a `scrub_card` (any time after the words, or up to `SCRUB_CARD_WINDOW_S` (60 s) before them); a NET move to another UTC day; the source says the broadcast ended | a scrub is open; newer than the last `count_resumed`; a stopped clock is no signal | `SCRUBBED` | `scrub`, at the time of the first words; level `high` when a signal that is not speech agrees, else `medium` | row ends `scrub`; one notice with the level |
| 2 NET moved (`trees/hold.py`, `_net_exit`) | a `record.net` pulse newer than the entry | with a scrub open, a move to another day is the scrub signal instead | `ENDED` | none; `EndWatch("net_moved")` | row ends `net_moved` |
| 3 Count on again (`trees/hold.py`, `_resume_exit`) | a speech read with `resumed` true; a clock `moving` after a `stopped` in this hold; with no stop and no scrub open, a clock that runs `hold_clock_run_s` (20 s) with no gap over `_RUN_GAP_S` (10 s); with a scrub open, a `moving` whose `restarted_at` is after the words and that is newer than the reply | newer than the newest clock stop or spoken hold (a card or a record status does not count there); with a scrub open, newer than the scrub words | `COUNTDOWN` | none; with a scrub open, `count_resumed` | open holds resolved; with a scrub open, a hold row with the "Count resumed" notice |
| 4 Slow yes (`trees/hold.py`, `_look_exit`) | a `look` with `yes` and `slow` true | strictly newer than the entry; newer than the newest clock stop or spoken hold; counts also while the clock shows `stopped` | `COUNTDOWN`, with `by="look"` | none; with a scrub open, `count_resumed` | open holds resolved; with a scrub open, the "Count resumed" notice |

When the watch moves back to `COUNTDOWN`, the new mode counts from the resume time or from just
after the newest hold signal, whichever is later (`trees/hold.py`, `_count_on`). So a hold signal
that the resume answered does not move the watch back to `HOLD`.

## LIFTOFF_CONFIRMED, SCRUBBED, ENDED

These modes are final. They run no witness and have no exits. The runner ends the row:

- `LIFTOFF_CONFIRMED`: outcome `liftoff`, one notice, liftoff time = the frame time of the call.
  The runner then stops the witnesses and reads only the spec while the truth tail is open
  (`TRUTH_TAIL_S`).
- `SCRUBBED`: outcome `scrub`, one notice with the level.
- `ENDED`: the outcome comes from the `EndWatch` reason (`runner.py`, `outcome_for_end`):
  `net_moved` gives `net_moved`; `status_exit:<status>` gives `host_closed`; a reason not in
  `_END_OUTCOMES` gives `window_closed`.

## Rules outside the trees

### The same hold (`runner.py`, `_same_hold`, `_hold_rule`)

A hold call in `COUNTDOWN` is dropped (the move to `HOLD` stays) when all of these are true:

- the watch came to `COUNTDOWN` from `HOLD`;
- the hold call is less than `SAME_HOLD_COUNT_RAN_S` (20 s) after the entry into `COUNTDOWN`, or
  less than `SAME_HOLD_AFTER_LOOK_S` (120 s) when a slow look alone made that move (`by="look"`);
- of the `hold` and `count_resumed` calls so far, the last one is a `hold`.

The runner then opens the last hold row again (`persist.WatchRow.reopen_hold`). There is no
second notice. After a `count_resumed` notice, the next hold is a new hold.

### The status exit (`trees/signals.py`, `status_exit`; `runner.py`, `engine_parts`)

In `PRE_LAUNCH`, `COUNTDOWN` and `HOLD` the status exit runs first. A record status of Success,
Failure, Partial Failure, TBD or TBC (`END_STATUSES`) ends the watch before any hold or liftoff in
the same run. Hold and Go for Launch end nothing. The row ends `host_closed`.

### The late state (`trees/prelaunch.py`, `late_watch`, `witnesses_for`; `runner.py`, `_wanted`)

The late state holds when the mode is `PRE_LAUNCH`, the tick is `climb_after_s` (120 s) or more
past the NET, and the newest record status is Go for Launch. Then:

- the runner starts `look_slow` (`LATE_WITNESSES`) and stops `clock` (`LATE_DROPPED`);
- a hold comes only from the record or from speech;
- a slow yes or a heard count opens `COUNTDOWN`, and that `COUNTDOWN` is a late entry.

The state ends when the NET moves or the status is no longer Go.

### The end of the watch (`runner.py`, `_check_limits`, `_account`, `_step`)

The runner ends the row on these, with no move of the decider:

| Cause | Outcome |
| --- | --- |
| `MAX_WATCH_H` since the row started | `timeout` |
| `in_flight_limit_s` (60 s) after In Flight with no liftoff call | `timeout` |
| `MAX_COST_USD` reached, or `max_model_calls` (2000) model calls | `budget` |
| NET later than the first NET by more than `LONG_DELAY`, or on another day (not while a scrub is open and the move is to another day) | `net_moved` |
| now later than the window end plus `GRACE` | `window_closed` |
| the frame feed ended | `stream_ended` |
| a `stream_lost` pulse; in `HOLD` only when the source says the broadcast ended and no scrub is open (with a scrub open it is the scrub signal) | `stream_ended` |
| `VISION_ERRORS_MAX` look errors in a row | `vision_failed` |
| a tree breaks its contract on `TREE_ERRORS_MAX` (100) events in a row | `vision_failed` |
| the host drops or closes the launch (not while the record shows In Flight) | `host_closed` |

### Late events (`decider.py`, `Decider.feed`, `_prune`)

The decider drops an event whose frame time is more than `LATE_LIMIT_S` (30 s) behind the newest
frame time in the window. It prunes the window to the same 30 s, but keeps the newest pulse of
each `keep_latest` kind.

## Constants

Values are in the unit given. A setting name means the `LAUNCH_LIFTOFF` setting (and the admin
row) fills the number; `-` means the number is set in code only. Python paths are what the test
imports.

| Name | Value | Unit | Python path | Setting | What it does |
| --- | --- | --- | --- | --- | --- |
| `countdown_opens_s` | 30 | s | `launch_liftoff.engine.params.EngineParams.countdown_opens_s` | `COUNTDOWN_OPENS_S` | `PRE_LAUNCH` opens `COUNTDOWN` this long before the NET |
| `net_move_exit_s` | 30 | s | `launch_liftoff.engine.params.EngineParams.net_move_exit_s` | `NET_MOVE_EXIT_S` | a NET moved more than this ahead sends `COUNTDOWN` back to `PRE_LAUNCH` |
| `prelaunch_net_move_end_s` | 300 | s | `launch_liftoff.engine.params.EngineParams.prelaunch_net_move_end_s` | `PRELAUNCH_NET_MOVE_END_S` | a NET moved more than this past the tick ends the watch in `PRE_LAUNCH` |
| `climb_before_s` | 120 | s | `launch_liftoff.engine.params.EngineParams.climb_before_s` | `CLIMB_BEFORE_S` | the climb span starts this long before the NET |
| `climb_after_s` | 120 | s | `launch_liftoff.engine.params.EngineParams.climb_after_s` | `CLIMB_AFTER_S` | the climb span ends this long after the NET; also the no-wire deadline and the start of the late state |
| `clock_still_s` | 30 | s | `launch_liftoff.engine.params.EngineParams.clock_still_s` | `CLOCK_STILL_S` | the clock must stand this long before it pulses `stopped` |
| `clock_moving_s` | 3 | s | `launch_liftoff.engine.params.EngineParams.clock_moving_s` | - | the clock pulses `moving` only while its text changed within this |
| `clock_gap_s` | 10 | s | `launch_liftoff.engine.params.EngineParams.clock_gap_s` | - | reads further apart than this do not count as standing |
| `clock_read_every_s` | 2 | s | `launch_liftoff.engine.params.EngineParams.clock_read_every_s` | `CLOCK_READ_EVERY_S` | the clock read rate |
| `hold_clock_run_s` | 20 | s | `launch_liftoff.engine.params.EngineParams.hold_clock_run_s` | - | in `HOLD` with no stop, a clock that runs this long ends the hold |
| `look_every_s` | 1 | s | `launch_liftoff.engine.params.EngineParams.look_every_s` | `LOOK_EVERY_S` | the look rate in `COUNTDOWN` |
| `look_frames` | 4 | frames | `launch_liftoff.engine.params.EngineParams.look_frames` | `LOOK_FRAMES` | frames in a look; a look with fewer does not count for a liftoff |
| `look_frame_step_s` | 1 | s | `launch_liftoff.engine.params.EngineParams.look_frame_step_s` | `LOOK_FRAME_STEP_S` | the time between the frames of one look |
| `hold_look_every_s` | 10 | s | `launch_liftoff.engine.params.EngineParams.hold_look_every_s` | `HOLD_LOOK_EVERY_S` | the slow look rate (in `HOLD` and the late state) |
| `text_read_every_s` | 5 | s | `launch_liftoff.engine.params.EngineParams.text_read_every_s` | `TEXT_READ_EVERY_S` | the text read rate |
| `speech_window_s` | 60 | s | `launch_liftoff.engine.params.EngineParams.speech_window_s` | `SPEECH_WINDOW_S` | a speech read covers this much audio |
| `speech_chunk_s` | 5 | s | `launch_liftoff.engine.params.EngineParams.speech_chunk_s` | `SPEECH_CHUNK_S` | the speech audio chunk |
| `speech_timed_read_s` | 30 | s | `launch_liftoff.engine.params.EngineParams.speech_timed_read_s` | - | the longest time between speech reads while words come |
| `speech_hold_read_s` | 10 | s | `launch_liftoff.engine.params.EngineParams.speech_hold_read_s` | - | the same in `HOLD`, and from T-0 to the end of the climb span |
| `no_liftoff_read_after_s` | 20 | s | `launch_liftoff.engine.params.EngineParams.no_liftoff_read_after_s` | - | a speech read is asked this long after T-0 with no liftoff |
| `prelaunch_live_check_every_s` | 30 | s | `launch_liftoff.engine.params.EngineParams.prelaunch_live_check_every_s` | `PRELAUNCH_LIVE_CHECK_EVERY_S` | the `stream_live` check rate |
| `in_flight_limit_s` | 60 | s | `launch_liftoff.engine.params.EngineParams.in_flight_limit_s` | `IN_FLIGHT_LIMIT_S` | the watch ends this long after In Flight with no liftoff call |
| `max_model_calls` | 2000 | calls | `launch_liftoff.engine.params.EngineParams.max_model_calls` | - | the cap on model calls in one watch |
| `LATE_LIMIT_S` | 30 | s | `launch_liftoff.engine.decider.LATE_LIMIT_S` | - | the decider drops events this far behind, and keeps this much window |
| `SAME_SECOND_S` | 1 | s | `launch_liftoff.engine.trees.signals.SAME_SECOND_S` | - | hold signals this close are one hold call |
| `LOOK_GAP_FACTOR` | 1.5 | look steps | `launch_liftoff.engine.trees.countdown.LOOK_GAP_FACTOR` | - | two looks are in a row when at most this many look steps apart |
| `EARLY_YES_RUN` | 3 | looks | `launch_liftoff.engine.trees.countdown.EARLY_YES_RUN` | - | yes looks in a row a call before the NET needs with no wire on |
| `BLIND_DEADLINE_EXTRA_S` | 300 | s | `launch_liftoff.engine.trees.countdown.BLIND_DEADLINE_EXTRA_S` | - | blind wires move the no-wire deadline later by at most this |
| `SCRUB_CARD_WINDOW_S` | 60 | s | `launch_liftoff.engine.trees.scrub.SCRUB_CARD_WINDOW_S` | - | a scrub card this long before the words still confirms the scrub |
| `_RUN_GAP_S` | 10 | s | `launch_liftoff.engine.trees.hold._RUN_GAP_S` | - | a gap in `moving` pulses longer than this starts the clock run again |
| `SAME_HOLD_COUNT_RAN_S` | 20 | s | `launch_liftoff.engine.runner.SAME_HOLD_COUNT_RAN_S` | - | a hold this soon after the count came back is the same hold |
| `SAME_HOLD_AFTER_LOOK_S` | 120 | s | `launch_liftoff.engine.runner.SAME_HOLD_AFTER_LOOK_S` | - | the same, when a slow look alone brought the count back |
| `TREE_ERRORS_MAX` | 100 | events | `launch_liftoff.engine.runner.TREE_ERRORS_MAX` | - | tree failures in a row that end the watch |
| `READ_GAP_S` | 10 | s | `launch_liftoff.engine.witnesses.speech.READ_GAP_S` | - | the shortest time between two speech reads |
| `COUNT_MIN_RUN` | 3 | numbers | `launch_liftoff.engine.witnesses.speech.COUNT_MIN_RUN` | - | numbers in a row that make a heard count |
| `LONG_DELAY` | 10800 | s | - | `LONG_DELAY` | a NET later than the first NET by more than this ends the watch |
| `GRACE` | 1800 | s | - | `GRACE` | the watch ends this long after the window end |
| `MAX_WATCH_H` | 8 | h | - | `MAX_WATCH_H` | the longest watch |
| `VISION_ERRORS_MAX` | 10 | errors | - | `VISION_ERRORS_MAX` | look errors in a row that end the watch |
