"""The pure rules (plan sections 7, 9 and 12). No I/O, no Django, no clock.

``evaluate(progress, observation, spec, now)`` takes the watch's saved progress and what one
step saw, and returns a ``Decision``. It never changes its inputs. Part C applies the
decision to the rows.

How a liftoff is confirmed (plan 7.2, rule 4). The fast model's tiles make a *candidate* when
rules 1 to 3 hold. ``Decision.want_strong_look`` then asks for the strong model to read the
sheet. The strong reads arrive in ``Observation.strong_reads`` (one entry per look, oldest
first, so the look at the candidate's sheet may come in the same step as the look at the
next sheet). The candidate stores each look. Liftoff is final when two looks, the second one
newer than the first, both show the climb with the same airborne tiles where they overlap.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from launch_liftoff.timeutil import iso, parse_iso
from launch_liftoff.types import (
    AIRBORNE_STATES,
    PRE_LIFTOFF_STATES,
    ClockReading,
    Decision,
    HoldOpened,
    LaunchSpec,
    Mode,
    Observation,
    Progress,
    TileReading,
)

CLIMB_TILES = 3  # rule 1 with a clock
NO_CLOCK_CLIMB_TILES = 5  # plan 7.3
PRE_TILES = 2  # pad or ignition tiles before the climb
CLOCK_NEAR_S = 30.0  # a T+ tile must lie within this of the climb
WINDOW_BEFORE = timedelta(minutes=10)
WINDOW_AFTER = timedelta(minutes=30)
NO_CLOCK_WINDOW_BEFORE = timedelta(minutes=5)
NO_CLOCK_LOOKBACK = timedelta(minutes=10)
CANDIDATE_TTL = timedelta(minutes=5)
SCRUB_CARD_GAP_S = 15.0
HOLD_READS = 3
HOLD_SPAN_S = 20.0
RECYCLE_JUMP_S = 10  # a jump back of at least this many seconds is a recycle
CLOCK_GONE_AFTER = timedelta(minutes=5)
MAX_TILES = 180
MAX_CLOCK_READS = 180
CLOSE_CLOCK_S = 600  # the clock reads inside T-10:00
CLOCK_FRESH = timedelta(minutes=2)
OVERLAP_S = 1.0  # tiles this close in time are the same frame

SIGNAL_NO_CLOCK = "no clock on screen"

# Defaults for the settings that the host reads from conf; part C passes the real values.
DEFAULT_GRACE = timedelta(minutes=30)
DEFAULT_CLOSE_BEFORE = timedelta(minutes=10)
DEFAULT_CLOSE_AFTER = timedelta(minutes=10)


def evaluate(
    progress: Progress,
    observation: Observation,
    spec: LaunchSpec,
    now: datetime,
    *,
    grace: timedelta = DEFAULT_GRACE,
    close_before: timedelta = DEFAULT_CLOSE_BEFORE,
    close_after: timedelta = DEFAULT_CLOSE_AFTER,
) -> Decision:
    """Apply the plan's rules to one step. Pure: the same inputs give the same decision."""
    p = Progress.from_dict(copy.deepcopy(progress.to_dict()))
    notes: list[str] = []

    _ingest_tiles(p, observation)
    _ingest_scrub(p, observation)
    new_reads = _ingest_clock(p, observation, notes)
    hold_opened, hold_resolved = _update_hold(p, new_reads, notes)

    liftoff = _update_liftoff(p, observation, spec, now, notes)
    if liftoff is not None:
        confidence, event_seen_at, signals = liftoff
        p.mode = "close"
        return Decision(
            progress=p,
            done=True,
            outcome="liftoff",
            confidence=confidence,
            event_seen_at=event_seen_at,
            signals=signals,
            hold_opened=hold_opened,
            hold_resolved=hold_resolved,
            next_mode="close",
            evidence=_evidence(p, observation, now, notes),
        )

    scrub = _scrub_verdict(p, observation, spec, now, notes)
    if scrub is not None:
        confidence, signals = scrub
        return Decision(
            progress=p,
            done=True,
            outcome="scrub",
            confidence=confidence,
            signals=signals,
            hold_opened=hold_opened,
            hold_resolved=hold_resolved,
            next_mode=p.mode,
            evidence=_evidence(p, observation, now, notes),
        )

    mode = choose_mode(p, spec, now, close_before=close_before, close_after=close_after)
    p.mode = mode
    if now > spec.window_end + grace:
        notes.append("window_closed")
        return Decision(
            progress=p,
            done=True,
            outcome="window_closed",
            hold_opened=hold_opened,
            hold_resolved=hold_resolved,
            next_mode=mode,
            evidence=_evidence(p, observation, now, notes),
        )
    return Decision(
        progress=p,
        hold_opened=hold_opened,
        hold_resolved=hold_resolved,
        want_strong_look=p.candidate is not None,
        want_transcript_check=bool(p.scrub_cards) or p.scrub_suspected,
        next_mode=mode,
        evidence=_evidence(p, observation, now, notes),
    )


def choose_mode(
    progress: Progress,
    spec: LaunchSpec,
    now: datetime,
    *,
    close_before: timedelta = DEFAULT_CLOSE_BEFORE,
    close_after: timedelta = DEFAULT_CLOSE_AFTER,
) -> Mode:
    """Plan 7.1: close from NET-10 min to NET+10 min, or while the clock reads inside T-10:00."""
    if spec.net - close_before <= now <= spec.net + close_after:
        return "close"
    if progress.candidate is not None:
        return "close"
    if progress.clock_reads:
        last = progress.clock_reads[-1]
        reading = ClockReading(last["seconds"], last.get("text", ""))
        age = now - parse_iso(last["t"])
        if reading.is_minus and -CLOSE_CLOCK_S <= reading.seconds < 0 and age <= CLOCK_FRESH:
            return "close"
    return "far"


# --- Ingest -------------------------------------------------------------------------------


def _ingest_tiles(p: Progress, obs: Observation) -> None:
    by_t = {tile["t"]: tile for tile in p.tiles}
    for tile in obs.tiles:
        by_t[iso(tile.taken_at)] = {
            "t": iso(tile.taken_at),
            "state": tile.state,
            "clock": tile.clock.seconds if tile.clock else None,
            "clock_text": tile.clock.text if tile.clock else "",
        }
    ordered = sorted(by_t.values(), key=lambda tile: parse_iso(tile["t"]))
    p.tiles = ordered[-MAX_TILES:]


def _ingest_scrub(p: Progress, obs: Observation) -> None:
    for tile in obs.tiles:
        if tile.scrub_card and iso(tile.taken_at) not in p.scrub_cards:
            p.scrub_cards.append(iso(tile.taken_at))
    p.scrub_cards.sort(key=parse_iso)
    call = obs.scrub_call
    if call is not None and call.called_off:
        entry = {"t": iso(call.at or obs.observed_at), "quote": call.quote}
        if entry not in p.scrub_calls:
            p.scrub_calls.append(entry)


def _ingest_clock(p: Progress, obs: Observation, notes: list[str]) -> list[dict[str, Any]]:
    """Add clock reads newer than the last stored one, count recycles, return the new reads."""
    fresh = sorted(
        (tile for tile in obs.tiles if tile.clock is not None), key=lambda tile: tile.taken_at
    )
    new_reads: list[dict[str, Any]] = []
    for tile in fresh:
        assert tile.clock is not None
        if p.clock_reads and parse_iso(p.clock_reads[-1]["t"]) >= tile.taken_at:
            continue
        read = {"t": iso(tile.taken_at), "seconds": tile.clock.seconds, "text": tile.clock.text}
        if p.clock_reads:
            prev = ClockReading(p.clock_reads[-1]["seconds"], p.clock_reads[-1]["text"])
            cur = tile.clock
            if prev.is_minus and cur.is_minus and cur.seconds <= prev.seconds - RECYCLE_JUMP_S:
                p.recycles += 1
                notes.append(f"recycle {prev.text or prev.seconds} -> {cur.text or cur.seconds}")
        p.clock_reads.append(read)
        new_reads.append(read)
        if p.clock_first_seen_at is None:
            p.clock_first_seen_at = read["t"]
        p.clock_last_seen_at = read["t"]
    p.clock_reads = p.clock_reads[-MAX_CLOCK_READS:]
    return new_reads


# --- Hold ---------------------------------------------------------------------------------


def _trailing_run(reads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest reads that all show the same T- value."""
    run: list[dict[str, Any]] = []
    for read in reversed(reads):
        if run and read["seconds"] != run[-1]["seconds"]:
            break
        run.append(read)
    run.reverse()
    return run


def _update_hold(
    p: Progress, new_reads: Sequence[dict[str, Any]], notes: list[str]
) -> tuple[HoldOpened | None, bool]:
    """Plan 9.1 S2 with the 2026-12-11 change: open one hold per episode, close it when the
    clock moves. A hold is not a scrub signal and never ends the watch."""
    if not p.clock_reads:
        return None, False
    run = _trailing_run(p.clock_reads)
    latest = run[-1]
    if p.hold is not None:
        if latest["seconds"] != p.hold.get("seconds"):
            p.hold = None
            notes.append("hold_resolved")
            return None, True
        return None, False
    if not new_reads:
        return None, False
    reading = ClockReading(latest["seconds"], latest.get("text", ""))
    if not reading.is_minus or len(run) < HOLD_READS:
        return None, False
    first_at, last_at = parse_iso(run[0]["t"]), parse_iso(run[-1]["t"])
    if (last_at - first_at).total_seconds() < HOLD_SPAN_S:
        return None, False
    text = run[0].get("text") or f"T{reading.seconds}"
    p.hold = {"clock_text": text, "since": run[0]["t"], "seconds": run[0]["seconds"]}
    notes.append(f"hold_seen {text}")
    return HoldOpened(clock_text=text, first_seen_at=first_at), False


# --- Liftoff ------------------------------------------------------------------------------


def _clock_of(tile: dict[str, Any]) -> ClockReading | None:
    if tile.get("clock") is None:
        return None
    return ClockReading(tile["clock"], tile.get("clock_text", ""))


def _clock_in_last_10_min(p: Progress, now: datetime) -> bool:
    return any(parse_iso(read["t"]) >= now - NO_CLOCK_LOOKBACK for read in p.clock_reads)


def _airborne(tile: dict[str, Any]) -> bool:
    return tile["state"] in AIRBORNE_STATES


def _find_climb(
    p: Progress, spec: LaunchSpec, now: datetime, notes: list[str]
) -> dict[str, Any] | None:
    """Rules 1 to 3 (and the no-clock variant) on the stored tiles. Return a candidate or None."""
    clock_mode = _clock_in_last_10_min(p, now)
    need = CLIMB_TILES if clock_mode else NO_CLOCK_CLIMB_TILES
    before = WINDOW_BEFORE if clock_mode else NO_CLOCK_WINDOW_BEFORE
    after = WINDOW_AFTER if clock_mode else timedelta(0)
    lo, hi = spec.window_start - before, spec.window_end + after
    rejected = set(p.extra.get("rejected_runs", []))
    tiles = p.tiles
    i = PRE_TILES
    while i < len(tiles):
        if not _airborne(tiles[i]) or _airborne(tiles[i - 1]):
            i += 1
            continue
        end = i
        while end < len(tiles) and _airborne(tiles[end]):
            end += 1
        run = tiles[i:end]
        start_i = i
        i = end
        if len(run) < need or tiles[start_i]["t"] in rejected:
            continue
        if any(tiles[start_i - k]["state"] not in PRE_LIFTOFF_STATES for k in (1, 2)):
            continue
        first_at, last_at = parse_iso(run[0]["t"]), parse_iso(run[-1]["t"])
        if not lo <= first_at <= hi:
            notes.append(f"climb outside window at {run[0]['t']}")
            continue
        near = [
            t
            for t in tiles
            if first_at - timedelta(seconds=CLOCK_NEAR_S)
            <= parse_iso(t["t"])
            <= last_at + timedelta(seconds=CLOCK_NEAR_S)
        ]
        in_climb = [
            t
            for t in tiles
            if first_at <= parse_iso(t["t"]) <= last_at + timedelta(seconds=CLOCK_NEAR_S)
        ]
        if any((c := _clock_of(t)) is not None and c.is_minus for t in in_climb):
            notes.append(f"T- clock vetoes the climb at {run[0]['t']}")
            continue
        if clock_mode and not any((c := _clock_of(t)) is not None and c.is_plus for t in near):
            notes.append(f"no T+ clock near the climb at {run[0]['t']}")
            continue
        return {
            "first_climb_at": run[0]["t"],
            "need": need,
            "clock_mode": clock_mode,
            "created_at": iso(now),
            "states": [t["state"] for t in run],
            "looks": [],
        }
    return None


def _look_tiles(read: Sequence[TileReading]) -> list[dict[str, Any]]:
    return [
        {
            "t": iso(t.taken_at),
            "state": t.state,
            "clock": t.clock.seconds if t.clock else None,
            "clock_text": t.clock.text if t.clock else "",
        }
        for t in sorted(read, key=lambda t: t.taken_at)
    ]


def _look_shows_climb(look: Sequence[dict[str, Any]], need: int) -> bool:
    """The look has ``need`` airborne tiles in a row, none with a T- clock."""
    best = run = 0
    for tile in look:
        if _airborne(tile):
            run += 1
            best = max(best, run)
            clock = _clock_of(tile)
            if clock is not None and clock.is_minus:
                return False
        else:
            run = 0
    return best >= need


def _looks_agree(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> bool:
    """Where two looks cover the same moment, both call it airborne or both call it not."""
    for ta in a:
        for tb in b:
            if abs((parse_iso(ta["t"]) - parse_iso(tb["t"])).total_seconds()) <= OVERLAP_S:
                if _airborne(ta) != _airborne(tb):
                    return False
    return True


def _newest(look: Sequence[dict[str, Any]]) -> datetime:
    return parse_iso(look[-1]["t"])


def _reject_candidate(p: Progress, reason: str, notes: list[str]) -> None:
    assert p.candidate is not None
    rejected = list(p.extra.get("rejected_runs", []))
    rejected.append(p.candidate["first_climb_at"])
    p.extra["rejected_runs"] = rejected[-20:]
    notes.append(f"candidate dropped: {reason}")
    p.candidate = None


def _update_liftoff(
    p: Progress, obs: Observation, spec: LaunchSpec, now: datetime, notes: list[str]
) -> tuple[str, datetime, tuple[str, ...]] | None:
    """Make or test the candidate. Return (confidence, time, signals) when liftoff is final."""
    cand = p.candidate
    if cand is not None and now - parse_iso(cand["created_at"]) > CANDIDATE_TTL:
        _reject_candidate(p, "second look did not come in time", notes)
        cand = None
    if cand is None:
        _maybe_candidate(p, spec, now, notes)
        cand = p.candidate
    if cand is not None:
        for read in obs.strong_reads:
            look = _look_tiles(read)
            if not look:
                continue
            if cand["looks"] and _newest(look) <= _newest(cand["looks"][-1]):
                continue  # the same sheet again: not a second look
            if not _look_shows_climb(look, cand["need"]):
                _reject_candidate(p, "strong model did not see the climb", notes)
                return None
            if cand["looks"] and not _looks_agree(cand["looks"][-1], look):
                _reject_candidate(p, "the two strong looks disagree", notes)
                return None
            cand["looks"].append(look)
        if len(cand["looks"]) >= 2:
            event_at = parse_iso(cand["first_climb_at"])
            if cand["clock_mode"]:
                signals = (
                    f"{len(cand['states'])} climbing frames",
                    "T+ clock on screen",
                    "strong model confirmed twice",
                )
                confidence = "high"
            else:
                signals = (
                    f"{len(cand['states'])} climbing frames",
                    SIGNAL_NO_CLOCK,
                    "strong model confirmed twice",
                )
                confidence = "medium"
            return confidence, event_at, signals
    return None


def _maybe_candidate(p: Progress, spec: LaunchSpec, now: datetime, notes: list[str]) -> None:
    if p.candidate is None:
        found = _find_climb(p, spec, now, notes)
        if found is not None:
            p.candidate = found
            notes.append(f"candidate at {found['first_climb_at']}")


# --- Scrub --------------------------------------------------------------------------------


def _scrub_cards_signal(p: Progress) -> bool:
    if len(p.scrub_cards) < 2:
        return False
    span = (parse_iso(p.scrub_cards[-1]) - parse_iso(p.scrub_cards[0])).total_seconds()
    return span >= SCRUB_CARD_GAP_S


def _clock_gone_or_held(p: Progress, spec: LaunchSpec, now: datetime) -> str | None:
    """Support for one scrub signal: the clock is gone or held 5 minutes past NET."""
    if now < spec.net + CLOCK_GONE_AFTER:
        return None
    if p.clock_last_seen_at and now - parse_iso(p.clock_last_seen_at) >= CLOCK_GONE_AFTER:
        return "clock gone for 5 minutes past NET"
    if p.hold and now - parse_iso(p.hold["since"]) >= CLOCK_GONE_AFTER:
        return "clock held for 5 minutes past NET"
    return None


def _scrub_verdict(
    p: Progress, obs: Observation, spec: LaunchSpec, now: datetime, notes: list[str]
) -> tuple[str, tuple[str, ...]] | None:
    signals: list[str] = []
    if _scrub_cards_signal(p):
        signals.append("scrub text on screen")
    if p.scrub_calls:
        quote = p.scrub_calls[-1].get("quote", "")
        signals.append(f'launch team called off: "{quote}"' if quote else "launch team called off")
    support: list[str] = []
    gone = _clock_gone_or_held(p, spec, now)
    if gone:
        support.append(gone)
    if obs.stream_ended:
        support.append("stream ended")
    if now >= spec.window_end:
        support.append("window end")
    if len(signals) >= 2:
        return "high", tuple(signals)
    if len(signals) == 1 and support:
        return "medium", (*signals, support[0])
    if len(signals) == 1:
        p.scrub_suspected = True
        notes.append("scrub_suspected")
    return None


def _evidence(p: Progress, obs: Observation, now: datetime, notes: list[str]) -> dict[str, Any]:
    latest = p.clock_reads[-1]["text"] if p.clock_reads else None
    return {
        "at": iso(now),
        "mode": p.mode,
        "new_tiles": [t.state for t in obs.tiles],
        "clock": latest,
        "notes": list(notes),
        "scrub_suspected": p.scrub_suspected,
        "recycles": p.recycles,
        "hold": p.hold,
    }
