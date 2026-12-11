"""The pure rules (plan sections 7, 9 and 12, with the 2026-12-11 change: no decision uses the
on-screen clock). No I/O, no Django, no clock.

``evaluate(progress, observation, spec, now)`` takes the watch's saved progress and what one
step saw, and returns a ``Decision``. It never changes its inputs. Part C applies the
decision to the rows.

The clock on screen is saved as evidence (``Progress.clock_reads``, the recycle count). It
never decides a liftoff, a scrub, a hold or a mode.

How a liftoff is confirmed. The fast model's tiles make a *candidate*: a climb of
``CLIMB_TILES`` airborne tiles after two pad or ignition tiles, whose first climbing tile is
within ``LIFTOFF_BEFORE`` before to ``LIFTOFF_AFTER`` after the NET (the NET in the spec of the
step, so the span follows a NET that the host moves; the launch window does not widen it).
``Decision.want_strong_look`` then asks for the strong model to read the sheet. The strong
reads arrive in ``Observation.strong_reads`` (one entry per look, oldest first). Two looks, the
second one newer than the first, must both show the climb with the same airborne tiles where
they overlap. The picture alone is not enough. A second witness is needed: the speech (the
launch commentary says the rocket lifted off, ``Progress.liftoff_calls``), or a picture that
holds, that is, the rocket stays airborne for ``PERSIST_S`` seconds. Speech never decides
alone, because a pre-show reel can say "liftoff" too.

Scrub and hold come from speech and from text on screen. A clock that has stopped is not a
hold.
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

CLIMB_TILES = 3  # airborne tiles in a row that make a candidate
PRE_TILES = 2  # pad or ignition tiles before the climb
LIFTOFF_BEFORE = timedelta(minutes=2)  # a climb this long before the NET is too early
LIFTOFF_AFTER = timedelta(minutes=2)  # a climb this long after the NET is too late
CANDIDATE_TTL = timedelta(minutes=5)
STALL_S = 30.0  # a candidate with no airborne tile for this long has not held
PERSIST_S = 60.0  # the picture holds when the rocket stays airborne this long
PERSIST_SHARE = 0.6  # ... in this share of the tiles
SPEECH_BEFORE = timedelta(seconds=120)  # a liftoff call this long before the climb still counts
SCRUB_CARD_GAP_S = 15.0
HOLD_CARD_GAP_S = 15.0
RECYCLE_JUMP_S = 10  # a jump back of at least this many seconds is a recycle (evidence only)
MAX_TILES = 180
MAX_CLOCK_READS = 180
MAX_CALLS = 20
OVERLAP_S = 1.0  # tiles this close in time are the same frame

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
    _ingest_clock(p, observation, notes)
    _ingest_liftoff_calls(p, observation)
    hold_opened, hold_resolved = _update_hold(p, observation, notes)

    liftoff = _update_liftoff(p, observation, spec, now, notes)
    if liftoff is not None:
        confidence, event_seen_at, signals = liftoff
        p.mode = "close"
        if p.hold is not None:
            p.hold = None
            hold_resolved = True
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
        want_strong_look=p.candidate is not None and len(p.candidate["looks"]) < 2,
        want_transcript_check=bool(p.scrub_cards)
        or p.scrub_suspected
        or p.hold is not None
        or p.candidate is not None,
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
    """Plan 7.1: close from NET-10 min to NET+10 min, and while a candidate or a hold is open.

    The on-screen clock plays no part (it used to keep close mode when NET had moved).
    """
    if spec.net - close_before <= now <= spec.net + close_after:
        return "close"
    if progress.candidate is not None or progress.hold is not None:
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
    closed = p.hold_closed_at  # cards of a hold that ended are not seen again
    for tile in obs.tiles:
        if tile.scrub_card and iso(tile.taken_at) not in p.scrub_cards:
            p.scrub_cards.append(iso(tile.taken_at))
        if tile.hold_card and iso(tile.taken_at) not in p.hold_cards:
            if closed is None or tile.taken_at > parse_iso(closed):
                p.hold_cards.append(iso(tile.taken_at))
    p.scrub_cards.sort(key=parse_iso)
    p.hold_cards.sort(key=parse_iso)
    call = obs.speech
    if call is not None and call.called_off:
        entry = {"t": iso(call.at or obs.observed_at), "quote": call.quote}
        if entry not in p.scrub_calls:
            p.scrub_calls.append(entry)


def _ingest_liftoff_calls(p: Progress, obs: Observation) -> None:
    call = obs.speech
    if call is None or not call.lifted_off:
        return
    entry = {"t": iso(call.lifted_at or call.at or obs.observed_at), "quote": call.lifted_quote}
    if entry not in p.liftoff_calls:
        p.liftoff_calls.append(entry)
        p.liftoff_calls.sort(key=lambda c: parse_iso(c["t"]))
        p.liftoff_calls = p.liftoff_calls[-MAX_CALLS:]


def _ingest_clock(p: Progress, obs: Observation, notes: list[str]) -> None:
    """Keep the clock reads newer than the last stored one, as evidence. They decide nothing."""
    fresh = sorted(
        (tile for tile in obs.tiles if tile.clock is not None), key=lambda tile: tile.taken_at
    )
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
        if p.clock_first_seen_at is None:
            p.clock_first_seen_at = read["t"]
        p.clock_last_seen_at = read["t"]
    p.clock_reads = p.clock_reads[-MAX_CLOCK_READS:]


# --- Hold ---------------------------------------------------------------------------------


def _cards_span(cards: Sequence[str], gap_s: float) -> bool:
    """Two or more cards, the first and the last at least ``gap_s`` seconds apart."""
    if len(cards) < 2:
        return False
    return (parse_iso(cards[-1]) - parse_iso(cards[0])).total_seconds() >= gap_s


def _update_hold(p: Progress, obs: Observation, notes: list[str]) -> tuple[HoldOpened | None, bool]:
    """Open one hold per episode from speech or from text on screen, close it when the speech
    says the count resumed. A hold is not a scrub signal and never ends the watch. A clock that
    stopped is not a hold."""
    call = obs.speech
    if p.hold is not None:
        resumed_at = (call.resumed_at or call.at or obs.observed_at) if call else None
        if call is not None and call.resumed and resumed_at > parse_iso(p.hold["since"]):
            p.hold = None
            p.hold_cards = []  # the cards of this episode must not open the next one
            p.hold_closed_at = iso(obs.observed_at)
            notes.append("hold_resolved")
            return None, True
        return None, False
    closed = p.hold_closed_at
    hold_at = (call.hold_at or call.at or obs.observed_at) if call else None
    if (
        call is not None
        and call.hold
        and not call.resumed
        and (closed is None or hold_at > parse_iso(closed))
    ):
        quote, first_at = call.hold_quote, hold_at
    elif _cards_span(p.hold_cards, HOLD_CARD_GAP_S):
        quote, first_at = "hold on screen", parse_iso(p.hold_cards[0])
    else:
        return None, False
    last_clock = p.clock_reads[-1].get("text", "") if p.clock_reads else ""
    p.hold = {"clock_text": last_clock, "since": iso(first_at), "quote": quote}
    p.hold_cards = []
    notes.append(f"hold_seen {quote}")
    return HoldOpened(clock_text=last_clock, first_seen_at=first_at, quote=quote), False


# --- Liftoff ------------------------------------------------------------------------------


def _airborne(tile: dict[str, Any]) -> bool:
    return tile["state"] in AIRBORNE_STATES


def _find_climb(
    p: Progress, spec: LaunchSpec, now: datetime, notes: list[str]
) -> dict[str, Any] | None:
    """A run of ``CLIMB_TILES`` airborne tiles after two pad or ignition tiles, whose
    first tile is inside the span around the NET. Return a candidate or None."""
    lo, hi = spec.net - LIFTOFF_BEFORE, spec.net + LIFTOFF_AFTER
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
        if len(run) < CLIMB_TILES or tiles[start_i]["t"] in rejected:
            continue
        if any(tiles[start_i - k]["state"] not in PRE_LIFTOFF_STATES for k in (1, 2)):
            continue
        first_at = parse_iso(run[0]["t"])
        if not lo <= first_at <= hi:
            offset = round((first_at - spec.net).total_seconds())
            notes.append(f"climb outside span at {run[0]['t']}: {offset:+d} s from NET")
            continue
        return {
            "first_climb_at": run[0]["t"],
            "need": CLIMB_TILES,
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


def _judge_look(look: Sequence[dict[str, Any]], first_at: datetime, need: int) -> str:
    """Read one strong look: ``yes`` when it has ``need`` airborne tiles in a row, ``pending``
    when it does not yet reach far enough past the first climbing tile to tell (fewer than
    ``need + 1`` tiles from it on), else ``no``."""
    best = run = 0
    for tile in look:
        if _airborne(tile):
            run += 1
            best = max(best, run)
        else:
            run = 0
    if best >= need:
        return "yes"
    reach = sum(1 for t in look if (parse_iso(t["t"]) - first_at).total_seconds() >= -OVERLAP_S)
    return "pending" if reach < need + 1 else "no"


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


def _stalled(p: Progress) -> bool:
    """No tile has been airborne for ``STALL_S``: the climb did not hold."""
    airborne = [parse_iso(t["t"]) for t in p.tiles if _airborne(t)]
    if not airborne or not p.tiles:
        return False
    return (parse_iso(p.tiles[-1]["t"]) - airborne[-1]).total_seconds() >= STALL_S


def _picture_held(p: Progress, first_at: datetime) -> float | None:
    """Seconds the rocket stayed airborne from the first climbing tile, when it held: at least
    ``PERSIST_S`` long, ``PERSIST_SHARE`` of the tiles airborne and the newest tile airborne."""
    tiles = [t for t in p.tiles if parse_iso(t["t"]) >= first_at]
    airborne = [t for t in tiles if _airborne(t)]
    if not airborne or not _airborne(tiles[-1]):
        return None
    span = (parse_iso(airborne[-1]["t"]) - first_at).total_seconds()
    if span < PERSIST_S or len(airborne) / len(tiles) < PERSIST_SHARE:
        return None
    return span


def _second_witness(p: Progress, cand: dict[str, Any]) -> tuple[str, str] | None:
    """Confidence and signal of the second witness: a liftoff call in the speech, else a
    picture that held."""
    first_at = parse_iso(cand["first_climb_at"])
    for call in reversed(p.liftoff_calls):
        if parse_iso(call["t"]) >= first_at - SPEECH_BEFORE:
            quote = call.get("quote", "")
            return "high", f'commentary: "{quote}"' if quote else "commentary said liftoff"
    held = _picture_held(p, first_at)
    if held is not None:
        return "medium", f"picture held for {held:.0f} s"
    return None


def _update_liftoff(
    p: Progress, obs: Observation, spec: LaunchSpec, now: datetime, notes: list[str]
) -> tuple[str, datetime, tuple[str, ...]] | None:
    """Make or test the candidate. Return (confidence, time, signals) when liftoff is final."""
    cand = p.candidate
    if cand is not None:
        if now - parse_iso(cand["created_at"]) > CANDIDATE_TTL:
            _reject_candidate(p, "not confirmed in time", notes)
            cand = None
        elif _stalled(p) and _second_witness(p, cand) is None:
            _reject_candidate(p, "the picture did not hold", notes)
            cand = None
    if cand is None:
        _maybe_candidate(p, spec, now, notes)
        cand = p.candidate
    if cand is None:
        return None
    for read in obs.strong_reads:
        if len(cand["looks"]) >= 2:
            break
        look = _look_tiles(read)
        if not look:
            continue
        if cand["looks"] and _newest(look) <= _newest(cand["looks"][-1]):
            continue  # the same sheet again: not a second look
        verdict = _judge_look(look, parse_iso(cand["first_climb_at"]), cand["need"])
        if verdict == "pending":
            continue  # the sheet ends too soon after the climb began: look again next step
        if verdict == "no":
            _reject_candidate(p, "strong model did not see the climb", notes)
            return None
        if cand["looks"] and not _looks_agree(cand["looks"][-1], look):
            _reject_candidate(p, "the two strong looks disagree", notes)
            return None
        cand["looks"].append(look)
    if len(cand["looks"]) < 2:
        return None
    witness = _second_witness(p, cand)
    if witness is None:
        return None
    confidence, signal = witness
    signals = (f"{len(cand['states'])} climbing frames", signal, "strong model confirmed twice")
    return confidence, parse_iso(cand["first_climb_at"]), signals


def _maybe_candidate(p: Progress, spec: LaunchSpec, now: datetime, notes: list[str]) -> None:
    if p.candidate is None:
        found = _find_climb(p, spec, now, notes)
        if found is not None:
            p.candidate = found
            notes.append(f"candidate at {found['first_climb_at']}")


# --- Scrub --------------------------------------------------------------------------------


def _scrub_verdict(
    p: Progress, obs: Observation, spec: LaunchSpec, now: datetime, notes: list[str]
) -> tuple[str, tuple[str, ...]] | None:
    signals: list[str] = []
    if _cards_span(p.scrub_cards, SCRUB_CARD_GAP_S):
        signals.append("scrub text on screen")
    if p.scrub_calls:
        quote = p.scrub_calls[-1].get("quote", "")
        signals.append(f'launch team called off: "{quote}"' if quote else "launch team called off")
    support: list[str] = []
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
        "liftoff_calls": len(p.liftoff_calls),
    }
