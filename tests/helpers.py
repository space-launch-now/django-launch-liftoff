"""Builders for the rule tests: tiles at offsets from NET, observations, a step runner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from launch_liftoff.parse import parse_clock
from launch_liftoff.rules import evaluate
from launch_liftoff.types import (
    Decision,
    LaunchSpec,
    Observation,
    Progress,
    ScrubCall,
    TileReading,
)

NET = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return NET + timedelta(seconds=seconds)


def tile(sec, state="pad", clock=None, card=False) -> TileReading:
    """A reading at NET + sec. ``clock`` is a string such as "T-00:00:10" or None."""
    return TileReading(
        taken_at=at(sec),
        state=state,
        clock=parse_clock(clock) if clock is not None else None,
        scrub_card=card,
    )


def obs(tiles=(), strong=(), call=None, now_s=None, mode="close", ended=False) -> Observation:
    tiles = tuple(tiles)
    when = at(now_s) if now_s is not None else (tiles[-1].taken_at if tiles else NET)
    return Observation(
        observed_at=when,
        mode=mode,
        tiles=tiles,
        strong_reads=tuple(tuple(r) for r in strong),
        scrub_call=call,
        stream_ended=ended,
    )


def spec(**over) -> LaunchSpec:
    fields = {
        "key": "k",
        "name": "Test",
        "net": NET,
        "window_start": NET,
        "window_end": NET + timedelta(hours=1),
        "open": True,
    }
    fields.update(over)
    return LaunchSpec(**fields)


def step(progress: Progress, observation: Observation, sp: LaunchSpec | None = None, **kw):
    """Run evaluate with now = observation.observed_at. Returns the Decision."""
    return evaluate(progress, observation, sp or spec(), observation.observed_at, **kw)


def climb_tiles(start=0, clock=True):
    """Two pad, one ignition, then three climbing tiles; T- before, T+ after, 5 s apart."""
    states = ["pad", "pad", "ignition", "rising", "rising", "flying"]
    clocks = ["T-00:00:15", "T-00:00:10", "T-00:00:05", "T+00:00:01", "T+00:00:06", "T+00:00:11"]
    return [tile(start + 5 * i, s, clocks[i] if clock else None) for i, s in enumerate(states)]


def strong_look(start=0, n=6, climbing_from=3):
    """A strong-model read of the same moments: airborne from tile ``climbing_from``."""
    return [tile(start + 5 * i, "rising" if i >= climbing_from else "pad") for i in range(n)]


def confirmed(progress: Progress | None = None, tiles=None) -> Decision:
    """Drive a clean liftoff through the candidate and two strong looks."""
    progress = progress or Progress()
    d1 = step(progress, obs(tiles or climb_tiles()))
    first = strong_look(0)
    second = strong_look(15, n=6, climbing_from=0)
    return step(d1.progress, obs(strong=[first, second], now_s=40))


__all__ = ["NET", "ScrubCall", "at", "climb_tiles", "confirmed", "obs", "spec", "step", "tile"]
