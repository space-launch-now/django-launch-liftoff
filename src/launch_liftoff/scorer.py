"""Score the stored calls of each decider against the stored Launch Library truth (U34, D37).

The rule (Caleb, D37): a liftoff call matches the In Flight status change, a hold call matches a
Hold status change, and a scrub call matches the next NET move or a change to TBD or TBC. The
score is the call time minus the Launch Library time, so a negative gap means the detector was
first. This module reads stored rows only: no model call, no network call.

Two limits on that rule (Tasks#2176). A liftoff call more than ``FALSE_EARLY_S`` before the In
Flight change is false, not matched: Launch Library is a minute or two behind a real liftoff, not
minutes. The In Flight change that no call matched then scores as missed. A NET move that Launch
Library saves in the same edit as In Flight (within ``SAME_EDIT_S``) puts the NET at the real
liftoff time; it is not a scrub, so it gives no scrub row.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from django.db import transaction

from .models import CallKind, LiftoffCall, LiftoffDetection, LiftoffScore, LiftoffTruth

Label = LiftoffScore.Label

# Launch Library status names, matched in lower case by substring. The plan only guesses the
# numeric ids (G25), so no id is hard-coded: this is the one place that names a status.
_IN_FLIGHT_NAMES = ("in flight",)
_HOLD_NAMES = ("hold",)
_SCRUB_NAMES = ("to be determined", "tbd", "to be confirmed", "tbc")

# A liftoff call more than this many seconds before the In Flight change is a false call. The
# seconds are a guess: the one real lag on record is 115 s, and the false call of Tasks#2176 was
# 252 s early. A module constant for now: the owner may change the number.
FALSE_EARLY_S = 180.0
# A NET move and an In Flight change this close in Launch Library time are one edit.
SAME_EDIT_S = 5.0


@dataclass
class _Row:
    kind: str
    label: str
    call: LiftoffCall | None = None
    truth: LiftoffTruth | None = None


def _named(truth: LiftoffTruth, names: tuple[str, ...]) -> bool:
    if truth.kind != LiftoffTruth.Kind.STATUS:
        return False
    name = truth.status_name.casefold()
    return any(n in name for n in names)


def _is_in_flight(truth: LiftoffTruth) -> bool:
    return _named(truth, _IN_FLIGHT_NAMES)


def _is_hold(truth: LiftoffTruth) -> bool:
    return _named(truth, _HOLD_NAMES)


def _is_scrub_change(truth: LiftoffTruth) -> bool:
    return truth.kind == LiftoffTruth.Kind.NET or _named(truth, _SCRUB_NAMES)


def _scrub_changes(truths: list[LiftoffTruth]) -> list[LiftoffTruth]:
    """The scrub changes of ``truths``, less a NET move in the same edit as In Flight."""
    flights = [t.ll_updated_at for t in truths if _is_in_flight(t)]

    def same_edit(truth: LiftoffTruth) -> bool:
        return truth.kind == LiftoffTruth.Kind.NET and any(
            abs((truth.ll_updated_at - at).total_seconds()) <= SAME_EDIT_S for at in flights
        )

    return [t for t in truths if _is_scrub_change(t) and not same_edit(t)]


def _gaps(row: _Row) -> tuple[float | None, float | None]:
    call, truth = row.call, row.truth
    if call is None or truth is None:
        return None, None
    gap = (call.called_at - truth.ll_updated_at).total_seconds()
    prev = truth.prev_ll_updated_at
    return gap, (call.called_at - prev).total_seconds() if prev else None


def _unused(truths: list[LiftoffTruth], used: set[int]) -> list[LiftoffTruth]:
    return [t for t in truths if t.pk not in used]


def _nearest_unused(call: LiftoffCall, truths: list[LiftoffTruth], used: set[int]):
    free = _unused(truths, used)
    if not free:
        return None
    return min(free, key=lambda t: abs((call.called_at - t.ll_updated_at).total_seconds()))


def _false_early(call: LiftoffCall, flight: LiftoffTruth) -> bool:
    return (flight.ll_updated_at - call.called_at).total_seconds() > FALSE_EARLY_S


def _rows_liftoff(calls: list[LiftoffCall], truths: list[LiftoffTruth]) -> list[_Row]:
    kind = CallKind.LIFTOFF
    flight = next((t for t in truths if _is_in_flight(t)), None)
    if not calls:
        return [_Row(kind, Label.MISSED, truth=flight)] if flight else []
    if flight is None:
        return [_Row(kind, Label.FALSE, call=c) for c in calls]
    early = [c for c in calls if _false_early(c, flight)]
    rest = [c for c in calls if c not in early]
    rows = [_Row(kind, Label.FALSE, c, flight) for c in early]
    if not rest:
        return rows + [_Row(kind, Label.MISSED, truth=flight)]
    first, *extra = rest
    return [*rows, _Row(kind, Label.MATCHED, first, flight)] + [
        _Row(kind, Label.NOT_MATCHED, c) for c in extra
    ]


def _rows_hold(calls: list[LiftoffCall], truths: list[LiftoffTruth]) -> list[_Row]:
    kind = CallKind.HOLD
    holds = [t for t in truths if _is_hold(t)]
    used: set[int] = set()
    rows = []
    # A hold that the record set claims its own truth row first (P28).
    for call in sorted(calls, key=lambda c: not c.from_record):
        truth = _nearest_unused(call, holds, used)
        if truth:
            used.add(truth.pk)
        if call.from_record:
            rows.append(_Row(kind, Label.FROM_RECORD, call, truth))
        else:
            rows.append(_Row(kind, Label.MATCHED if truth else Label.NOT_MATCHED, call, truth))
    rows += [_Row(kind, Label.MISSED, truth=t) for t in holds if t.pk not in used]
    return rows


def _scrub_truth(call: LiftoffCall, changes: list[LiftoffTruth], used: set[int]):
    """The first change at or after the call; else the latest one before it (LL was first)."""
    free = _unused(changes, used)
    after = [t for t in free if t.ll_updated_at >= call.called_at]
    if after:
        return after[0]
    return free[-1] if free else None


def _rows_scrub(calls: list[LiftoffCall], truths: list[LiftoffTruth]) -> list[_Row]:
    kind = CallKind.SCRUB
    changes = _scrub_changes(truths)
    used: set[int] = set()
    rows = []
    for call in calls:
        truth = _scrub_truth(call, changes, used)
        if truth:
            used.add(truth.pk)
        rows.append(_Row(kind, Label.MATCHED if truth else Label.NOT_MATCHED, call, truth))
    rows += [_Row(kind, Label.MISSED, truth=t) for t in changes if t.pk not in used]
    return rows


_BUILDERS = {
    CallKind.LIFTOFF: _rows_liftoff,
    CallKind.HOLD: _rows_hold,
    CallKind.SCRUB: _rows_scrub,
}


def _save(detection, decider: str, rule: str, row: _Row) -> LiftoffScore:
    if row.call:
        key = {"call": row.call, "rule": rule}
        defaults = {"truth": row.truth}
    else:
        key = {"call": None, "truth": row.truth, "decider": decider, "rule": rule}
        defaults = {}
    gap, gap_prev = _gaps(row)
    defaults |= {
        "detection": detection,
        "decider": decider,
        "kind": row.kind,
        "label": row.label,
        "gap_s": gap,
        "gap_from_prev_s": gap_prev,
    }
    return LiftoffScore.objects.update_or_create(defaults=defaults, **key)[0]


def score_detection(
    detection: LiftoffDetection, rule: str, deciders: Iterable[str] | None = None
) -> list[LiftoffScore]:
    """Score one detection for one rule version; return the score rows, one run or many.

    ``deciders`` defaults to the deciders that made a call. Pass it when a decider made no call
    at all, so that the changes it missed are scored too. A rerun with the same inputs updates
    the same rows; a new ``rule`` adds rows and leaves the old rule's rows alone.
    """
    truths = list(detection.truths.order_by("ll_updated_at", "pk"))
    calls = list(detection.calls_made.order_by("called_at", "pk"))
    names = sorted(set(deciders) if deciders is not None else {c.decider for c in calls})
    saved: list[LiftoffScore] = []
    with transaction.atomic():
        for decider in names:
            mine = [c for c in calls if c.decider == decider]
            for kind, build in _BUILDERS.items():
                rows = build([c for c in mine if c.kind == kind], truths)
                saved += [_save(detection, decider, rule, r) for r in rows]
        # A change that was "missed" before its call arrived must not stay beside the new row.
        stale = LiftoffScore.objects.filter(
            detection=detection, rule=rule, decider__in=names
        ).exclude(pk__in=[s.pk for s in saved])
        stale.delete()
    return saved
