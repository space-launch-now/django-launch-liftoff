"""Errors the watch step catches and maps to a state (plan sections 4, 6 and 8.4)."""

from __future__ import annotations


class LiftoffError(Exception):
    """Base class for every error this module raises on purpose."""


class StreamRefused(LiftoffError):
    """The site said no: HTTP 403 or 429, a sign-in or bot check, a captcha, an address block."""

    def __init__(self, message: str = "", *, site: str = "", reason: str = ""):
        super().__init__(message or reason or "stream refused")
        self.site = site
        self.reason = reason or message


class StreamEnded(LiftoffError):
    """The stream was live and has ended."""


class NotLive(LiftoffError):
    """The stream is not live now: a replay, a premiere of an old launch, a recording."""


class StreamError(LiftoffError):
    """Anything else that went wrong while reading a stream."""


class VisionError(LiftoffError):
    """The vision backend failed, or its reply could not be parsed."""


class BudgetExceeded(LiftoffError):
    """The attempt reached MAX_COST_USD."""


class LimitReached(VisionError):
    """The plan behind the ``claude`` command is out of room. Never retried."""


class NotLoggedIn(VisionError):
    """The ``claude`` command has no valid sign-in (none, or the token ran out). Never retried."""
