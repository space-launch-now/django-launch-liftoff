"""A mark for a model call that must not wait behind the others (Tasks#2070). No Django import.

The speech read is rare and it can carry a scrub; the looks, the clock and the on-screen text are
many and use the same backend. The caller of such a call makes it inside ``first_in_line()``. A
backend that makes callers wait (``ClaudeCliPool``) asks ``is_first_in_line()`` and serves those
first. A backend that does not wait ignores it, so ``VisionBackend.ask`` keeps its arguments.

The mark is a context variable: set it on the thread that makes the call. A backend that hands the
call to a thread of its own must carry the context over (``contextvars.copy_context``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = ["first_in_line", "is_first_in_line"]

_FIRST: ContextVar[bool] = ContextVar("liftoff_first_in_line", default=False)


@contextmanager
def first_in_line() -> Iterator[None]:
    """The model calls made inside the ``with`` block go first."""
    token = _FIRST.set(True)
    try:
        yield
    finally:
        _FIRST.reset(token)


def is_first_in_line() -> bool:
    """True inside a ``first_in_line()`` block of this context."""
    return _FIRST.get()
