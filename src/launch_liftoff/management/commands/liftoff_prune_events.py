"""Delete the witness events older than ``EVENT_LOG_DAYS``.

``liftoff_prune_events``

Only the event rows go: calls, truth and scores stay. The module has no scheduler, so a host runs
this command on one (for example once a day) and sees the count it deleted.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand
from django.utils import timezone

from launch_liftoff.engine.persist import prune_event_log

__all__ = ["Command"]


class Command(BaseCommand):
    help = "Delete the witness event rows older than the EVENT_LOG_DAYS setting."

    def handle(self, *args, **options) -> None:
        deleted = prune_event_log(timezone.now())
        self.stdout.write(f"{deleted} events deleted")
