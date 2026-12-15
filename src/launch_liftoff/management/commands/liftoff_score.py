"""Score old detections again, for example after a rule change.

``liftoff_score <detection id>... [--launch-key KEY] [--all] [--rule RULE] [--decider NAME]...``

Each detection is scored for one rule version. A rerun with the same rule updates the same score
rows; a new ``--rule`` adds rows and leaves the old rule's rows alone. The default rule and
decider are the ones the live watch scores with. Pick the detections by id, by ``--launch-key``
or with ``--all``; the command never scores every detection by accident.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db.models import Q

from launch_liftoff.models import LiftoffDetection
from launch_liftoff.scorer import score_detection

__all__ = ["Command"]


class Command(BaseCommand):
    help = "Score detections again for a rule version."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("detection_ids", nargs="*", type=int, help="detection ids to score")
        parser.add_argument("--launch-key", help="score every detection of this launch key")
        parser.add_argument("--all", action="store_true", help="score every detection")
        parser.add_argument("--rule", help="rule version to score for (default: the live rule)")
        parser.add_argument(
            "--decider",
            action="append",
            help="decider to score; repeat for more (default: the live decider)",
        )

    def handle(self, *args, **options) -> None:
        from launch_liftoff.engine.runner import DECIDER_NAME, SCORE_RULE

        detections = self._detections(options)
        rule = options["rule"] or SCORE_RULE
        deciders = tuple(options["decider"] or (DECIDER_NAME,))
        count = 0
        for detection in detections.iterator():
            saved = score_detection(detection, rule, deciders=deciders)
            count += 1
            self.stdout.write(
                f"detection {detection.pk} ({detection.launch_key}): {len(saved)} scores"
            )
        self.stdout.write(f"{count} detections scored for rule {rule}")

    @staticmethod
    def _detections(options):
        ids, key, everything = options["detection_ids"], options["launch_key"], options["all"]
        if not (ids or key or everything):
            raise CommandError("Name detection ids, --launch-key or --all.")
        missing = sorted(
            set(ids) - set(LiftoffDetection.objects.filter(pk__in=ids).values_list("pk", flat=True))
        )
        if missing:
            raise CommandError(f"No detection with id {', '.join(map(str, missing))}.")
        query = Q()
        if ids:
            query |= Q(pk__in=ids)
        if key:
            query |= Q(launch_key=key)
        found = (
            LiftoffDetection.objects.all() if everything else LiftoffDetection.objects.filter(query)
        )
        return found.order_by("pk")
