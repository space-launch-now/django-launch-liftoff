from django.db import models


class SingletonModel(models.Model):
    """A table with one row, pk 1. ``save`` forces pk 1 and ``delete`` does nothing."""

    class Meta:
        abstract = True

    def save(self, *args, **kwargs):
        self.pk = 1
        super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):
        pass

    @classmethod
    def seed(cls) -> dict:
        """Field values for a new row. A subclass overrides this."""
        return {}

    @classmethod
    def load(cls):
        """Return the row, and make it first if it is missing."""
        obj, _ = cls.objects.get_or_create(pk=1, defaults=cls.seed())
        return obj
