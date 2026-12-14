"""Drop the four settings that only the removed rules engine read, and the ``rules`` engine.

One file: the settings table has no foreign key and no deferred trigger, so the data step and the
schema steps can share one transaction on every database backend (proved on SQLite and PostgreSQL).
"""

from django.db import migrations, models


def rules_to_modes(apps, schema_editor):
    """A stored ``engine = "rules"`` becomes ``"modes"``: ``rules`` is no longer a choice."""
    settings_row = apps.get_model("launch_liftoff", "LiftoffAdminSettings")
    settings_row.objects.using(schema_editor.connection.alias).filter(engine="rules").update(
        engine="modes"
    )


class Migration(migrations.Migration):
    dependencies = [
        ("launch_liftoff", "0004_engine_modes_default_speech_chunk_help"),
    ]

    operations = [
        # Backward changes no data: a row that said ``rules`` stays ``modes``.
        migrations.RunPython(rules_to_modes, migrations.RunPython.noop),
        migrations.AlterField(
            model_name="liftoffadminsettings",
            name="engine",
            field=models.CharField(
                choices=[("modes", "Modes")],
                default="modes",
                help_text="Which engine decides a watch. Only modes exists. Unit: mode. Default: modes.",
                max_length=8,
            ),
        ),
        migrations.RemoveField(model_name="liftoffadminsettings", name="close_before"),
        migrations.RemoveField(model_name="liftoffadminsettings", name="close_after"),
        migrations.RemoveField(model_name="liftoffadminsettings", name="step_far"),
        migrations.RemoveField(model_name="liftoffadminsettings", name="step_close"),
    ]
