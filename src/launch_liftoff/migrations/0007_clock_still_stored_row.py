"""The stored settings row overrides the code default, so a row that holds the old default of 3 s
takes the new one (Tasks#2152). A row with any other value was set on purpose and stays."""

from django.db import migrations


def move_old_default(apps, schema_editor):
    settings_row = apps.get_model("launch_liftoff", "LiftoffAdminSettings")
    rows = settings_row.objects.using(schema_editor.connection.alias)
    rows.filter(clock_still_s=3.0).update(clock_still_s=30.0)


class Migration(migrations.Migration):
    dependencies = [
        ("launch_liftoff", "0006_clock_still_default"),
    ]

    operations = [
        migrations.RunPython(move_old_default, migrations.RunPython.noop),
    ]
