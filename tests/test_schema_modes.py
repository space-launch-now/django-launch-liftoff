"""The schema of the modes engine: the tables and settings columns of build plan section 3.5.

``TABLES`` and ``SETTINGS`` are written by hand from section 3.5 of
``ops/plans/2026-12-12-liftoff-detector-build.md`` (SpaceLaunchNow-Contracts), the list the owner
approved on 2026-12-13. The tests compare the models with them, so a column added or changed
without that approval fails here.
"""

import dataclasses
import io
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from django.core.exceptions import ValidationError
from django.core.management import call_command
from django.db import IntegrityError, connection, models, transaction
from django.db.migrations.executor import MigrationExecutor
from django.db.models import NOT_PROVIDED

from launch_liftoff import models as liftoff_models
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.models import (
    LiftoffAdminSettings,
    LiftoffCall,
    LiftoffScore,
    LiftoffTruth,
    LiftoffWitnessEvent,
)

pytestmark = pytest.mark.django_db

NO_DEFAULT = "no default"
LIST = "list"  # a callable default that makes an empty list
AUTO = "set on insert"

# Each row: field name -> (field class, max_length or None, default, null allowed).
TABLES = {
    LiftoffWitnessEvent: {
        "id": ("BigAutoField", None, NO_DEFAULT, False),
        "detection": ("ForeignKey", None, NO_DEFAULT, False),
        "seq": ("PositiveIntegerField", None, NO_DEFAULT, False),
        "witness": ("CharField", 24, NO_DEFAULT, False),
        "kind": ("CharField", 32, NO_DEFAULT, False),
        "value": ("JSONField", None, NO_DEFAULT, False),
        "frame_at": ("DateTimeField", None, NO_DEFAULT, False),
        "arrived_at": ("DateTimeField", None, NO_DEFAULT, False),
    },
    LiftoffCall: {
        "id": ("BigAutoField", None, NO_DEFAULT, False),
        "detection": ("ForeignKey", None, NO_DEFAULT, False),
        "decider": ("CharField", 32, NO_DEFAULT, False),
        "kind": ("CharField", 16, NO_DEFAULT, False),
        "called_at": ("DateTimeField", None, NO_DEFAULT, False),
        "decided_at": ("DateTimeField", None, NO_DEFAULT, False),
        "decided_seq": ("PositiveIntegerField", None, NO_DEFAULT, False),
        "from_record": ("BooleanField", None, False, False),
        "live": ("BooleanField", None, NO_DEFAULT, False),
        "wire_light": ("BooleanField", None, NO_DEFAULT, True),
        "wire_motion": ("BooleanField", None, NO_DEFAULT, True),
        "level": ("CharField", 8, "", False),
        "signals": ("JSONField", None, LIST, False),
        "event": ("ForeignKey", None, NO_DEFAULT, True),
        "created_at": ("DateTimeField", None, AUTO, False),
    },
    LiftoffTruth: {
        "id": ("BigAutoField", None, NO_DEFAULT, False),
        "launch_key": ("CharField", 64, NO_DEFAULT, False),
        "detection": ("ForeignKey", None, NO_DEFAULT, True),
        "kind": ("CharField", 8, NO_DEFAULT, False),
        "status_id": ("SmallIntegerField", None, NO_DEFAULT, True),
        "status_name": ("CharField", 32, "", False),
        "prev_status_id": ("SmallIntegerField", None, NO_DEFAULT, True),
        "net": ("DateTimeField", None, NO_DEFAULT, True),
        "prev_net": ("DateTimeField", None, NO_DEFAULT, True),
        "ll_updated_at": ("DateTimeField", None, NO_DEFAULT, False),
        "prev_ll_updated_at": ("DateTimeField", None, NO_DEFAULT, True),
        "seen_at": ("DateTimeField", None, NO_DEFAULT, False),
        "source": ("CharField", 16, NO_DEFAULT, False),
        "created_at": ("DateTimeField", None, AUTO, False),
    },
    LiftoffScore: {
        "id": ("BigAutoField", None, NO_DEFAULT, False),
        "detection": ("ForeignKey", None, NO_DEFAULT, False),
        "decider": ("CharField", 32, NO_DEFAULT, False),
        "call": ("ForeignKey", None, NO_DEFAULT, True),
        "truth": ("ForeignKey", None, NO_DEFAULT, True),
        "rule": ("CharField", 16, NO_DEFAULT, False),
        "kind": ("CharField", 16, NO_DEFAULT, False),
        "label": ("CharField", 16, NO_DEFAULT, False),
        "gap_s": ("FloatField", None, NO_DEFAULT, True),
        "gap_from_prev_s": ("FloatField", None, NO_DEFAULT, True),
        "scored_at": ("DateTimeField", None, AUTO, False),
    },
}

# Foreign keys: (table, field) -> (target model, on_delete name).
FOREIGN_KEYS = {
    (LiftoffWitnessEvent, "detection"): ("LiftoffDetection", "CASCADE"),
    (LiftoffCall, "detection"): ("LiftoffDetection", "CASCADE"),
    (LiftoffCall, "event"): ("LiftoffEvent", "SET_NULL"),
    (LiftoffTruth, "detection"): ("LiftoffDetection", "SET_NULL"),
    (LiftoffScore, "detection"): ("LiftoffDetection", "CASCADE"),
    (LiftoffScore, "call"): ("LiftoffCall", "CASCADE"),
    (LiftoffScore, "truth"): ("LiftoffTruth", "SET_NULL"),
}

# Indexes: table -> set of field tuples. Unique constraints: table -> {field tuple: condition}.
INDEXES = {
    LiftoffWitnessEvent: {("detection", "frame_at"), ("frame_at",)},
    LiftoffCall: {("detection", "kind"), ("called_at",)},
    LiftoffTruth: {("launch_key", "seen_at")},
    LiftoffScore: {("detection", "decider")},
}
UNIQUE = {
    LiftoffWitnessEvent: {("detection", "seq"): None},
    LiftoffCall: {("detection", "decider", "kind", "decided_seq"): None},
    LiftoffTruth: {
        ("launch_key", "ll_updated_at", "status_id"): "kind=status",
        ("launch_key", "ll_updated_at", "net"): "kind=net",
    },
    LiftoffScore: {
        ("call", "rule"): "call is set",
        ("truth", "decider", "rule"): "call is null",
    },
}

# The 21 new settings columns: name -> (field class, default). The first one is a choice of
# two words; the 20 others are numbers.
SETTINGS = {
    "engine": ("CharField", "modes"),
    "countdown_opens_s": ("FloatField", 30.0),
    "net_move_exit_s": ("FloatField", 30.0),
    "climb_before_s": ("FloatField", 120.0),
    "climb_after_s": ("FloatField", 120.0),
    "watch_start_before_s": ("FloatField", 300.0),
    "clock_still_s": ("FloatField", 3.0),
    "look_every_s": ("FloatField", 1.0),
    "look_frames": ("PositiveIntegerField", 4),
    "look_frame_step_s": ("FloatField", 1.0),
    "speech_window_s": ("FloatField", 60.0),
    "clock_read_every_s": ("FloatField", 2.0),
    "text_read_every_s": ("FloatField", 5.0),
    "max_looks_in_flight": ("PositiveIntegerField", 4),
    "prelaunch_live_check_every_s": ("FloatField", 30.0),
    "speech_chunk_s": ("FloatField", 5.0),
    "prelaunch_net_move_end_s": ("FloatField", 300.0),
    "in_flight_limit_s": ("FloatField", 60.0),
    "hold_look_every_s": ("FloatField", 10.0),
    "event_log_days": ("PositiveIntegerField", 90),
    "truth_tail_s": ("FloatField", 600.0),
}

# The 17 settings columns that exist before the engine columns (migrations 0001 and 0002), less
# the four that migration 0005 dropped.
OLD_SETTINGS = {
    "enabled", "notify", "sites", "lead", "grace", "long_delay",
    "new_attempt_gap", "max_frame_age", "live_check_every",
    "max_parallel", "max_watch_h", "refusal_breaker_h", "vision_errors_max", "evidence_days",
    "max_cost_usd", "transcriber", "prices",
}  # fmt: skip

NUMBER_COLUMNS = [name for name in SETTINGS if name != "engine"]


def _default_of(field: models.Field):
    if getattr(field, "auto_now_add", False):
        return AUTO
    if field.default is NOT_PROVIDED:
        return NO_DEFAULT
    if field.default is list:
        return LIST
    return field.default


def _describe(field: models.Field):
    return (
        type(field).__name__,
        getattr(field, "max_length", None),
        _default_of(field),
        field.null,
    )


# --- The models match section 3.5 --------------------------------------------


def test_the_four_models_are_the_four_tables_of_section_3_5():
    own = {
        model
        for model in vars(liftoff_models).values()
        if isinstance(model, type)
        and issubclass(model, models.Model)
        and model._meta.app_label == "launch_liftoff"
    }
    new = own - {
        liftoff_models.LiftoffDetection,
        liftoff_models.LiftoffEvent,
        liftoff_models.LiftoffSwitch,
        liftoff_models.LiftoffSiteBreaker,
        LiftoffAdminSettings,
    }
    assert new == set(TABLES)


@pytest.mark.parametrize("model", list(TABLES), ids=lambda m: m.__name__)
def test_each_column_matches_section_3_5(model):
    built = {f.name: _describe(f) for f in model._meta.concrete_fields}
    assert built == TABLES[model]


@pytest.mark.parametrize(("model", "name"), list(FOREIGN_KEYS), ids=lambda v: str(v))
def test_each_foreign_key_points_where_section_3_5_says(model, name):
    field = model._meta.get_field(name)
    target, on_delete = FOREIGN_KEYS[(model, name)]
    assert field.related_model.__name__ == target
    assert field.remote_field.on_delete.__name__ == on_delete


@pytest.mark.parametrize("model", list(TABLES), ids=lambda m: m.__name__)
def test_each_table_has_the_indexes_and_unique_constraints_of_section_3_5(model):
    meta = model._meta
    assert {tuple(i.fields) for i in meta.indexes} == INDEXES[model]
    unique = {
        tuple(c.fields): c.condition
        for c in meta.constraints
        if isinstance(c, models.UniqueConstraint)
    }
    assert set(unique) == set(UNIQUE[model])
    for fields, condition in unique.items():
        assert (condition is None) == (UNIQUE[model][fields] is None), fields


def test_the_partial_unique_conditions_are_the_ones_named():
    def condition(model, fields):
        return next(
            c.condition
            for c in model._meta.constraints
            if isinstance(c, models.UniqueConstraint) and tuple(c.fields) == fields
        )

    assert condition(LiftoffTruth, ("launch_key", "ll_updated_at", "status_id")) == models.Q(
        kind="status"
    )
    assert condition(LiftoffTruth, ("launch_key", "ll_updated_at", "net")) == models.Q(kind="net")
    assert condition(LiftoffScore, ("call", "rule")) == models.Q(call__isnull=False)
    assert condition(LiftoffScore, ("truth", "decider", "rule")) == models.Q(call__isnull=True)


def test_a_score_needs_a_call_or_a_truth():
    checks = [c for c in LiftoffScore._meta.constraints if isinstance(c, models.CheckConstraint)]
    assert len(checks) == 1
    assert checks[0].condition == models.Q(call__isnull=False) | models.Q(truth__isnull=False)
    assert not [
        c
        for model in (LiftoffWitnessEvent, LiftoffCall, LiftoffTruth)
        for c in model._meta.constraints
        if isinstance(c, models.CheckConstraint)
    ]


def test_names_fit_the_database_limits():
    # Django allows 30 characters for an index name; PostgreSQL allows 63 for any name.
    for model in TABLES:
        for index in model._meta.indexes:
            assert len(index.name) <= 30, index.name
        for constraint in model._meta.constraints:
            assert len(constraint.name) <= 63, constraint.name
        assert len(model._meta.db_table) <= 63


def test_the_models_pass_the_django_checks():
    call_command("check", "launch_liftoff")


# --- The settings columns match section 3.5 -----------------------------------


def test_the_settings_model_has_the_21_new_columns_and_no_other_new_one():
    names = {f.name for f in LiftoffAdminSettings._meta.concrete_fields if f.name != "id"}
    assert names - OLD_SETTINGS == set(SETTINGS)
    assert len(SETTINGS) == 21
    assert OLD_SETTINGS <= names


@pytest.mark.parametrize("name", list(SETTINGS))
def test_each_new_settings_column_has_the_type_and_default_of_section_3_5(name):
    field = LiftoffAdminSettings._meta.get_field(name)
    kind, default = SETTINGS[name]
    assert type(field).__name__ == kind
    assert field.default == default
    assert type(field.default) is type(default)
    assert field.null is False


def test_engine_is_modes_and_rejects_the_rest():
    field = LiftoffAdminSettings._meta.get_field("engine")
    assert field.max_length == 8
    assert [value for value, _ in field.choices] == ["modes"]
    assert "rules" not in field.help_text
    field.clean("modes", None)
    for bad in ("rules", "fast"):
        with pytest.raises(ValidationError):
            field.clean(bad, None)


@pytest.mark.parametrize("name", NUMBER_COLUMNS)
def test_each_number_column_refuses_zero_and_more_than_ten_times_its_default(name):
    field = LiftoffAdminSettings._meta.get_field(name)
    default = SETTINGS[name][1]
    field.run_validators(default)
    field.run_validators(default * 10)
    for bad in (0, -1, default * 10 + 1):
        with pytest.raises(ValidationError):
            field.run_validators(bad)


@pytest.mark.parametrize("name", NUMBER_COLUMNS)
def test_each_number_column_names_its_unit_and_default_in_the_help_text(name):
    field = LiftoffAdminSettings._meta.get_field(name)
    assert f"Default: {SETTINGS[name][1]}." in field.help_text
    assert "Unit: " in field.help_text


def test_the_defaults_equal_the_engine_params_where_a_field_of_that_name_exists():
    params = EngineParams()
    matched = []
    for field in dataclasses.fields(EngineParams):
        if field.name in SETTINGS:
            matched.append(field.name)
            column = LiftoffAdminSettings._meta.get_field(field.name)
            assert column.default == getattr(params, field.name), field.name
            assert type(column.default) is type(getattr(params, field.name)), field.name
    # Every number of EngineParams but one has a column; the other two columns are settings of
    # section 3.5 that EngineParams does not hold.
    # ``max_model_calls`` is a code default with no column (Tasks#1919).
    assert sorted(matched) == sorted(
        f.name for f in dataclasses.fields(EngineParams) if f.name != "max_model_calls"
    )
    assert set(NUMBER_COLUMNS) - set(matched) == {
        "event_log_days",
        "truth_tail_s",
    }


def test_a_new_settings_row_takes_the_new_defaults():
    row = LiftoffAdminSettings.load()
    for name, (_, default) in SETTINGS.items():
        assert getattr(row, name) == default, name


# --- The migration ---------------------------------------------------------


def test_makemigrations_check_is_clean():
    out = io.StringIO()
    call_command("makemigrations", "--check", "--dry-run", stdout=out)
    assert "No changes detected" in out.getvalue()


def test_the_migrations_are_the_five_known_files():
    executor = MigrationExecutor(connection)
    names = sorted(n for app, n in executor.loader.disk_migrations if app == "launch_liftoff")
    assert names[:3] == ["0001_initial", "0002_liftoffadminsettings", names[2]]
    assert names[2].startswith("0003_")
    assert names[3].startswith("0004_")  # the engine default and a help text: no column changes
    assert names[4] == "0005_drop_rules_settings"  # the four rules settings and the rules choice
    assert len(names) == 5


@pytest.mark.django_db(transaction=True)
def test_the_migration_keeps_a_settings_row_and_gives_it_the_defaults():
    executor = MigrationExecutor(connection)
    latest = executor.loader.graph.leaf_nodes()
    old = [("launch_liftoff", "0002_liftoffadminsettings")]
    try:
        executor.migrate(old)
        old_apps = MigrationExecutor(connection).loader.project_state(old).apps
        settings_row = old_apps.get_model("launch_liftoff", "LiftoffAdminSettings")
        detection = old_apps.get_model("launch_liftoff", "LiftoffDetection")
        settings_row.objects.create(pk=1, max_frame_age=42.0, enabled=True, notify="log")
        detection.objects.create(launch_key="k", started_at="2026-12-13T00:00:00Z")

        executor = MigrationExecutor(connection)
        executor.migrate(latest)
        row = LiftoffAdminSettings.objects.get(pk=1)
        assert (row.max_frame_age, row.enabled, row.notify) == (42.0, True, "log")
        for name, (_, default) in SETTINGS.items():
            # The "rules" that 0003 gave the row became "modes" in 0005.
            assert getattr(row, name) == default, name
        assert liftoff_models.LiftoffDetection.objects.filter(launch_key="k").count() == 1
        assert LiftoffWitnessEvent.objects.count() == 0
    finally:
        MigrationExecutor(connection).migrate(latest)


# --- Migration 0005: forward and backward ------------------------------------

AT_0004 = [("launch_liftoff", "0004_engine_modes_default_speech_chunk_help")]
AT_0005 = [("launch_liftoff", "0005_drop_rules_settings")]
DROPPED = {
    "close_before": timedelta(minutes=10),
    "close_after": timedelta(minutes=10),
    "step_far": 60.0,
    "step_close": 15.0,
}
# Kept columns, each set to a value that is not its default.
KEPT = {
    "enabled": True,
    "notify": "log",
    "sites": ["x"],
    "lead": timedelta(minutes=7),
    "grace": timedelta(minutes=8),
    "long_delay": timedelta(hours=2),
    "max_frame_age": 33.0,
    "live_check_every": 44.0,
    "max_parallel": 2,
    "max_cost_usd": Decimal("0.500000"),
    "transcriber": "pkg.Name",
    "look_every_s": 2.5,
    "speech_chunk_s": 7.0,
    "event_log_days": 12,
}


def _row_at(target):
    apps = MigrationExecutor(connection).loader.project_state(target).apps
    return apps.get_model("launch_liftoff", "LiftoffAdminSettings").objects.values().get(pk=1)


def _columns():
    table = LiftoffAdminSettings._meta.db_table
    with connection.cursor() as cursor:
        return {c.name for c in connection.introspection.get_table_description(cursor, table)}


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("stored", ["rules", "modes"])
def test_0005_forward_and_back_keeps_values_and_turns_rules_into_modes(stored):
    latest = MigrationExecutor(connection).loader.graph.leaf_nodes()
    try:
        MigrationExecutor(connection).migrate(AT_0004)
        assert set(DROPPED) <= _columns()
        old = MigrationExecutor(connection).loader.project_state(AT_0004).apps
        model = old.get_model("launch_liftoff", "LiftoffAdminSettings")
        odd = {name: value for name, value in DROPPED.items()}
        odd.update(close_before=timedelta(minutes=3), step_far=11.0)
        model.objects.create(pk=1, engine=stored, **odd, **KEPT)

        MigrationExecutor(connection).migrate(AT_0005)
        assert not set(DROPPED) & _columns()
        row = _row_at(AT_0005)
        assert {name: row[name] for name in KEPT} == KEPT
        assert row["engine"] == "modes"

        MigrationExecutor(connection).migrate(AT_0004)
        assert set(DROPPED) <= _columns()
        row = _row_at(AT_0004)
        assert {name: row[name] for name in KEPT} == KEPT
        assert row["engine"] == "modes"  # backward changes no data
        assert {name: row[name] for name in DROPPED} == DROPPED  # the old defaults

        MigrationExecutor(connection).migrate(AT_0005)
        assert _row_at(AT_0005)["engine"] == "modes"
    finally:
        MigrationExecutor(connection).migrate(latest)


@pytest.mark.django_db(transaction=True)
def test_0005_runs_with_no_settings_row():
    latest = MigrationExecutor(connection).loader.graph.leaf_nodes()
    try:
        MigrationExecutor(connection).migrate(AT_0004)
        MigrationExecutor(connection).migrate(AT_0005)
        MigrationExecutor(connection).migrate(AT_0004)
        MigrationExecutor(connection).migrate(AT_0005)
        assert not LiftoffAdminSettings.objects.exists()
    finally:
        MigrationExecutor(connection).migrate(latest)


# --- The database enforces the constraints ---------------------------------

T0 = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)


@pytest.fixture
def detection(db):
    return liftoff_models.LiftoffDetection.objects.create(launch_key="k", started_at=T0)


def test_a_second_event_with_the_same_seq_is_refused(detection):
    fields = {"witness": "look", "kind": "look", "value": {}, "frame_at": T0, "arrived_at": T0}
    LiftoffWitnessEvent.objects.create(detection=detection, seq=1, **fields)
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffWitnessEvent.objects.create(detection=detection, seq=1, **fields)
    LiftoffWitnessEvent.objects.create(detection=detection, seq=2, **fields)


def test_a_null_status_id_still_makes_two_truth_rows_differ_only_by_the_partial_rule(detection):
    base = {"launch_key": "k", "ll_updated_at": T0, "seen_at": T0, "source": "host_model"}
    LiftoffTruth.objects.create(kind="status", status_id=3, **base)
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffTruth.objects.create(kind="status", status_id=3, **base)
    # The status rule does not apply to a net row, and the net rule does not apply to a status row.
    LiftoffTruth.objects.create(kind="net", net=T0, **base)
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffTruth.objects.create(kind="net", net=T0, **base)
    LiftoffTruth.objects.create(kind="status", status_id=4, **base)


def test_a_score_with_neither_call_nor_truth_is_refused(detection):
    fields = {"detection": detection, "decider": "d", "rule": "v1", "kind": "liftoff"}
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffScore.objects.create(label="missed", **fields)


def test_a_call_is_scored_once_for_each_rule(detection):
    call = LiftoffCall.objects.create(
        detection=detection,
        decider="d",
        kind="liftoff",
        called_at=T0,
        decided_at=T0,
        decided_seq=5,
        live=True,
    )
    fields = {"detection": detection, "decider": "d", "kind": "liftoff", "call": call}
    LiftoffScore.objects.create(rule="v1", label="matched", **fields)
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffScore.objects.create(rule="v1", label="matched", **fields)
    LiftoffScore.objects.create(rule="v2", label="matched", **fields)
    assert (call.signals, call.level, call.from_record, call.wire_light) == ([], "", False, None)


def test_a_change_with_no_call_is_scored_once_for_each_decider_and_rule(detection):
    truth = LiftoffTruth.objects.create(
        kind="status",
        status_id=6,
        launch_key="k",
        ll_updated_at=T0,
        seen_at=T0,
        source="host_model",
    )
    fields = {"detection": detection, "truth": truth, "kind": "liftoff", "label": "missed"}
    LiftoffScore.objects.create(decider="a", rule="v1", **fields)
    with pytest.raises(IntegrityError), transaction.atomic():
        LiftoffScore.objects.create(decider="a", rule="v1", **fields)
    LiftoffScore.objects.create(decider="b", rule="v1", **fields)
    LiftoffScore.objects.create(decider="a", rule="v2", **fields)


def test_deleting_a_watch_takes_its_events_calls_and_scores_but_keeps_the_truth(detection):
    LiftoffWitnessEvent.objects.create(
        detection=detection, seq=1, witness="w", kind="k", value={}, frame_at=T0, arrived_at=T0
    )
    call = LiftoffCall.objects.create(
        detection=detection, decider="d", kind="scrub", called_at=T0, decided_at=T0,
        decided_seq=1, live=False, level="high",
    )  # fmt: skip
    truth = LiftoffTruth.objects.create(
        detection=detection, kind="net", net=T0, launch_key="k", ll_updated_at=T0, seen_at=T0,
        source="host_model",
    )  # fmt: skip
    LiftoffScore.objects.create(
        detection=detection, decider="d", call=call, truth=truth, rule="v1", kind="scrub",
        label="matched",
    )  # fmt: skip
    detection.delete()
    assert not LiftoffWitnessEvent.objects.exists()
    assert not LiftoffCall.objects.exists()
    assert not LiftoffScore.objects.exists()
    truth.refresh_from_db()
    assert truth.detection_id is None
