"""Keep ``docs/decision-tree.md`` true to the code.

The Mermaid diagram must show exactly the moves of the real mode table, and each row of the
Constants table must give the value that the code (and the setting default) holds.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import fields
from datetime import timedelta
from pathlib import Path

import pytest

from launch_liftoff import conf
from launch_liftoff.engine import params as params_module
from launch_liftoff.engine.params import EngineParams
from launch_liftoff.engine.runner import engine_parts

DOC = Path(__file__).resolve().parents[1] / "docs" / "decision-tree.md"
START = "[*]"
_ARROW = re.compile(r"^\s*(\S+)\s*-->\s*(\S+)\s*(?::.*)?$")
_PARAMS_PATH = "launch_liftoff.engine.params.EngineParams."
_NONE = "-"


def _text() -> str:
    return DOC.read_text(encoding="utf-8")


def _mermaid(text: str) -> str:
    found = re.findall(r"```mermaid\n(.*?)```", text, re.DOTALL)
    assert len(found) == 1, "the page must hold exactly one Mermaid block"
    return found[0]


def _arrows(block: str) -> set[tuple[str, str]]:
    arrows = set()
    for line in block.splitlines():
        match = _ARROW.match(line)
        if match:
            arrows.add((match.group(1), match.group(2)))
    return arrows


def _constants(text: str) -> list[dict[str, str]]:
    section = text.split("\n## Constants\n", 1)
    assert len(section) == 2, "the page must have a '## Constants' section"
    body = section[1].split("\n## ", 1)[0]
    lines = [line for line in body.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = []
    for line in lines[2:]:  # skip the header and the --- line
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        assert len(cells) == len(header), f"bad table row: {line}"
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def _resolve(path: str) -> object:
    """Import ``a.b.c.NAME`` or ``a.b.c.Class.attr``."""
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise AssertionError(f"cannot import {path}")


def _same(stated: str, unit: str, real: object) -> bool:
    if isinstance(real, timedelta):
        real = real.total_seconds() if unit == "s" else None
    if isinstance(real, bool) or not isinstance(real, int | float):
        return False
    return float(stated) == float(real)


def test_diagram_moves_are_the_mode_table():
    table = engine_parts().table
    real = {(row.name, exit.to) for row in table.rows for exit in row.exits}
    for source, target in real:
        assert table.allows(source, target)
    arrows = _arrows(_mermaid(_text()))
    drawn = {(a, b) for a, b in arrows if START not in (a, b)}
    assert drawn - real == set(), "the page draws moves the table does not allow"
    assert real - drawn == set(), "the page misses moves of the table"


def test_diagram_start_and_final_modes():
    table = engine_parts().table
    arrows = _arrows(_mermaid(_text()))
    assert {b for a, b in arrows if a == START} == {table.start}
    finals = {row.name for row in table.rows if row.final}
    assert {a for a, b in arrows if b == START} == finals


def test_every_mode_has_a_section():
    text = _text()
    for row in engine_parts().table.rows:
        assert re.search(rf"^## .*\b{row.name}\b", text, re.MULTILINE), row.name


def test_constants_match_the_code():
    rows = _constants(_text())
    assert rows, "the Constants table is empty"
    for row in rows:
        name, value, unit = row["Name"], row["Value"], row["Unit"]
        path, setting = row["Python path"], row["Setting"]
        assert path != _NONE or setting != _NONE, f"{name}: give a path or a setting"
        if path != _NONE:
            assert path.rsplit(".", 1)[-1] == name, f"{name}: the path ends in another name"
            real = _resolve(path)
            assert _same(value, unit, real), f"{name}: the page says {value}, the code {real!r}"
        if path.startswith(_PARAMS_PATH):
            code_only = name in params_module._CODE_ONLY
            want = _NONE if code_only else name.upper()
            assert setting == want, f"{name}: the setting is {want}, the page says {setting}"
        if setting != _NONE:
            default = conf.DEFAULTS[setting]
            assert _same(value, unit, default), (
                f"{setting}: the page says {value}, the default is {default!r}"
            )


# Engine numbers that no tree and no runner rule of the page reads: the start of a watch and the
# cap on looks in flight.
_NOT_ON_PAGE = {"watch_start_before_s", "max_looks_in_flight"}


@pytest.mark.parametrize(
    "field", [f.name for f in fields(EngineParams) if f.name not in _NOT_ON_PAGE]
)
def test_engine_numbers_are_listed(field):
    """A new number in ``EngineParams`` must be added to the page (or to ``_NOT_ON_PAGE``)."""
    names = {row["Name"] for row in _constants(_text())}
    assert field in names
