"""``wires_installed``: the public probe of the optional extra ``wires`` (Tasks#1917)."""

import importlib.util

from launch_liftoff.engine.witnesses import wires


def _only(missing: str):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        return None if name == missing else real(name, *args, **kwargs)

    return find_spec


def test_the_probe_is_true_when_numpy_and_cv2_are_there(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: object())

    assert wires.wires_installed() is True


def test_the_probe_is_false_when_cv2_is_missing(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", _only("cv2"))

    assert wires.wires_installed() is False


def test_the_probe_is_false_when_numpy_is_missing(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", _only("numpy"))

    assert wires.wires_installed() is False
