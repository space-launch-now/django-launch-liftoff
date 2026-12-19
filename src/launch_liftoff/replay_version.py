"""The version of the installed module, for a replay summary."""

from __future__ import annotations

import json
import subprocess
from importlib import metadata
from pathlib import Path

DISTRIBUTION = "django-launch-liftoff"


def _commit() -> str:
    """The short commit of the module: of a Git install, or of its own source checkout. Never
    asks git about a package that sits in another project's repository."""
    direct = metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id", "")
    if commit:
        return commit[:7]
    source = Path(__file__).resolve().parents[1]
    if source.name != "src" or not (source.parent / ".git").exists():
        return ""
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=source.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()


def module_version() -> str:
    """The installed version, with the short commit when it can be known."""
    try:
        version = metadata.version(DISTRIBUTION)
    except Exception:
        return "unknown"
    try:
        commit = _commit()
    except Exception:
        return version
    return f"{version} (commit {commit})" if commit else version
