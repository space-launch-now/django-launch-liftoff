"""Guard: no webcast recording or recording artefact in the public repository.

Fails for a media file over 20 KB, or a file named ``replies.json`` or ``transcript*.json``,
under ``src/`` or ``tests/``. Small hand-made stubs are fine.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_MEDIA_BYTES = 20 * 1024
MEDIA_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".mp4", ".webm", ".m4a", ".mp3", ".wav", ".srt", ".vtt",
}  # fmt: skip
ARTEFACT_NAMES = ("replies.json", "transcript*.json")
SCANNED = ("src", "tests")


def repo_files(root: Path) -> list[Path]:
    """Tracked and new (not ignored) files under src/ and tests/."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", *SCANNED],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout.decode()
        found = [root / name for name in out.split("\0") if name]
        return [p for p in found if p.is_file()]
    except (OSError, subprocess.SubprocessError):
        return [p for d in SCANNED for p in (root / d).rglob("*") if p.is_file()]


def violations(root: Path, files: list[Path]) -> list[str]:
    bad = []
    for path in files:
        name = path.name.lower()
        rel = path.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(name, pattern) for pattern in ARTEFACT_NAMES):
            bad.append(f"{rel}: name of a recording artefact")
        elif path.suffix.lower() in MEDIA_SUFFIXES and path.stat().st_size > MAX_MEDIA_BYTES:
            bad.append(f"{rel}: media file over {MAX_MEDIA_BYTES} bytes")
    return bad


def test_repository_has_no_recordings():
    assert violations(ROOT, repo_files(ROOT)) == []


def test_guard_sees_a_media_file_over_20_kb(tmp_path):
    big = tmp_path / "tests" / "frame.jpg"
    big.parent.mkdir()
    big.write_bytes(b"x" * (MAX_MEDIA_BYTES + 1))
    assert violations(tmp_path, repo_files(tmp_path)) == [
        f"tests/frame.jpg: media file over {MAX_MEDIA_BYTES} bytes"
    ]


def test_guard_lets_a_small_stub_pass(tmp_path):
    small = tmp_path / "tests" / "stub.JPG"
    small.parent.mkdir()
    small.write_bytes(b"x" * MAX_MEDIA_BYTES)
    assert violations(tmp_path, [small]) == []


def test_guard_sees_artefact_names(tmp_path):
    files = []
    for name in ("replies.json", "transcript.json", "transcript_launch9.json"):
        path = tmp_path / "src" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
        files.append(path)
    assert len(violations(tmp_path, files)) == 3


def test_guard_does_not_flag_python_named_transcript(tmp_path):
    path = tmp_path / "tests" / "test_transcript.py"
    path.parent.mkdir()
    path.write_text("")
    assert violations(tmp_path, [path]) == []


def test_scan_finds_a_new_jpg_in_the_real_repo():
    probe = ROOT / "tests" / "_probe_big.jpg"
    probe.write_bytes(b"x" * (MAX_MEDIA_BYTES + 1))
    try:
        assert violations(ROOT, repo_files(ROOT)) == [
            f"tests/_probe_big.jpg: media file over {MAX_MEDIA_BYTES} bytes"
        ]
    finally:
        probe.unlink()
