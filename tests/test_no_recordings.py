"""Guard: no webcast recording or recording artefact in the public repository.

Under ``src/`` and ``tests/`` this fails for:
- any file that is not a known text type (a picture, audio, video, a stream segment) and is
  over 20 KB;
- a file whose name holds ``replies`` or ``transcript`` and ends in ``.json`` or ``.jsonl``.
Small hand-made stubs are fine.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_MEDIA_BYTES = 20 * 1024
# Text types the repository uses. Every other type is capped, so a new media type is caught
# without a list of media suffixes. Caption files (.srt, .vtt) are text but are capped too.
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".json", ".yml", ".yaml", ".cfg", ".ini", ".html", ".css",
    ".js", ".csv", ".lock", ".rst", ".sh", ".typed", ".po", ".pot",
}  # fmt: skip
ARTEFACT_NAMES = ("*replies*.json*", "*transcript*.json*")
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
        elif path.suffix.lower() not in TEXT_SUFFIXES and path.stat().st_size > MAX_MEDIA_BYTES:
            bad.append(f"{rel}: non-text file over {MAX_MEDIA_BYTES} bytes")
    return bad


def test_repository_has_no_recordings():
    assert violations(ROOT, repo_files(ROOT)) == []


def test_guard_sees_a_media_file_over_20_kb(tmp_path):
    big = tmp_path / "tests" / "frame.jpg"
    big.parent.mkdir()
    big.write_bytes(b"x" * (MAX_MEDIA_BYTES + 1))
    assert violations(tmp_path, repo_files(tmp_path)) == [
        f"tests/frame.jpg: non-text file over {MAX_MEDIA_BYTES} bytes"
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


def test_guard_sees_other_media_types_over_20_kb(tmp_path):
    names = ["clip.webp", "stream.ts", "a.mov", "b.mkv", "c.flac", "d.ogg", "e.m3u8", "f.srt"]
    files = []
    for name in names:
        path = tmp_path / "tests" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x" * (MAX_MEDIA_BYTES + 1))
        files.append(path)
    assert len(violations(tmp_path, files)) == len(names)


def test_guard_sees_artefact_name_variants(tmp_path):
    files = []
    for name in ("RecordedReplies.json", "replies_x.json", "Transcript-9.JSON", "transcript.jsonl"):
        path = tmp_path / "src" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
        files.append(path)
    assert len(violations(tmp_path, files)) == 4


def test_scan_finds_a_new_untracked_file_in_a_git_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, timeout=30)
    big = tmp_path / "tests" / "clip.webp"
    big.parent.mkdir()
    big.write_bytes(b"x" * (MAX_MEDIA_BYTES + 1))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("")
    assert violations(tmp_path, repo_files(tmp_path)) == [
        f"tests/clip.webp: non-text file over {MAX_MEDIA_BYTES} bytes"
    ]
