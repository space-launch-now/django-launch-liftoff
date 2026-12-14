"""``YtDlpFrameSource``: read a YouTube or X live stream with ``yt-dlp`` and ``ffmpeg``.

Install the extra: ``pip install django-launch-liftoff[ytdlp]`` (and put ``ffmpeg`` on the PATH).

- Lazy. Importing this module starts nothing. ``open`` makes no call. The first call that needs
  the stream runs ``yt-dlp -J`` through ``runner``.
- No cookie, proxy, login, header or user-agent option exists here, and none may be added
  (plan 8.4). A refusal from the site (HTTP 403 or 429, a sign-in or bot check, a captcha)
  becomes ``StreamRefused`` with the site and the reason, and the caller stops reading that site.
- ``runner(args, timeout)`` runs a short command and returns an object with ``returncode``,
  ``stdout`` and ``stderr``. ``popen(args, **kw)`` starts a long ``ffmpeg`` process. Tests inject
  fakes for both, so no process starts in a test.

Frames come from one background ``ffmpeg`` that writes a JPEG every ``FRAME_EVERY_S`` seconds
into a rolling buffer. Audio comes from a second ``ffmpeg`` that writes 16 kHz mono PCM into a
rolling buffer. ``frames`` and ``audio`` read the buffers and wait for nothing but the first
frame.

The new engine uses ``open_feed(fps)``: its own ``ffmpeg`` at ``fps`` frames a second, a
``FrameFeed`` that it fills. ``frames`` keeps its 5 s reader for the old engine.
"""

from __future__ import annotations

import io
import json
import subprocess
import threading
import time
import wave
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from launch_liftoff.engine.feeds import FrameFeed
from launch_liftoff.errors import NotLive, StreamEnded, StreamError, StreamRefused
from launch_liftoff.types import AudioClip, Frame, LiveCheck, LiveStream, StreamRef

FRAME_EVERY_S = 5.0
BUFFER_FRAMES = 40
AUDIO_RATE = 16000
AUDIO_BUFFER_S = 150
YTDLP_TIMEOUT_S = 60.0
WARMUP_S = 25.0

_REFUSAL_MARKERS = (
    "http error 403",
    "http error 429",
    "403: forbidden",
    "429: too many requests",
    "too many requests",
    "sign in to confirm",
    "confirm you're not a bot",
    "confirm you’re not a bot",
    "not a bot",
    "captcha",
    "sign in",
    "log in",
    "login required",
    "forbidden",
)
_UPCOMING_MARKERS = (
    "is upcoming",
    "is_upcoming",
    "will begin in",
    "premieres in",
    "live event will begin",
)
_ENDED_MARKERS = ("was live", "post_live", "live event has ended", "recording is not available")


def run_command(args: Sequence[str], timeout: float) -> Any:
    """The default runner: ``subprocess.run`` with captured output and a timeout."""
    return subprocess.run(  # noqa: S603
        list(args), capture_output=True, text=True, timeout=timeout, check=False
    )


def classify_error(stderr: str, site: str) -> Exception:
    """Map yt-dlp or ffmpeg error text to an error. A refusal is never retried by the module."""
    text = (stderr or "").strip()
    lowered = text.lower()
    for marker in _REFUSAL_MARKERS:
        if marker in lowered:
            return StreamRefused(f"{site} refused the stream: {marker}", site=site, reason=marker)
    return StreamError(text[-300:] or "the stream tool failed")


def _status_from_text(stderr: str) -> str | None:
    lowered = (stderr or "").lower()
    if any(m in lowered for m in _UPCOMING_MARKERS):
        return "upcoming"
    if any(m in lowered for m in _ENDED_MARKERS):
        return "ended"
    return None


def live_check_from_info(info: dict[str, Any]) -> LiveCheck:
    """Read the ``yt-dlp -J`` fields: ``live_status``, ``is_live`` and the start time."""
    stamp = info.get("release_timestamp") or info.get("timestamp")
    started = datetime.fromtimestamp(float(stamp), UTC) if stamp else None
    status = info.get("live_status")
    if status == "is_live" or (status is None and info.get("is_live") is True):
        return LiveCheck(live=True, status="live", started_at=started)
    if status == "is_upcoming":
        return LiveCheck(live=False, status="upcoming", started_at=started, reason="is upcoming")
    if status in ("was_live", "post_live"):
        return LiveCheck(live=False, status="ended", started_at=started, reason=str(status))
    return LiveCheck(
        live=False, status="replay", started_at=started, reason=f"live_status={status}"
    )


def media_url(info: dict[str, Any]) -> str:
    """The URL for ffmpeg: the top-level one, else the tallest video format up to 720 p."""
    if info.get("url"):
        return str(info["url"])
    formats = [f for f in info.get("formats") or [] if f.get("url") and f.get("vcodec") != "none"]
    if not formats:
        raise StreamError("yt-dlp gave no stream URL")
    small = [f for f in formats if (f.get("height") or 0) <= 720] or formats
    return str(max(small, key=lambda f: f.get("height") or 0)["url"])


class _JpegCutter:
    """Cut a byte stream into JPEG images (SOI ``FFD8`` to EOI ``FFD9``). Each frame is stamped
    with the time it leaves the pipe and handed to ``on_frame``."""

    def __init__(self, clock: Callable[[], datetime], on_frame: Callable[[Frame], None]):
        self._clock = clock
        self._on_frame = on_frame
        self._pending = b""

    def feed(self, chunk: bytes) -> None:
        self._pending += chunk
        while True:
            start = self._pending.find(b"\xff\xd8")
            if start == -1:
                # keep a trailing 0xFF: the next chunk may start with 0xD8 (a split SOI)
                self._pending = b"\xff" if self._pending.endswith(b"\xff") else b""
                return
            end = self._pending.find(b"\xff\xd9", start + 2)
            if end == -1:
                self._pending = self._pending[start:]
                return
            jpeg = self._pending[start : end + 2]
            self._pending = self._pending[end + 2 :]
            self._on_frame(Frame(jpeg=jpeg, taken_at=self._clock()))


class _JpegBuffer:
    """Keep the newest frames of a JPEG byte stream (the old ``frames`` path)."""

    def __init__(self, clock: Callable[[], datetime], keep: int = BUFFER_FRAMES):
        self._lock = threading.Lock()
        self.frames: deque[Frame] = deque(maxlen=keep)
        self._cutter = _JpegCutter(clock, self._add)

    def _add(self, frame: Frame) -> None:
        with self._lock:
            self.frames.append(frame)

    def feed(self, chunk: bytes) -> None:
        self._cutter.feed(chunk)

    def snapshot(self) -> list[Frame]:
        with self._lock:
            return list(self.frames)


class _PcmBuffer:
    def __init__(self, keep_s: int = AUDIO_BUFFER_S):
        self._lock = threading.Lock()
        self._data = bytearray()
        self._keep = keep_s * AUDIO_RATE * 2

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            self._data += chunk
            if len(self._data) > self._keep:
                del self._data[: len(self._data) - self._keep]

    def tail(self, seconds: float) -> bytes:
        size = int(seconds * AUDIO_RATE) * 2
        with self._lock:
            return bytes(self._data[-size:]) if size else b""


READ_SIZE = 65536
STDERR_TAIL_BYTES = 4096


def _read_some(stream: Any) -> bytes:
    """Bytes that are there now, at most ``READ_SIZE``, waiting only for the first one.

    ``Popen(stdout=PIPE)`` gives a ``BufferedReader`` whose ``read(n)`` waits for ``n`` bytes, so
    a JPEG of 20 KB waited for the frames behind it (Tasks#1944). ``read1`` makes one read of the
    pipe and returns what that gave: on Linux (``read`` of the descriptor) and on Windows (the
    pipe read) alike. It also works on any buffered reader, so the pipe and the arguments of
    ``Popen`` stay as they were. A stream without ``read1`` (a bare fake) falls back to ``read``.
    """
    reader = getattr(stream, "read1", None)
    return reader(READ_SIZE) if reader is not None else stream.read(READ_SIZE)


class _StderrTail:
    """Read the stderr of one child until it ends and keep the last ``STDERR_TAIL_BYTES``.

    Nobody else reads that pipe, and a full pipe blocks the child. The tail is the error text
    for ``classify_error``; the rest is dropped.
    """

    def __init__(self, stream: Any) -> None:
        self._lock = threading.Lock()
        self._tail = b""
        self.thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self.thread.start()

    def _drain(self, stream: Any) -> None:
        try:
            while True:
                chunk = _read_some(stream)
                if not chunk:
                    return
                with self._lock:
                    self._tail = (self._tail + chunk)[-STDERR_TAIL_BYTES:]
        except (OSError, ValueError):  # the pipe closed under us
            return

    def text(self, wait_s: float = 0.0) -> str:
        """The tail as text. With ``wait_s``, first wait that long for the pipe to end."""
        if wait_s:
            self.thread.join(timeout=wait_s)
        with self._lock:
            return self._tail.decode("utf-8", "replace")


def _pump(
    stream: Any, sink: Callable[[bytes], None], on_end: Callable[[], None] | None = None
) -> None:
    try:
        while True:
            chunk = _read_some(stream)
            if not chunk:
                return
            sink(chunk)
    finally:
        if on_end is not None:
            on_end()


class YtDlpStream:
    def __init__(
        self,
        ref: StreamRef,
        *,
        ytdlp: str,
        ffmpeg: str,
        runner: Callable[[Sequence[str], float], Any],
        popen: Callable[..., Any] | None,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        timeout: float,
        warmup_s: float,
    ):
        self.ref = ref
        self._ytdlp, self._ffmpeg = ytdlp, ffmpeg
        self._runner, self._popen = runner, popen
        self._clock, self._sleep = clock, sleep
        self._timeout, self._warmup_s = timeout, warmup_s
        self._url: str | None = None
        self._video = _JpegBuffer(clock)
        self._pcm = _PcmBuffer()
        self._procs: dict[str, Any] = {}
        self._stderr: dict[str, _StderrTail] = {}
        self._feeds: dict[float, FrameFeed] = {}
        self._threads: list[threading.Thread] = []

    @property
    def site(self) -> str:
        return self.ref.kind

    # --- yt-dlp ---------------------------------------------------------------------------

    def _info(self) -> dict[str, Any]:
        args = [self._ytdlp, "-J", "--no-warnings", "--no-playlist", self.ref.url]
        result = self._runner(args, self._timeout)
        if result.returncode != 0:
            status = _status_from_text(result.stderr)
            refusal = classify_error(result.stderr, self.site)
            if isinstance(refusal, StreamRefused):
                raise refusal
            if status == "upcoming":
                return {"live_status": "is_upcoming"}
            if status == "ended":
                return {"live_status": "was_live"}
            raise refusal
        try:
            info = json.loads(result.stdout)
        except (TypeError, ValueError) as exc:
            raise StreamError("yt-dlp did not return JSON") from exc
        if not isinstance(info, dict):
            raise StreamError("yt-dlp did not return an object")
        return info

    def live_check(self) -> LiveCheck:
        info = self._info()
        check = live_check_from_info(info)
        if check.live and self._url is None:
            self._url = media_url(info)
        return check

    # --- ffmpeg ---------------------------------------------------------------------------

    def _start(
        self,
        name: str,
        args: list[str],
        sink: Callable[[bytes], None],
        on_end: Callable[[], None] | None = None,
    ) -> None:
        if name in self._procs:
            return
        if self._url is None:
            self._url = media_url(self._info())
        popen = self._popen or subprocess.Popen
        proc = popen(  # noqa: S603
            [self._ffmpeg, "-hide_banner", "-loglevel", "error", "-i", self._url, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._procs[name] = proc
        if getattr(proc, "stderr", None) is not None:
            self._stderr[name] = _StderrTail(proc.stderr)
        thread = threading.Thread(target=_pump, args=(proc.stdout, sink, on_end), daemon=True)
        thread.start()
        self._threads.append(thread)

    def _start_video(self) -> None:
        fps = f"fps=1/{FRAME_EVERY_S:g},scale=640:-2"
        self._start(
            "video",
            ["-an", "-vf", fps, "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "5", "-"],
            self._video.feed,
        )

    def open_feed(self, fps: float = 1.0) -> FrameFeed:
        """Start one ``ffmpeg`` that writes ``fps`` frames a second and return the feed it fills.

        Each frame gets its time when it leaves the pipe. The feed keeps the newest
        ``BUFFER_S`` seconds. A second call with the same ``fps`` returns the same feed; a
        different ``fps`` starts its own process. It runs beside the ``frames`` reader, which
        is not changed.
        """
        if fps <= 0:
            raise StreamError("a frame feed needs a rate above zero")
        feed = self._feeds.get(fps)
        if feed is None:
            feed = FrameFeed(self._clock)
            cutter = _JpegCutter(self._clock, feed.push)
            self._start(
                f"feed-{fps:g}",
                [
                    "-an",
                    "-vf",
                    f"fps={fps:g},scale=640:-2",
                    "-f",
                    "image2pipe",
                    "-c:v",
                    "mjpeg",
                    "-q:v",
                    "5",
                    "-",
                ],
                cutter.feed,
                feed.finish,
            )
            self._feeds[fps] = feed
        return feed

    def _start_audio(self) -> None:
        args = ["-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "-"]
        self._start("audio", args, self._pcm.feed)

    def _exit_error(self, name: str) -> Exception | None:
        proc = self._procs.get(name)
        if proc is None or proc.poll() is None:
            return None
        tail = self._stderr.get(name)
        stderr = tail.text(wait_s=1.0) if tail is not None else ""
        error = classify_error(stderr, self.site)
        return error if isinstance(error, StreamRefused) else StreamEnded("ffmpeg has stopped")

    def frames(self, count: int, step_s: float) -> list[Frame]:
        self._start_video()
        deadline = time.monotonic() + self._warmup_s
        while not self._video.snapshot():
            error = self._exit_error("video")
            if error is not None:
                raise error
            if time.monotonic() >= deadline:
                raise StreamError("no frame arrived from ffmpeg")
            self._sleep(0.5)
        buffered = self._video.snapshot()
        picked = [buffered[-1]]
        for frame in reversed(buffered[:-1]):
            if len(picked) >= count:
                break
            if (picked[-1].taken_at - frame.taken_at).total_seconds() >= step_s - 1.0:
                picked.append(frame)
        picked.reverse()
        return picked

    def audio(self, seconds: float) -> AudioClip | None:
        self._start_audio()
        pcm = self._pcm.tail(seconds)
        if not pcm:
            return None
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(AUDIO_RATE)
            wav.writeframes(pcm)
        duration = len(pcm) / (AUDIO_RATE * 2)
        return AudioClip(
            data=out.getvalue(),
            started_at=self._clock() - timedelta(seconds=duration),
            duration_s=duration,
            sample_rate=AUDIO_RATE,
            encoding="wav",
        )

    def close(self) -> None:
        """Stop every ``ffmpeg``, end every feed (no subscriber runs again) and wait up to a
        second for each reader thread, which ends when its pipe closes. A process that is still
        alive after the wait is killed."""
        for feed in self._feeds.values():
            feed.finish()
        for proc in self._procs.values():
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001, S110
                pass
        for thread in [*self._threads, *(t.thread for t in self._stderr.values())]:
            thread.join(timeout=1.0)
        for proc in self._procs.values():
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:  # noqa: BLE001, S110
                pass
        self._procs.clear()
        self._stderr.clear()
        self._feeds.clear()
        self._threads.clear()


class YtDlpFrameSource:
    """A ``FrameSource`` for one site. Build one for ``youtube`` and one for ``x``."""

    def __init__(
        self,
        kind: str = "youtube",
        *,
        ytdlp: str = "yt-dlp",
        ffmpeg: str = "ffmpeg",
        runner: Callable[[Sequence[str], float], Any] | None = None,
        popen: Callable[..., Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = YTDLP_TIMEOUT_S,
        warmup_s: float = WARMUP_S,
    ):
        self.kind = kind
        self._kw: dict[str, Any] = {
            "ytdlp": ytdlp,
            "ffmpeg": ffmpeg,
            "runner": runner or run_command,
            "popen": popen,
            "clock": clock or (lambda: datetime.now(UTC)),
            "sleep": sleep,
            "timeout": timeout,
            "warmup_s": warmup_s,
        }

    def open(self, ref: StreamRef) -> LiveStream:
        if ref.kind != self.kind:
            raise NotLive(f"this source reads {self.kind}, not {ref.kind}")
        return YtDlpStream(ref, **self._kw)
