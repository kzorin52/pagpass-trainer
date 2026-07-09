"""Small, dependency-free helpers for human-friendly progress bars and ETAs.

Shared by the trainer (step-based) and the generator (guess/byte-based). Nothing
here forces a device sync or allocates — it is pure formatting plus a throttled
single-line writer that degrades to periodic full lines when the stream is not a
TTY (so a redirected log stays readable instead of filling with control codes).
"""

import sys
import time
from typing import Optional, TextIO

_EIGHTHS = " ▏▎▍▌▋▊▉█"


def fmt_duration(seconds: float) -> str:
    """``3725`` -> ``"1h02m"``; ``125`` -> ``"2m05s"``; ``9`` -> ``"9s"``."""

    seconds = int(max(0, round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return "{}h{:02d}m".format(hours, minutes)
    if minutes:
        return "{}m{:02d}s".format(minutes, secs)
    return "{}s".format(secs)


def fmt_count(n: float) -> str:
    """``1_500_000`` -> ``"1.5M"`` (K/M/B), small values printed with a comma."""

    n = float(n)
    for suffix, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return "{:.1f}{}".format(n / div, suffix)
    return "{:,}".format(int(n))


def bar(frac: float, width: int = 18) -> str:
    """A smooth unicode progress bar of fixed ``width`` for ``frac`` in [0, 1]."""

    frac = min(max(frac, 0.0), 1.0)
    filled = frac * width
    full = int(filled)
    out = "█" * full
    if full < width:
        out += _EIGHTHS[int((filled - full) * 8)]
        out += " " * (width - full - 1)
    return out


class ProgressMeter:
    """Throttled single-line progress writer with a bar and an ETA.

    ``update(done, extra)`` redraws in place on a TTY (carriage return) and
    otherwise emits a fresh line at a slower cadence so tailing a log file does
    not drown in updates. ETA is a simple elapsed/fraction extrapolation, which
    is stable and honest even when the work rate drifts.
    """

    def __init__(self, total: float, stream: Optional[TextIO] = None,
                 prefix: str = "", min_interval: Optional[float] = None):
        self.total = max(1e-9, float(total))
        self.stream = stream if stream is not None else sys.stderr
        self.prefix = prefix
        self.start = time.time()
        self._last = 0.0
        self._isatty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.min_interval = min_interval if min_interval is not None else (0.25 if self._isatty else 5.0)

    def update(self, done: float, extra: str = "", force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last) < self.min_interval:
            return
        self._last = now
        frac = min(done / self.total, 1.0)
        elapsed = now - self.start
        eta = fmt_duration(elapsed / frac - elapsed) if frac > 1e-6 else "--"
        line = "{}{} {:5.1f}%  {}  ·  {} elapsed  ·  ETA {}".format(
            self.prefix, bar(frac), 100.0 * frac,
            extra, fmt_duration(elapsed), eta)
        if self._isatty:
            self.stream.write("\r" + line + "\033[K")
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def close(self, extra: str = "") -> None:
        """Final redraw at 100% (or with ``extra``), then end the line cleanly."""

        self.update(self.total, extra=extra, force=True)
        if self._isatty:
            self.stream.write("\n")
            self.stream.flush()


def eta_seconds(elapsed: float, done: float, total: float) -> Optional[float]:
    """Elapsed/fraction ETA in seconds, or None when it can't be estimated yet."""

    if total <= 0 or done <= 0:
        return None
    frac = min(done / total, 1.0)
    if frac <= 1e-9:
        return None
    return elapsed / frac - elapsed
