"""
code/progress.py - Lightweight terminal progress bar for the pipeline.

Designed to work alongside Python's standard logging without trampling over
log lines. Uses carriage-return overwriting so progress updates stay on one
line; a final newline is printed when the bar is closed.

No external dependencies - pure stdlib only.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Optional


# ── Bar width ─────────────────────────────────────────────────────────────────
_BAR_WIDTH = 30
_BAR_FILLED = "#"
_BAR_EMPTY = "."


# ── Counter ───────────────────────────────────────────────────────────────────

@dataclass
class ProgressBar:
    """
    A simple terminal progress bar that overwrites a single line.

    Usage:
        bar = ProgressBar(total=110, label="Processing messages")
        bar.start()
        for msg in messages:
            ...process...
            bar.update(path="llm_reserve")
        bar.close()

    The bar is a no-op when stdout is not a TTY (e.g. CI logs or file redirect),
    falling back to periodic log lines instead.
    """

    total: int
    label: str = "Progress"
    _current: int = field(default=0, init=False, repr=False)
    _start_time: float = field(default=0.0, init=False, repr=False)
    _path_counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _fallback_count: int = field(default=0, init=False, repr=False)
    _is_tty: bool = field(default=False, init=False, repr=False)
    _last_render: float = field(default=0.0, init=False, repr=False)

    # Minimum seconds between renders to avoid flooding in redirected mode
    _render_interval: float = field(default=0.1, init=False, repr=False)

    def start(self) -> None:
        self._is_tty = sys.stdout.isatty()
        self._start_time = time.monotonic()
        self._last_render = 0.0
        self._render(force=True)

    def update(
        self,
        path: Optional[str] = None,
        fallback: bool = False,
        label_suffix: str = "",
    ) -> None:
        """Advance the bar by one step."""
        self._current += 1
        if path:
            self._path_counts[path] = self._path_counts.get(path, 0) + 1
        if fallback:
            self._fallback_count += 1
        self._render(label_suffix=label_suffix)

    def close(self, summary: bool = True) -> None:
        """Finish the bar. Prints a newline so subsequent log lines are clean."""
        self._current = self.total
        self._render(force=True)
        if self._is_tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if summary:
            self._print_summary()

    # ── Internal rendering ─────────────────────────────────────────────────────

    def _render(self, force: bool = False, label_suffix: str = "") -> None:
        now = time.monotonic()
        if not force and (now - self._last_render) < self._render_interval:
            return
        self._last_render = now

        n = self._current
        total = max(self.total, 1)
        pct = n / total
        filled = int(pct * _BAR_WIDTH)
        bar = _BAR_FILLED * filled + _BAR_EMPTY * (_BAR_WIDTH - filled)

        elapsed = now - self._start_time
        rate = n / elapsed if elapsed > 0 else 0.0
        eta_sec = (total - n) / rate if rate > 0 and n < total else 0.0
        eta_str = _format_duration(eta_sec) if eta_sec > 0 else "--:--"

        line = (
            f"\r{self.label}: [{bar}] {n}/{total} "
            f"({pct * 100:.0f}%) "
            f"| {rate:.1f} msg/s "
            f"| ETA {eta_str}"
        )
        if label_suffix:
            line += f" | {label_suffix}"

        if self._is_tty:
            # Pad to overwrite any previous longer line
            line = line.ljust(120)
            sys.stdout.write(line)
            sys.stdout.flush()
        else:
            # Non-TTY: only print at 25% milestones or when forced
            milestone = total // 4
            if force or (milestone > 0 and n % milestone == 0 and n > 0):
                sys.stdout.write(line.strip() + "\n")
                sys.stdout.flush()

    def _print_summary(self) -> None:
        elapsed = time.monotonic() - self._start_time
        lines = [
            "",
            f"  Processed : {self._current}/{self.total} messages in {_format_duration(elapsed)}",
        ]
        if self._path_counts:
            path_str = "  |  ".join(
                f"{k}: {v}" for k, v in sorted(self._path_counts.items(), key=lambda x: -x[1])
            )
            lines.append(f"  Paths     : {path_str}")
        if self._fallback_count:
            lines.append(f"  Fallbacks : {self._fallback_count}")
        for line in lines:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as MM:SS or HH:MM:SS."""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"
