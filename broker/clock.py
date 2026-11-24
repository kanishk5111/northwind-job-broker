"""Simulated clock. Time is float seconds since the Unix epoch (UTC).

Nothing in the broker or the fake provider reads wall-clock time; everything
asks this object. That is what lets a week of trace replay in a few seconds and
makes every run reproducible.
"""

from __future__ import annotations


class SimClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def set(self, t: float) -> None:
        if t < self._now:
            raise ValueError(f"simulated time cannot go backwards ({t} < {self._now})")
        self._now = float(t)
