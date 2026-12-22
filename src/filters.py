"""Adaptive smoothing filters for jitter-free, low-lag hand tracking.

The One Euro Filter (Casiez et al., 2012) is a low-pass filter whose cutoff
frequency grows with signal speed: steady hands get heavy smoothing while fast
strokes stay responsive with minimal lag. Parameters are tuned for ~15-30 FPS
webcam input (see README / tests for measured jitter and tracking error).
"""

from __future__ import annotations

import math
from typing import Sequence


class LowPassFilter:
    """Exponential smoothing with an adjustable alpha coefficient."""

    def __init__(self) -> None:
        self._value: float | None = None

    def __call__(self, value: float, alpha: float) -> float:
        if self._value is None:
            self._value = value
        else:
            self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self) -> None:
        self._value = None


class OneEuroFilter:
    """One Euro Filter for a single scalar signal."""

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 2.2,
        beta: float = 1.5,
        d_cutoff: float = 3.0,
    ) -> None:
        self.freq = max(freq, 1.0)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = LowPassFilter()
        self._dx_filter = LowPassFilter()
        self._last_time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: float, timestamp: float | None = None) -> float:
        if timestamp is None:
            dt = 1.0 / self.freq
        elif self._last_time is None:
            dt = 1.0 / self.freq
        else:
            dt = max(timestamp - self._last_time, 1.0 / (self.freq * 4.0))
        self._last_time = timestamp

        dx = 0.0 if self._dx_filter.value is None else (value - self._x_filter.value) / dt
        edx = self._dx_filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter(value, self._alpha(cutoff, dt))

    @property
    def value(self) -> float | None:
        return self._x_filter.value

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class LandmarkSmoother:
    """Filters all 21 landmarks, tolerating brief detection dropouts.

    Filter state is intentionally preserved across short gaps so a single
    missed MediaPipe frame never produces a raw, unfiltered cursor snap.
    Per-coordinate spike gating clamps impossible single-frame jumps while
    still allowing fast, continuous drawing strokes.
    """

    def __init__(
        self,
        num_landmarks: int = 21,
        freq: float = 30.0,
        min_cutoff: float = 2.2,
        beta: float = 1.5,
        d_cutoff: float = 3.0,
        grace_seconds: float = 0.45,
        max_speed: float = 3.0,
    ) -> None:
        self.freq = freq
        self.grace_seconds = grace_seconds
        self.max_speed = max_speed
        self._filters = [
            (OneEuroFilter(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff),
             OneEuroFilter(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff))
            for _ in range(num_landmarks)
        ]
        self._last_seen: float | None = None

    def __call__(self, landmarks: Sequence[tuple[float, float]] | None,
                 timestamp: float) -> list[tuple[float, float]]:
        if not landmarks:
            return []  # Keep state for the grace window.
        if len(landmarks) != len(self._filters):
            self.reset()
        elif self._last_seen is not None and timestamp - self._last_seen > self.grace_seconds:
            self.reset()

        dt = (timestamp - self._last_seen) if self._last_seen is not None else 1.0 / self.freq
        dt = max(dt, 1.0 / (self.freq * 4.0))
        self._last_seen = timestamp
        max_step = self.max_speed * dt

        result = []
        for (x, y), (fx, fy) in zip(landmarks, self._filters):
            prev_x, prev_y = fx.value, fy.value
            if prev_x is not None:
                x = min(max(x, prev_x - max_step), prev_x + max_step)
                y = min(max(y, prev_y - max_step), prev_y + max_step)
            result.append((fx(x, timestamp), fy(y, timestamp)))
        return result

    def reset(self) -> None:
        for fx, fy in self._filters:
            fx.reset()
            fy.reset()
        self._last_seen = None
