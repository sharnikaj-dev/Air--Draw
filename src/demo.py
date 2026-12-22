"""Camera-free demo utilities and synthetic hand landmark generation.

Used by ``--demo`` for presentations without a webcam and by the unit tests
to exercise gesture recognition deterministically.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from .hand_tracker import Gesture, GestureRecognizer, HandState

FingerFlags = dict[str, bool]
PathFn = Callable[[float], tuple[float, float]]


def make_hand_landmarks(fingers: FingerFlags,
                        center: tuple[float, float] = (0.5, 0.55),
                        scale: float = 0.32) -> list[tuple[float, float]]:
    """Create realistic normalised 21-point hand landmarks for given finger states.

    Geometry is chosen so HandTracker.fingers_extended() classifies every
    finger exactly as requested (scale- and rotation-invariant distance tests).
    """
    wrist = (0.0, 0.55)
    points: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    points[0] = wrist

    # Thumb: MCP, IP, DIP, TIP
    points[1] = (-0.30, 0.22)
    points[2] = (-0.40, 0.10)
    points[3] = (-0.46, 0.00)
    points[4] = (-0.54, -0.12) if fingers.get("thumb") else (-0.22, 0.28)

    columns = [(-0.18, 0.05, -0.18, -0.18, -0.18, -0.52),
               (-0.06, 0.02, -0.06, -0.22, -0.06, -0.58),
               (0.06, 0.04, 0.06, -0.20, 0.06, -0.54),
               (0.18, 0.10, 0.18, -0.14, 0.18, -0.44)]
    names = ("index", "middle", "ring", "pinky")
    for name, (mx, my, px, py, tx, ty) in zip(names, columns):
        base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}[name]
        tip = (tx, ty) if fingers.get(name) else (mx, 0.22)
        dip = ((px + tip[0]) * 0.55, (py + tip[1]) * 0.55)
        points[base] = (mx, my)
        points[base + 1] = (px, py)
        points[base + 2] = dip
        points[base + 3] = tip

    return [(center[0] + x * scale, center[1] + y * scale) for x, y in points]


def gesture_to_fingers(gesture: Gesture) -> FingerFlags:
    """Return the canonical finger pose for a gesture."""
    poses: dict[Gesture, FingerFlags] = {
        Gesture.FIST: {k: False for k in ("thumb", "index", "middle", "ring", "pinky")},
        Gesture.DRAW: {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
        Gesture.SELECT: {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        Gesture.ERASE: {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False},
        Gesture.UNDO: {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True},
        Gesture.REDO: {k: True for k in ("thumb", "index", "middle", "ring", "pinky")},
    }
    return poses.get(gesture, poses[Gesture.FIST]).copy()


@dataclass
class DemoStep:
    gesture: Gesture
    duration: float
    path: PathFn


class DemoTracker:
    """Produces synthetic HandState values following a scripted gesture timeline.

    Implements the same ``process(img, now)`` / ``close()`` interface as
    HandTracker so AirDrawApp can use it without any special-casing.
    """

    def __init__(self, steps: Sequence[DemoStep] | None = None,
                 debounce: float = 0.0) -> None:
        self.steps = list(steps) if steps else self.default_steps()
        self.recognizer = GestureRecognizer(debounce=debounce)
        self._start = time.perf_counter()
        self.results = None

    @staticmethod
    def default_steps() -> list[DemoStep]:
        """A ~19-second showcase: draw, pick colours, erase, undo/redo gestures."""
        def heart(t: float) -> tuple[float, float]:
            a = t * math.pi * 2
            return (0.5 + 0.018 * 16 * math.sin(a) ** 3,
                    0.48 - 0.016 * (13 * math.cos(a) - 5 * math.cos(2 * a)
                                    - 2 * math.cos(3 * a) - math.cos(4 * a)))

        def wave(t: float) -> tuple[float, float]:
            return (0.28 + 0.44 * t, 0.48 + 0.11 * math.sin(t * math.pi * 4))

        def to_color(x_norm: float):
            return lambda t: (x_norm, 0.055)

        return [
            DemoStep(Gesture.DRAW, 4.0, heart),
            DemoStep(Gesture.SELECT, 1.0, to_color(0.28)),   # hover Red swatch
            DemoStep(Gesture.SELECT, 1.0, lambda t: (0.35, 0.20)),
            DemoStep(Gesture.DRAW, 3.0, wave),
            DemoStep(Gesture.ERASE, 1.4, lambda t: (0.30 + 0.40 * t, 0.48)),
            DemoStep(Gesture.SELECT, 1.0, to_color(0.61)),   # hover UNDO button
            DemoStep(Gesture.SELECT, 1.0, lambda t: (0.40, 0.20)),
            DemoStep(Gesture.UNDO, 1.0, lambda t: (0.50, 0.50)),
            DemoStep(Gesture.REDO, 1.0, lambda t: (0.50, 0.50)),
            DemoStep(Gesture.FIST, 1.0, lambda t: (0.50, 0.50)),
        ]

    @property
    def total_duration(self) -> float:
        return sum(step.duration for step in self.steps)

    def process(self, img, now: float | None = None) -> HandState:
        if now is None:
            now = time.perf_counter()
        elapsed = max(0.0, now - self._start) % max(self.total_duration, 0.001)
        for step in self.steps:
            if elapsed < step.duration:
                gesture, progress = step.gesture, elapsed / max(step.duration, 1e-4)
                break
            elapsed -= step.duration
            progress = 1.0
        else:
            gesture, progress = Gesture.NO_HAND, 0.0

        gesture, _ = self.recognizer.stabilize(gesture, now)
        h, w = img.shape[:2]
        nx, ny = step.path(min(progress, 1.0)) if gesture != Gesture.NO_HAND else (0.5, 0.5)
        points = make_hand_landmarks(gesture_to_fingers(gesture), center=(nx, ny))
        pixel_points = [(int(px * w), int(py * h)) for px, py in points]
        return HandState(
            gesture=gesture,
            points=points,
            pixel_points=pixel_points,
            fingers=gesture_to_fingers(gesture),
            cursor=pixel_points[8],
            pinch=False,
            handedness="Right",
            confidence=0.99,
        )

    def close(self) -> None:
        pass
