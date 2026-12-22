"""Hand tracking, landmark smoothing and gesture recognition.

Uses the MediaPipe Tasks HandLandmarker (VIDEO mode) with:
  - One Euro filtering of all 21 landmarks plus a dedicated low-lag fingertip
    filter for accurate cursor placement;
  - joint-angle + phalanx-ratio finger classification with hysteresis;
  - frame-validated, thumb-agnostic gesture recognition;
  - short-dropout bridging and spatial continuity gating to prevent jumps and
    interrupted strokes.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

from .filters import LandmarkSmoother, OneEuroFilter

try:  # Support both `python -m src.main` and `python src/main.py`
    from . import config
except ImportError:
    import config  # type: ignore[no-redef]


class Gesture(Enum):
    """Recognised hand gestures."""

    NO_HAND = "NO_HAND"
    FIST = "FIST"
    DRAW = "DRAW"
    SELECT = "SELECT"
    ERASE = "ERASE"
    UNDO = "UNDO"
    REDO = "REDO"


@dataclass
class HandState:
    """Everything the application needs to know about the tracked hand."""

    gesture: Gesture
    points: list[tuple[float, float]] = field(default_factory=list)   # Normalised, smoothed
    pixel_points: list[tuple[int, int]] = field(default_factory=list) # Image coordinates
    fingers: dict[str, bool] = field(default_factory=dict)
    cursor: tuple[int, int] | None = None
    pinch: bool = False
    handedness: str = "Unknown"
    confidence: float = 0.0
    lost: bool = False       # True when cursor is bridged during a brief misdetection

    @property
    def detected(self) -> bool:
        return self.gesture != Gesture.NO_HAND and len(self.pixel_points) >= 21


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class GestureRecognizer:
    """Maps finger patterns to gestures using frame-based validation.

    A new gesture must be seen on consecutive frames before it replaces the
    confirmed one. Losing an active drawing/erasing gesture requires a longer
    streak of missing/neutral frames, so brief misdetections do not break a
    stroke while deliberate switches (e.g. to SELECT or ERASE) stay prompt.
    """

    def __init__(self, debounce: float = config.GESTURE_DEBOUNCE,
                 confirm_frames: int = config.GESTURE_CONFIRM_FRAMES,
                 drop_frames: int = config.GESTURE_DROP_FRAMES) -> None:
        self.debounce = debounce
        self.confirm_frames = max(1, confirm_frames)
        self.drop_frames = max(self.confirm_frames, drop_frames)
        self._candidate = Gesture.NO_HAND
        self._streak = 0
        self._candidate_since = 0.0
        self._confirmed = Gesture.NO_HAND

    @staticmethod
    def classify(fingers: dict[str, bool]) -> Gesture:
        """Classify from the four non-thumb fingers; thumb is ignored for 1-3 fingers.

        A tucked or slightly raised thumb while pointing must never prevent
        DRAW, SELECT or ERASE. Ambiguous finger combinations map to FIST so
        they cannot trigger accidental drawing.
        """
        index = fingers.get("index", False)
        middle = fingers.get("middle", False)
        ring = fingers.get("ring", False)
        pinky = fingers.get("pinky", False)
        thumb = fingers.get("thumb", False)
        count = sum((index, middle, ring, pinky))

        if count == 0:
            return Gesture.FIST
        if index and not (middle or ring or pinky):
            return Gesture.DRAW
        if index and middle and not (ring or pinky):
            return Gesture.SELECT
        if index and middle and ring and not pinky:
            return Gesture.ERASE
        if index and middle and ring and pinky and not thumb:
            return Gesture.UNDO
        if index and middle and ring and pinky and thumb:
            return Gesture.REDO
        return Gesture.FIST  # Ambiguous transitional pose -> neutral

    def stabilize(self, gesture: Gesture, now: float) -> tuple[Gesture, bool]:
        """Return (confirmed gesture, True when the confirmed gesture changed)."""
        if gesture == self._candidate:
            self._streak += 1
        else:
            self._candidate = gesture
            self._streak = 1
            self._candidate_since = now

        leaving_active = self._confirmed in (Gesture.DRAW, Gesture.ERASE) \
            and gesture in (Gesture.NO_HAND, Gesture.FIST)
        required = self.drop_frames if leaving_active else self.confirm_frames

        if self._streak >= required and now - self._candidate_since >= self.debounce:
            changed = self._candidate != self._confirmed
            self._confirmed = self._candidate
            return self._confirmed, changed
        return self._confirmed, False

    def reset(self) -> None:
        self._candidate = Gesture.NO_HAND
        self._confirmed = Gesture.NO_HAND
        self._streak = 0
        self._candidate_since = 0.0


class HandTracker:
    """MediaPipe HandLandmarker wrapper with smoothing and gesture recognition.

    Keeps the original ``find_hands`` / ``get_position`` / ``fingers_up`` API
    for backwards compatibility while providing ``process`` for full state.
    """

    # (name, MCP, PIP, TIP) for the four non-thumb fingers
    _FINGERS = (("index", 5, 6, 8), ("middle", 9, 10, 12),
                ("ring", 13, 14, 16), ("pinky", 17, 18, 20))

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        max_hands: int = 1,
        detection_con: float = 0.5,
        presence_con: float = 0.4,
        tracking_con: float = 0.5,
        smoothing: bool = True,
        debounce: float = config.GESTURE_DEBOUNCE,
    ) -> None:
        resolved = self._resolve_model_path(model_path)
        self.model_path = str(resolved)
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.presence_con = presence_con
        self.tracking_con = tracking_con
        self.smoothing = smoothing
        self.results = None
        self._last_timestamp_ms = 0
        self._smoother = LandmarkSmoother() if smoothing else None
        # Dedicated fingertip filter: slightly more responsive than the skeleton.
        self._tip_filters: tuple[OneEuroFilter, OneEuroFilter] | None = (
            (OneEuroFilter(min_cutoff=2.5, beta=2.0, d_cutoff=3.0),
             OneEuroFilter(min_cutoff=2.5, beta=2.0, d_cutoff=3.0))
            if smoothing else None
        )
        self.recognizer = GestureRecognizer(debounce=debounce)

        self._last_tip_time: float | None = None
        self._last_raw_wrist: tuple[float, float] | None = None
        self._last_points: list[tuple[float, float]] = []
        self._last_pixel_points: list[tuple[int, int]] = []
        self._last_cursor: tuple[int, int] | None = None
        self._last_tip_px: tuple[int, int] | None = None
        self._last_cursor_time = 0.0
        self._cursor_vx = 0.0
        self._cursor_vy = 0.0
        self._prev_fingers: dict[str, bool] = {}
        self._missed_frames = 0
        self._suspicious_frames = 0
        self._frame_size: tuple[int, int] | None = None

        options = mp_tasks_vision.HandLandmarkerOptions(
            base_options=mp_tasks_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=presence_con,
            min_tracking_confidence=tracking_con,
        )
        self.detector = mp_tasks_vision.HandLandmarker.create_from_options(options)

    @staticmethod
    def _resolve_model_path(model_path: str) -> Path:
        candidates = [
            Path(model_path),
            Path(__file__).resolve().parent.parent / model_path,
            Path.cwd() / model_path,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"MediaPipe hand model '{model_path}' was not found.\n"
            "Download hand_landmarker.task from "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task "
            "and place it in the project root, or pass --model PATH."
        )

    def _next_timestamp_ms(self) -> int:
        """MediaPipe VIDEO mode requires strictly increasing timestamps."""
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def find_hands(self, img: np.ndarray, draw: bool = True) -> np.ndarray:
        """Detect hands in a BGR frame; optionally overlay raw landmarks."""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.results = self.detector.detect_for_video(mp_image, self._next_timestamp_ms())

        if draw and self.results.hand_landmarks:
            h, w = img.shape[:2]
            for landmarks in self.results.hand_landmarks:
                for lm in landmarks:
                    cx, cy = int(round(lm.x * (w - 1))), int(round(lm.y * (h - 1)))
                    cv2.circle(img, (cx, cy), 3, (0, 255, 120), cv2.FILLED)
        return img

    def get_position(self, img: np.ndarray) -> list[list[int]]:
        """Return [[id, x, y], ...] for the first detected hand (smoothed)."""
        points = self._smoothed_points()
        h, w = img.shape[:2]
        return [[idx, self._map_x(px, w), self._map_y(py, h)]
                for idx, (px, py) in enumerate(points)]

    def _smoothed_points(self) -> list[tuple[float, float]]:
        if not self.results or not self.results.hand_landmarks:
            return []
        raw = [(lm.x, lm.y) for lm in self.results.hand_landmarks[0]]
        if self._smoother is None:
            return raw
        return self._smoother(raw, time.perf_counter())

    @staticmethod
    def _map_x(x: float, width: int) -> int:
        return max(0, min(width - 1, int(round(x * (width - 1)))))

    @staticmethod
    def _map_y(y: float, height: int) -> int:
        return max(0, min(height - 1, int(round(y * (height - 1)))))

    @staticmethod
    def fingers_extended(
        points: Sequence[Sequence[float]],
        previous: dict[str, bool] | None = None,
    ) -> dict[str, bool]:
        """Detect extended fingers using PIP joint angle and phalanx length ratio.

        Unlike tip-to-wrist distance, the ratio ``|tip - MCP| / |PIP - MCP|``
        and the straightness of the PIP joint are invariant to hand rotation,
        distance and foreshortening (i.e. pointing toward the camera). Hysteresis
        prevents flicker at the threshold.
        """
        empty = {name: False for name in ("thumb", "index", "middle", "ring", "pinky")}
        if len(points) < 21:
            return empty

        fingers: dict[str, bool] = {}
        for name, mcp_id, pip_id, tip_id in HandTracker._FINGERS:
            mcp, pip, tip = points[mcp_id], points[pip_id], points[tip_id]
            ratio = _distance(tip, mcp) / max(_distance(pip, mcp), 1e-6)
            v1 = (mcp[0] - pip[0], mcp[1] - pip[1])
            v2 = (tip[0] - pip[0], tip[1] - pip[1])
            denom = math.hypot(*v1) * math.hypot(*v2)
            cos_angle = (v1[0] * v2[0] + v1[1] * v2[1]) / denom if denom > 1e-9 else -1.0

            was_extended = bool(previous and previous.get(name, False))
            if was_extended:
                fingers[name] = ratio > 1.35 and cos_angle < -0.05
            else:
                fingers[name] = ratio > 1.55 and cos_angle < -0.20

        thumb_ratio = _distance(points[4], points[17]) / max(_distance(points[3], points[17]), 1e-6)
        thumb_was_extended = bool(previous and previous.get("thumb", False))
        fingers["thumb"] = thumb_ratio > (1.04 if thumb_was_extended else 1.12)
        return fingers

    @staticmethod
    def fingers_up(lm_list: Sequence[Sequence[int]]) -> list[bool]:
        """Backwards-compatible [index_up, middle_up] check on [id, x, y] data."""
        if len(lm_list) < 21:
            return [False, False]
        points = [(item[1], item[2]) for item in lm_list]
        fingers = HandTracker.fingers_extended(points)
        return [fingers["index"], fingers["middle"]]

    def _reset_tracking(self) -> None:
        if self._smoother:
            self._smoother.reset()
        if self._tip_filters:
            for filt in self._tip_filters:
                filt.reset()
        self.recognizer.reset()
        self._prev_fingers = {}
        self._last_cursor = None
        self._last_tip_px = None
        self._last_cursor_time = 0.0
        self._cursor_vx = self._cursor_vy = 0.0
        self._last_raw_wrist = None
        self._last_tip_time = None
        self._last_points = []
        self._last_pixel_points = []
        self._missed_frames = 0
        self._suspicious_frames = 0

    def _extrapolated_cursor(self, now: float) -> tuple[int, int] | None:
        """Short dead-reckoning of the fingertip during a brief misdetection."""
        if self._last_cursor is None:
            return None
        dt = min(max(now - self._last_cursor_time, 0.0), 0.08)
        dx, dy = self._cursor_vx * dt, self._cursor_vy * dt
        distance = math.hypot(dx, dy)
        if distance > config.BRIDGE_MAX_PX:
            scale = config.BRIDGE_MAX_PX / distance
            dx, dy = dx * scale, dy * scale
        w, h = self._frame_size if self._frame_size else (640, 480)
        px = max(0, min(w - 1, int(round(self._last_cursor[0] + dx))))
        py = max(0, min(h - 1, int(round(self._last_cursor[1] + dy))))
        return (px, py)

    def _held_state(self, now: float, lost: bool) -> HandState:
        """Return a state with the confirmed gesture and a bridged cursor."""
        gesture, _ = self.recognizer.stabilize(Gesture.NO_HAND, now)
        return HandState(
            gesture=gesture,
            points=list(self._last_points),
            pixel_points=list(self._last_pixel_points),
            fingers=dict(self._prev_fingers),
            cursor=self._extrapolated_cursor(now),
            lost=lost,
        )

    def process(self, img: np.ndarray, now: float | None = None) -> HandState:
        """Run detection + smoothing and return a complete HandState."""
        if now is None:
            now = time.perf_counter()
        self.find_hands(img, draw=False)
        h, w = img.shape[:2]
        self._frame_size = (w, h)

        if not self.results or not self.results.hand_landmarks:
            self._missed_frames += 1
            if self._smoother:
                self._smoother(None, now)  # Preserve filter state for the grace window.
            if self._missed_frames > config.TRACKING_GRACE_FRAMES:
                self._reset_tracking()
                return HandState(gesture=Gesture.NO_HAND)
            return self._held_state(now, lost=True)

        raw = [(lm.x, lm.y) for lm in self.results.hand_landmarks[0]]
        if len(raw) < 21:
            return self._held_state(now, lost=True)

        # Reject a sudden palm/hand swap; re-acquire only if it persists.
        if self._last_raw_wrist is not None:
            wrist_jump = _distance(raw[0], self._last_raw_wrist)
            if wrist_jump > config.MAX_TELEPORT_RATIO and self._suspicious_frames < 2:
                self._suspicious_frames += 1
                self._missed_frames += 1
                if self._missed_frames > config.TRACKING_GRACE_FRAMES:
                    self._reset_tracking()
                return self._held_state(now, lost=True)
        self._suspicious_frames = 0
        self._missed_frames = 0
        self._last_raw_wrist = raw[0]

        points = self._smoother(raw, now) if self._smoother else list(raw)
        fingers = self.fingers_extended(points, previous=self._prev_fingers)
        self._prev_fingers = fingers
        gesture, _ = self.recognizer.stabilize(GestureRecognizer.classify(fingers), now)

        # Dedicated fingertip filter on raw landmark 8: accurate, low-lag,
        # with a generous velocity gate so fast strokes are never clipped.
        if self._tip_filters is not None:
            fx, fy = self._tip_filters
            tip_x, tip_y = raw[8]
            if fx.value is not None and fy.value is not None:
                dt = max(now - (self._last_tip_time or now - 1.0 / self.recognizer.confirm_frames),
                         1.0 / 120.0)
                max_step = 3.5 * dt
                tip_x = min(max(tip_x, fx.value - max_step), fx.value + max_step)
                tip_y = min(max(tip_y, fy.value - max_step), fy.value + max_step)
            tip_x, tip_y = fx(tip_x, now), fy(tip_y, now)
            self._last_tip_time = now
        else:
            tip_x, tip_y = points[8]
        points[8] = (tip_x, tip_y)

        pixel_points = [(self._map_x(px, w), self._map_y(py, h)) for px, py in points]
        tip_pixel = (self._map_x(tip_x, w), self._map_y(tip_y, h))
        pixel_points[8] = tip_pixel

        # Velocity of the smoothed fingertip, used for lag compensation and
        # short-dropout extrapolation.
        frame_dt = max(now - self._last_cursor_time, 1.0 / 120.0) if self._last_cursor_time else 1.0 / 20.0
        frame_dt = max(frame_dt, 1.0 / 120.0)
        if self._last_tip_px is not None:
            vx = (tip_pixel[0] - self._last_tip_px[0]) / frame_dt
            vy = (tip_pixel[1] - self._last_tip_px[1]) / frame_dt
            if math.hypot(vx, vy) < 3000:
                self._cursor_vx = 0.6 * self._cursor_vx + 0.4 * vx
                self._cursor_vy = 0.6 * self._cursor_vy + 0.4 * vy
        self._last_tip_px = tip_pixel

        # A 0.6-frame velocity lead cancels most filter lag without boosting jitter.
        lead = 0.6 * min(frame_dt, 0.08)
        tip_pixel = (max(0, min(w - 1, int(round(tip_pixel[0] + self._cursor_vx * lead)))),
                     max(0, min(h - 1, int(round(tip_pixel[1] + self._cursor_vy * lead)))))
        pixel_points[8] = tip_pixel
        self._last_cursor = tip_pixel
        self._last_cursor_time = now
        self._last_points = points
        self._last_pixel_points = pixel_points

        palm = max(_distance(points[0], points[9]), 1e-4)
        pinch = _distance(points[4], points[8]) / palm < 0.30

        handedness = "Unknown"
        confidence = 0.0
        if self.results and self.results.handedness and self.results.handedness[0]:
            handedness = self.results.handedness[0][0].category_name
            confidence = float(self.results.handedness[0][0].score)

        return HandState(
            gesture=gesture,
            points=points,
            pixel_points=pixel_points,
            fingers=fingers,
            cursor=tip_pixel,
            pinch=pinch,
            handedness=handedness,
            confidence=confidence,
        )

    def close(self) -> None:
        self.detector.close()
