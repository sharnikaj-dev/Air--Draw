"""Drawing canvas with independent colour/alpha layers and undo/redo history.

The alpha layer makes the eraser genuinely transparent (revealing the webcam
feed) instead of painting a black line over it, and allows clean PNG exports
with either a white or a transparent background.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:
    from . import config
except ImportError:
    import config  # type: ignore[no-redef]

Point = tuple[int, int]


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)


class Canvas:
    """A two-layer (colour + alpha) canvas with bounded undo/redo history."""

    def __init__(self, width: int, height: int, max_history: int = config.Settings.max_history) -> None:
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)
        self.max_history = max(1, int(max_history))
        self.color = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.alpha = np.zeros((self.height, self.width), dtype=np.uint8)

        self._states: list[tuple[np.ndarray, np.ndarray]] = [(self.color.copy(), self.alpha.copy())]
        self._index = 0
        self._stroke_points: list[Point] = []
        self._stroke_modified = False
        self._bbox: tuple[int, int, int, int] | None = None
        self._bbox_dirty = True

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._states) - 1

    @property
    def is_empty(self) -> bool:
        return not np.any(self.alpha)

    def _commit(self) -> None:
        """Store the current state as a new history entry, dropping redo branches."""
        self._bbox_dirty = True
        self._states = self._states[: self._index + 1]
        self._states.append((self.color.copy(), self.alpha.copy()))
        if len(self._states) > self.max_history:
            excess = len(self._states) - self.max_history
            self._states = self._states[excess:]
        self._index = len(self._states) - 1

    def _restore(self, index: int) -> None:
        color, alpha = self._states[index]
        self.color = color.copy()
        self.alpha = alpha.copy()
        self._index = index
        self._stroke_points = []
        self._stroke_modified = False
        self._bbox_dirty = True

    def undo(self) -> bool:
        if not self.can_undo:
            return False
        self._restore(self._index - 1)
        return True

    def redo(self) -> bool:
        if not self.can_redo:
            return False
        self._restore(self._index + 1)
        return True

    def clear(self) -> bool:
        """Clear the canvas (undoable). Returns True if anything was cleared."""
        if self.is_empty:
            return False
        self.color[:] = 0
        self.alpha[:] = 0
        self._stroke_points = []
        self._bbox_dirty = True
        self._commit()
        return True

    def start_stroke(self) -> None:
        """Begin a new stroke; call end_stroke() when the gesture stops."""
        self._stroke_points = []
        self._stroke_modified = False

    def end_stroke(self) -> bool:
        """Finish the active stroke and save an undo snapshot if it changed anything."""
        self._stroke_points = []
        if self._stroke_modified:
            self._stroke_modified = False
            self._commit()
            return True
        return False

    def _paint_segment(self, start: Point, end: Point, color: tuple[int, int, int],
                       thickness: int, erase: bool) -> None:
        if erase:
            cv2.line(self.alpha, start, end, 0, thickness, cv2.LINE_AA)
            cv2.line(self.color, start, end, (0, 0, 0), thickness, cv2.LINE_AA)
        else:
            cv2.line(self.color, start, end, color, thickness, cv2.LINE_AA)
            cv2.line(self.alpha, start, end, 255, thickness, cv2.LINE_AA)

    def _paint_dot(self, point: Point, color: tuple[int, int, int],
                   thickness: int, erase: bool) -> None:
        radius = max(thickness // 2, 1)
        if erase:
            cv2.circle(self.alpha, point, radius, 0, -1, cv2.LINE_AA)
            cv2.circle(self.color, point, radius, (0, 0, 0), -1, cv2.LINE_AA)
        else:
            cv2.circle(self.color, point, radius, color, -1, cv2.LINE_AA)
            cv2.circle(self.alpha, point, radius, 255, -1, cv2.LINE_AA)

    def _quadratic_bezier(self, p0: Point, p1: Point, p2: Point,
                          color: tuple[int, int, int], thickness: int,
                          erase: bool, steps: int = 10) -> None:
        """Draw a smooth quadratic curve from p0 through control p1 to p2."""
        previous = p0
        for i in range(1, steps + 1):
            t = i / steps
            u = 1.0 - t
            x = int(u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0])
            y = int(u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1])
            current = (x, y)
            self._paint_segment(previous, current, color, thickness, erase)
            previous = current

    def add_point(self, point: Point, color: tuple[int, int, int],
                  thickness: int, erase: bool = False,
                  check_jump: bool = True) -> None:
        """Add a point to the current stroke using midpoint quadratic smoothing."""
        x, y = int(point[0]), int(point[1])
        if not (0 <= x < self.width and 0 <= y < self.height):
            return

        if check_jump and self._stroke_points:
            last = self._stroke_points[-1]
            if abs(x - last[0]) + abs(y - last[1]) > config.MAX_JUMP_PX:
                # Tracking glitch: break the stroke rather than drawing a long line.
                self._stroke_points = []
                return

        self._stroke_points.append((x, y))
        thickness = max(1, int(thickness))
        pts = self._stroke_points

        if len(pts) == 1:
            self._paint_dot(pts[0], color, thickness, erase)
        elif len(pts) == 2:
            self._paint_segment(pts[0], _midpoint(pts[0], pts[1]), color, thickness, erase)
        else:
            p0, p1, p2 = pts[-3], pts[-2], pts[-1]
            self._quadratic_bezier(_midpoint(p0, p1), p1, _midpoint(p1, p2),
                                   color, thickness, erase)
        self._stroke_modified = True
        self._bbox_dirty = True

    def _update_bbox(self) -> None:
        """Cache the bounding rectangle of non-transparent canvas pixels."""
        if not self._bbox_dirty:
            return
        ys, xs = np.nonzero(self.alpha)
        if len(xs) == 0:
            self._bbox = None
        else:
            pad = 2
            self._bbox = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                          min(self.width, int(xs.max()) + pad + 1),
                          min(self.height, int(ys.max()) + pad + 1))
        self._bbox_dirty = False

    def draw_line(self, points: Sequence[Point], color: tuple[int, int, int],
                  thickness: int, erase: bool = False) -> None:
        """Convenience helper for drawing a whole polyline (useful in tests/demos)."""
        self.start_stroke()
        for point in points:
            self.add_point(point, color, thickness, erase, check_jump=False)
        self.end_stroke()

    def composite(self, frame: np.ndarray) -> np.ndarray:
        """Alpha-blend the drawing layer over a webcam frame of the same size."""
        if self.alpha.shape[:2] != frame.shape[:2]:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

        self._update_bbox()
        if self._bbox is None:
            return frame

        # Only blend the region that actually contains ink (fast at 720p).
        x1, y1, x2, y2 = self._bbox
        roi = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = self._blend_over(roi,
                                               self.color[y1:y2, x1:x2],
                                               self.alpha[y1:y2, x1:x2])
        return frame

    @staticmethod
    def _blend_over(background: np.ndarray, color: np.ndarray,
                    alpha: np.ndarray) -> np.ndarray:
        """Fast 8-bit alpha blend (vectorised OpenCV)."""
        alpha3 = cv2.merge((alpha, alpha, alpha))
        inv_alpha3 = cv2.subtract(255, alpha3)
        background_part = cv2.multiply(background, inv_alpha3, scale=1.0 / 255.0)
        stroke_part = cv2.multiply(color, alpha3, scale=1.0 / 255.0)
        return cv2.add(background_part, stroke_part)

    def to_image(self, transparent: bool = False) -> np.ndarray:
        """Return the artwork as a BGR (white background) or BGRA (transparent) image."""
        if transparent:
            return cv2.merge((self.color, self.alpha))
        white = np.full_like(self.color, 255)
        return self._blend_over(white, self.color, self.alpha)

    def save(self, path: str | Path, transparent: bool = False) -> Path:
        """Write the artwork as a PNG file and return the resolved path."""
        target = Path(path)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        image = self.to_image(transparent=transparent)
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write PNG file: {target}")
        return target

    def resize(self, width: int, height: int) -> None:
        """Resize the canvas while keeping the current drawing."""
        width, height = max(1, int(width)), max(1, int(height))
        if (width, height) == (self.width, self.height):
            return
        interpolation = cv2.INTER_AREA if width < self.width else cv2.INTER_LINEAR
        self.color = cv2.resize(self.color, (width, height), interpolation=interpolation)
        self.alpha = cv2.resize(self.alpha, (width, height), interpolation=interpolation)
        self.width, self.height = width, height
        self._states = [(self.color.copy(), self.alpha.copy())]
        self._index = 0
        self._stroke_points = []
        self._stroke_modified = False
        self._bbox_dirty = True
