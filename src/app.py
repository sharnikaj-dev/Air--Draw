"""Main application controller connecting camera, tracker, canvas and UI."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraManager
from .canvas import Canvas
from .hand_tracker import Gesture, HandState, HandTracker
from .ui import UIRenderer, UIState, rounded_rect

try:
    from . import config
except ImportError:
    import config  # type: ignore[no-redef]


class AirDrawApp:
    """Orchestrates the webcam loop, gesture actions, UI events and history."""

    def __init__(self, settings: config.Settings | None = None,
                 camera=None, tracker=None) -> None:
        self.settings = settings or config.Settings()
        self.camera = camera
        self.tracker = tracker
        self.canvas: Canvas | None = None
        self.ui: UIRenderer | None = None

        self.running = False
        self.color_index = int(self.settings.color_index)
        self.brush_size = int(self.settings.brush_size)
        self.eraser_size = int(self.settings.eraser_size)
        self.tool = "brush"          # "brush" | "eraser"
        self.transparent_png = bool(self.settings.transparent_png)
        self.show_help = bool(self.settings.show_help)
        self.show_landmarks = bool(self.settings.show_landmarks)

        self._toast_text = ""
        self._toast_until = 0.0
        self._hover_id: str | None = None
        self._mouse_hover_id: str | None = None
        self._hover_since = 0.0
        self._dwell_progress = 0.0
        self._dwell_suppressed_until = 0.0
        self._last_dwell_click = 0.0
        self._last_gesture = Gesture.NO_HAND
        self._last_action_time = 0.0
        self._drawing_active = False
        self._lost_stroke_frames = 0
        self._draw_frames = 0
        self._fps = float(self.settings.camera_fps)
        self._frame_count = 0

    # ------------------------------------------------------------------ setup

    def setup(self) -> None:
        if self.camera is None:
            self.camera = CameraManager(
                index=self.settings.camera_index,
                width=self.settings.frame_width,
                height=self.settings.frame_height,
                fps=self.settings.camera_fps,
            )
        self.camera.open()
        w, h = self.camera.frame_size
        self.canvas = Canvas(w, h, max_history=self.settings.max_history)
        self.ui = UIRenderer(w, h)

        if self.tracker is None:
            self.tracker = HandTracker(
                model_path=self.settings.model_path,
                max_hands=self.settings.max_hands,
                detection_con=self.settings.detection_con,
                presence_con=self.settings.presence_con,
                tracking_con=self.settings.tracking_con,
                smoothing=self.settings.smoothing,
            )

        if not self.settings.headless:
            cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(config.WINDOW_NAME, self._on_mouse)

        print(f"[Air Draw] Camera: {getattr(self.camera, 'backend_name', 'custom')} ({w}x{h})")
        print("[Air Draw] Hand gestures: 1=Draw  2=Select  3=Erase  4=Undo  5=Redo")
        print("[Air Draw] Keys: 1-8 colors, 0/E eraser, Z/Y undo/redo, C clear, S save, H help, Q quit")

    def shutdown(self) -> None:
        self.running = False
        if self.canvas is not None and self._drawing_active:
            self.canvas.end_stroke()
            self._drawing_active = False
        if self.tracker is not None and hasattr(self.tracker, "close"):
            self.tracker.close()
        if self.camera is not None:
            self.camera.release()
        if not self.settings.headless:
            cv2.destroyAllWindows()

    # ------------------------------------------------------------ UI feedback

    def show_toast(self, message: str, seconds: float = 2.6) -> None:
        self._toast_text = message
        self._toast_until = time.perf_counter() + seconds

    def _ui_state(self, gesture: Gesture, hand_detected: bool, now: float) -> UIState:
        return UIState(
            color_index=self.color_index,
            brush_size=self.brush_size,
            eraser_size=self.eraser_size,
            can_undo=bool(self.canvas and self.canvas.can_undo),
            can_redo=bool(self.canvas and self.canvas.can_redo),
            transparent_png=self.transparent_png,
            show_help=self.show_help,
            show_landmarks=self.show_landmarks,
            gesture=gesture,
            hand_detected=hand_detected,
            fps=self._fps,
            hover_id=self._hover_id or self._mouse_hover_id,
            dwell_progress=self._dwell_progress,
            toast=self._toast_text if now < self._toast_until else "",
            demo=self.settings.demo_mode,
            tool=self.tool,
        )

    # ------------------------------------------------------------ frame logic

    def process_frame(self, frame: np.ndarray, hand_state: HandState | None = None,
                      now: float | None = None) -> np.ndarray:
        """Process one BGR frame and return the annotated display frame."""
        if now is None:
            now = time.perf_counter()
        if self.canvas is None or self.ui is None:
            h, w = frame.shape[:2]
            self.canvas = Canvas(w, h, max_history=self.settings.max_history)
            self.ui = UIRenderer(w, h)
        if (self.canvas.width, self.canvas.height) != (frame.shape[1], frame.shape[0]):
            self.canvas.resize(frame.shape[1], frame.shape[0])
            self.ui = UIRenderer(frame.shape[1], frame.shape[0])

        if hand_state is None:
            hand_state = self.tracker.process(frame, now=now)
        gesture = hand_state.gesture
        cursor = hand_state.cursor
        lost = bool(getattr(hand_state, "lost", False))

        # Keep a live stroke alive through a brief misdetection instead of
        # breaking the line on every dropped MediaPipe frame.
        if lost and self._drawing_active and self._last_gesture in (Gesture.DRAW, Gesture.ERASE):
            self._lost_stroke_frames += 1
            if self._lost_stroke_frames <= config.GESTURE_DROP_FRAMES:
                gesture = self._last_gesture
            else:
                self._finish_stroke()
        else:
            self._lost_stroke_frames = 0

        # Detect gesture transitions and handle one-shot actions.
        if gesture != self._last_gesture:
            self._finish_stroke()
            self._draw_frames = 0
            self._hover_id = None
            self._dwell_progress = 0.0
            if gesture in (Gesture.UNDO, Gesture.REDO) and \
                    now - self._last_action_time >= config.GESTURE_COOLDOWN:
                self.undo() if gesture == Gesture.UNDO else self.redo()
                self._last_action_time = now
            self._last_gesture = gesture

        # Require a couple of stable DRAW frames before starting a new stroke
        # so transitional poses never leave stray marks (SELECT/ERASE stay safe).
        if gesture == Gesture.DRAW and not lost:
            self._draw_frames += 1
        elif gesture != Gesture.DRAW:
            self._draw_frames = 0
        can_draw = gesture == Gesture.DRAW and (self._drawing_active or self._draw_frames >= 2)
        can_erase = gesture == Gesture.ERASE

        margin = 6
        drawing_area = (self.ui.top_h - margin <= cursor[1]
                        < frame.shape[0] - self.ui.bottom_h + margin
                        if cursor else False)

        if cursor and drawing_area and (can_draw or can_erase):
            erase = can_erase or self.tool == "eraser"
            color = config.ERASER_COLOR if erase else config.PALETTE[self.color_index][1]
            thickness = self.eraser_size if erase else self.brush_size
            self._start_stroke()
            self.canvas.add_point(cursor, color, thickness, erase=erase)
        else:
            self._finish_stroke()

        if not lost:
            self._handle_hover(gesture, cursor, hand_state.pinch, now)
        else:
            self._hover_id = None
            self._dwell_progress = 0.0

        display = self.canvas.composite(frame)
        if self.show_landmarks and hand_state.pixel_points:
            for idx, (x, y) in enumerate(hand_state.pixel_points):
                cv2.circle(display, (x, y), 3, (0, 230, 120), cv2.FILLED, cv2.LINE_AA)
                if idx in (4, 8, 12, 16, 20):
                    cv2.circle(display, (x, y), 6, (255, 255, 255), 1, cv2.LINE_AA)

        state = self._ui_state(gesture, hand_state.detected or lost, now)
        self.ui.draw(display, state)
        self.ui.draw_cursor(display, state, cursor)
        return display

    def _start_stroke(self) -> None:
        if not self._drawing_active and self.canvas is not None:
            self.canvas.start_stroke()
            self._drawing_active = True

    def _finish_stroke(self) -> None:
        if self._drawing_active and self.canvas is not None:
            self.canvas.end_stroke()
            self._drawing_active = False

    def _handle_hover(self, gesture: Gesture, cursor: tuple[int, int] | None,
                      pinch: bool, now: float) -> None:
        if gesture != Gesture.SELECT or cursor is None or self.ui is None:
            self._hover_id = None
            self._dwell_progress = 0.0
            return

        element_id = self.ui.hit_test(*cursor)
        if element_id != self._hover_id:
            self._hover_id = element_id
            self._hover_since = now
            self._dwell_progress = 0.0
            return
        if not element_id:
            return

        elapsed = now - self._hover_since
        self._dwell_progress = max(0.0, min(elapsed / config.DWELL_SECONDS, 1.0))

        # Pinch clicks immediately; otherwise dwell for DWELL_SECONDS.
        ready = (pinch and elapsed >= 0.08) or elapsed >= config.DWELL_SECONDS
        if ready and now >= self._dwell_suppressed_until and \
                now - self._last_dwell_click >= 0.70:
            self.activate(element_id)
            self._last_dwell_click = now
            self._dwell_suppressed_until = now + 0.55
            self._hover_since = now + 1.0
            self._dwell_progress = 0.0

    # --------------------------------------------------------------- actions

    def activate(self, element_id: str) -> None:
        """Execute the action attached to a toolbar button or gesture hover."""
        if element_id == "help":
            self.toggle_help()
        elif element_id == "close_help":
            self.show_help = False
        elif self.show_help and element_id not in ("undo", "redo", "save"):
            # Help overlay is modal for mouse clicks; dismiss first.
            self.show_help = False
            return
        elif element_id.startswith("color:"):
            self.select_color(int(element_id.split(":")[1]))
        elif element_id == "eraser":
            self.select_eraser()
        elif element_id == "brush_minus":
            self.adjust_brush(-2)
        elif element_id == "brush_plus":
            self.adjust_brush(2)
        elif element_id == "eraser_minus":
            self.adjust_eraser(-5)
        elif element_id == "eraser_plus":
            self.adjust_eraser(5)
        elif element_id == "undo":
            self.undo()
        elif element_id == "redo":
            self.redo()
        elif element_id == "clear":
            self.clear()
        elif element_id == "save":
            self.save_artwork()
        elif element_id == "background":
            self.toggle_transparent()
        elif element_id == "quit":
            self.running = False

    def select_color(self, index: int) -> None:
        if 0 <= index < len(config.PALETTE):
            self.color_index = index
            self.tool = "brush"
            self.show_toast(f"Color: {config.PALETTE[index][0]}")

    def select_eraser(self) -> None:
        self.tool = "eraser"
        self.show_toast(f"Eraser selected ({self.eraser_size} px)")

    def adjust_brush(self, delta: int) -> None:
        self.brush_size = max(config.BRUSH_MIN,
                              min(config.BRUSH_MAX, self.brush_size + delta))
        self.tool = "brush"

    def adjust_eraser(self, delta: int) -> None:
        self.eraser_size = max(config.ERASER_MIN,
                               min(config.ERASER_MAX, self.eraser_size + delta))
        self.tool = "eraser"

    def undo(self) -> bool:
        self._finish_stroke()
        ok = bool(self.canvas and self.canvas.undo())
        if ok:
            self.show_toast("Undo")
        return ok

    def redo(self) -> bool:
        self._finish_stroke()
        ok = bool(self.canvas and self.canvas.redo())
        if ok:
            self.show_toast("Redo")
        return ok

    def clear(self) -> bool:
        self._finish_stroke()
        ok = bool(self.canvas and self.canvas.clear())
        if ok:
            self.show_toast("Canvas cleared (press Z to undo)")
        return ok

    def toggle_help(self) -> None:
        self.show_help = not self.show_help

    def toggle_landmarks(self) -> None:
        self.show_landmarks = not self.show_landmarks
        self.show_toast("Landmarks ON" if self.show_landmarks else "Landmarks OFF")

    def toggle_transparent(self) -> None:
        self.transparent_png = not self.transparent_png
        self.show_toast("PNG background: transparent" if self.transparent_png
                        else "PNG background: white")

    def save_artwork(self, path: str | Path | None = None) -> bool:
        """Save the current drawing as PNG via a file dialog or auto directory."""
        if self.canvas is None:
            return False
        self._finish_stroke()
        try:
            if path is None:
                if self.settings.use_save_dialog and not self.settings.headless:
                    path = self._ask_save_path()
                    if path is None:
                        return False  # User cancelled
                else:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = Path(self.settings.save_dir) / f"air_draw_{stamp}.png"
            saved = self.canvas.save(path, transparent=self.transparent_png)
            self.show_toast(f"Saved: {saved.name}")
            print(f"[Air Draw] Saved artwork to {saved}")
            return True
        except Exception as exc:
            self.show_toast(f"Save failed: {exc}", seconds=4.0)
            print(f"[Air Draw] Save failed: {exc}")
            return False

    @staticmethod
    def _ask_save_path() -> Path | None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except (ImportError, RuntimeError):
            print("[Air Draw] tkinter unavailable; using automatic save folder.")
            return None

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        default = datetime.now().strftime("air_draw_%Y%m%d_%H%M%S.png")
        try:
            chosen = filedialog.asksaveasfilename(
                title="Save Air Draw Artwork",
                initialfile=default,
                defaultextension=".png",
                filetypes=[("PNG images", "*.png"), ("All files", "*.*")],
            )
        finally:
            root.destroy()
        return Path(chosen) if chosen else None

    # ----------------------------------------------------------- input events

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if self.ui is None:
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self._mouse_hover_id = self.ui.hit_test(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.show_help:
                self.show_help = False
                return
            element_id = self.ui.hit_test(x, y)
            if element_id:
                self.activate(element_id)

    def _on_key(self, key: int) -> None:
        if key in (27, ord('q')):
            self.running = False
        elif key == ord('c'):
            self.clear()
        elif key == ord('z'):
            self.undo()
        elif key == ord('y'):
            self.redo()
        elif key == ord('s'):
            self.save_artwork()
        elif key == ord('h'):
            self.toggle_help()
        elif key == ord('l'):
            self.toggle_landmarks()
        elif key == ord('t'):
            self.toggle_transparent()
        elif key == ord('e') or key == ord('0'):
            self.select_eraser()
        elif ord('1') <= key <= ord('8'):
            self.select_color(key - ord('1'))
        elif key in (ord('+'), ord('=')):
            self.adjust_brush(2)
        elif key in (ord('-'), ord('_')):
            self.adjust_brush(-2)
        elif key == ord(']'):
            self.adjust_eraser(5)
        elif key == ord('['):
            self.adjust_eraser(-5)

    # ------------------------------------------------------------- main loop

    def run(self) -> None:
        self.setup()
        self.running = True
        frame_start = time.perf_counter()
        try:
            while self.running:
                now = time.perf_counter()
                dt = max(now - frame_start, 1e-4)
                frame_start = now
                instantaneous_fps = 1.0 / dt
                self._fps = (self._fps * config.FPS_SMOOTHING
                             + instantaneous_fps * (1.0 - config.FPS_SMOOTHING))

                ok, frame = self.camera.read()
                if not ok or frame is None:
                    self._show_camera_error("Unable to read from the webcam. Retrying...")
                    if not self.settings.headless:
                        if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                            break
                    self._frame_count += 1
                    if self.settings.max_frames and self._frame_count >= self.settings.max_frames:
                        break
                    continue

                if self.settings.mirror and not self.settings.demo_mode:
                    frame = cv2.flip(frame, 1)

                display = self.process_frame(frame, now=now)
                if not self.settings.headless:
                    cv2.imshow(config.WINDOW_NAME, display)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255:
                        self._on_key(key)

                self._frame_count += 1
                if self.settings.max_frames and self._frame_count >= self.settings.max_frames:
                    break
        except KeyboardInterrupt:
            print("\n[Air Draw] Interrupted by user.")
        finally:
            if self.settings.output_path and self.canvas is not None:
                try:
                    saved = self.canvas.save(self.settings.output_path,
                                             transparent=self.transparent_png)
                    print(f"[Air Draw] Final artwork saved to {saved}")
                except OSError as exc:
                    print(f"[Air Draw] Could not save final artwork: {exc}")
            self.shutdown()

    def _show_camera_error(self, message: str) -> None:
        print(f"[Air Draw] {message}")
        if self.settings.headless:
            return
        w = self.settings.frame_width
        h = self.settings.frame_height
        panel = np.zeros((h, w, 3), dtype=np.uint8)
        rounded_rect(panel, (w // 2 - 280, h // 2 - 60, w // 2 + 280, h // 2 + 60),
                     (30, 25, 20), 14, (90, 90, 230), 2)
        cv2.putText(panel, "CAMERA ERROR", (w // 2 - 120, h // 2 - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 230), 2, cv2.LINE_AA)
        cv2.putText(panel, message, (w // 2 - 235, h // 2 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow(config.WINDOW_NAME, panel)
