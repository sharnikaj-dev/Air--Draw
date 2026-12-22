"""Unit and integration tests for Air Draw.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config
from src.app import AirDrawApp
from src.canvas import Canvas
from src.demo import DemoTracker, gesture_to_fingers, make_hand_landmarks
from src.filters import LandmarkSmoother, OneEuroFilter
from src.hand_tracker import Gesture, GestureRecognizer, HandState, HandTracker
from src.ui import UIRenderer, UIState

W, H = 640, 480


def sample_frame() -> np.ndarray:
    return np.full((H, W, 3), 100, dtype=np.uint8)


def hand_state(gesture: Gesture, cursor: tuple[int, int], pinch: bool = False) -> HandState:
    """Build a HandState with index fingertip at `cursor`."""
    nx, ny = cursor[0] / W, cursor[1] / H
    points = make_hand_landmarks(gesture_to_fingers(gesture), center=(nx, ny), scale=0.001)
    pixels = [(int(x * W), int(y * H)) for x, y in points]
    return HandState(
        gesture=gesture,
        points=points,
        pixel_points=pixels,
        fingers=gesture_to_fingers(gesture),
        cursor=cursor,
        pinch=pinch,
    )


class FakeCamera:
    def __init__(self, width: int = W, height: int = H, failures: int = 0) -> None:
        self.width, self.height = width, height
        self.backend_name = "FakeCamera"
        self.reads = 0
        self.failures = failures

    @property
    def is_opened(self) -> bool:
        return True

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.width, self.height

    def open(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.reads += 1
        if self.reads <= self.failures:
            return False, None
        return True, sample_frame()

    def release(self) -> None:
        pass


class FakeTracker:
    def __init__(self, states: list[HandState] | None = None) -> None:
        self.states = list(states or [])
        self.calls = 0

    def process(self, img, now=None) -> HandState:
        idx = min(self.calls, len(self.states) - 1)
        self.calls += 1
        return self.states[idx] if self.states else HandState(gesture=Gesture.NO_HAND)

    def close(self) -> None:
        pass


def make_app(tracker=None, camera=None, settings=None) -> AirDrawApp:
    settings = settings or config.Settings(headless=True, show_help=False,
                                           use_save_dialog=False)
    app = AirDrawApp(settings, camera=camera or FakeCamera(), tracker=tracker or FakeTracker())
    app.setup()
    return app


class TestFilters(unittest.TestCase):
    def test_one_euro_stabilises_noisy_constant_signal(self) -> None:
        filt = OneEuroFilter(freq=30.0, min_cutoff=1.0, beta=0.02)
        values = []
        for i in range(60):
            noisy = 0.5 + (0.02 if i % 2 else -0.02)
            values.append(filt(noisy, i / 30.0))
        # Filtered output stays much closer to 0.5 than the raw jitter.
        self.assertLess(np.std(values[20:]), 0.005)
        self.assertGreater(np.std([0.5 + (0.02 if i % 2 else -0.02) for i in range(40, 60)]), 0.015)

    def test_one_euro_tracks_fast_motion(self) -> None:
        filt = OneEuroFilter(freq=30.0, min_cutoff=1.2, beta=0.05)
        for i in range(10):
            filt(0.1, i / 30.0)
        for i in range(10, 14):
            result = filt(0.9, i / 30.0)
        self.assertGreater(result, 0.6)

    def test_landmark_smoother_reset_on_reacquire(self) -> None:
        smoother = LandmarkSmoother()
        points = [(i / 100, i / 100) for i in range(21)]
        first = smoother(points, 1.0)
        self.assertEqual(first, points)
        smoother(points, 1.03)
        smoother.reset()
        fresh = smoother([(0.9, 0.9)] * 21, 1.06)
        self.assertEqual(fresh, [(0.9, 0.9)] * 21)


class TestGestureRecognition(unittest.TestCase):
    def test_all_gestures_classified_from_synthetic_landmarks(self) -> None:
        for gesture in (Gesture.FIST, Gesture.DRAW, Gesture.SELECT,
                        Gesture.ERASE, Gesture.UNDO, Gesture.REDO):
            with self.subTest(gesture=gesture):
                points = make_hand_landmarks(gesture_to_fingers(gesture))
                fingers = HandTracker.fingers_extended(points)
                self.assertEqual(fingers, gesture_to_fingers(gesture))
                self.assertEqual(GestureRecognizer.classify(fingers), gesture)

    def test_classify_unknown_pose_is_neutral(self) -> None:
        self.assertEqual(GestureRecognizer.classify(
            {"thumb": True, "index": False, "middle": True,
             "ring": False, "pinky": False}), Gesture.FIST)

    def test_debounce_prevents_flicker(self) -> None:
        rec = GestureRecognizer(debounce=0.06, confirm_frames=3)
        for t in (1.00, 1.04):
            g, changed = rec.stabilize(Gesture.DRAW, t)
            self.assertEqual(g, Gesture.NO_HAND)
            self.assertFalse(changed)
        g, changed = rec.stabilize(Gesture.DRAW, 1.08)
        self.assertEqual(g, Gesture.DRAW)
        self.assertTrue(changed)
        # One or two stray frames must not change the confirmed gesture.
        g, changed = rec.stabilize(Gesture.SELECT, 1.12)
        self.assertEqual(g, Gesture.DRAW)
        self.assertFalse(changed)
        g, changed = rec.stabilize(Gesture.DRAW, 1.16)
        self.assertEqual(g, Gesture.DRAW)
        self.assertFalse(changed)
        # Three consecutive SELECT frames switch cleanly.
        for t in (1.20, 1.24):
            g, changed = rec.stabilize(Gesture.SELECT, t)
            self.assertEqual(g, Gesture.DRAW)
        g, changed = rec.stabilize(Gesture.SELECT, 1.28)
        self.assertEqual(g, Gesture.SELECT)
        self.assertTrue(changed)

    def test_drop_requires_more_frames_for_active_draw(self) -> None:
        rec = GestureRecognizer(debounce=0.0, confirm_frames=3, drop_frames=5)
        for _ in range(3):
            rec.stabilize(Gesture.DRAW, 1.0)
        for _ in range(4):
            g, _ = rec.stabilize(Gesture.NO_HAND, 1.1)
            self.assertEqual(g, Gesture.DRAW)
        g, changed = rec.stabilize(Gesture.NO_HAND, 1.2)
        self.assertEqual(g, Gesture.NO_HAND)
        self.assertTrue(changed)

    def test_legacy_fingers_up_accepts_pixel_landmarks(self) -> None:
        points = make_hand_landmarks(gesture_to_fingers(Gesture.SELECT),
                                     center=(0.5, 0.5), scale=0.3)
        lm_list = [[i, int(x * W), int(y * H)] for i, (x, y) in enumerate(points)]
        self.assertEqual(HandTracker.fingers_up(lm_list), [True, True])

    def test_missing_model_raises_helpful_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            HandTracker(model_path="does_not_exist.task")

    def test_real_mediapipe_detector_legacy_api(self) -> None:
        tracker = HandTracker(model_path=str(ROOT / "hand_landmarker.task"))
        try:
            frame = sample_frame()
            out = tracker.find_hands(frame, draw=True)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(tracker.get_position(frame), [])
            self.assertEqual(tracker.fingers_up([]), [False, False])
            state = tracker.process(frame)
            self.assertEqual(state.gesture, Gesture.NO_HAND)
            self.assertFalse(state.detected)
        finally:
            tracker.close()


class TestCanvas(unittest.TestCase):
    def test_draw_erase_and_undo_redo(self) -> None:
        canvas = Canvas(W, H)
        canvas.draw_line([(50, 100), (100, 150), (150, 100)], (0, 0, 255), 10)
        self.assertFalse(canvas.is_empty)
        self.assertTrue(canvas.can_undo)
        self.assertFalse(canvas.can_redo)
        drawn = canvas.to_image().copy()
        ink_before = int(np.count_nonzero(canvas.alpha))

        # Erase part of the stroke and verify alpha returns to zero there.
        canvas.draw_line([(90, 137), (110, 137)], (0, 0, 0), 25, erase=True)
        ink_after_erase = int(np.count_nonzero(canvas.alpha))
        self.assertLess(ink_after_erase, ink_before)
        self.assertEqual(canvas.alpha[137, 100], 0)

        self.assertTrue(canvas.undo())
        self.assertEqual(int(np.count_nonzero(canvas.alpha)), ink_before)
        np.testing.assert_array_equal(canvas.to_image(), drawn)

        self.assertTrue(canvas.redo())
        self.assertEqual(int(np.count_nonzero(canvas.alpha)), ink_after_erase)
        self.assertTrue(canvas.undo())
        self.assertTrue(canvas.clear())
        self.assertTrue(canvas.is_empty)
        self.assertTrue(canvas.undo())
        self.assertFalse(canvas.is_empty)

    def test_composite_only_changes_inked_region(self) -> None:
        canvas = Canvas(W, H)
        frame = sample_frame()
        self.assertIs(canvas.composite(frame), frame)
        canvas.draw_line([(100, 100), (200, 200)], (0, 0, 255), 8)
        before = frame.copy()
        result = canvas.composite(frame)
        self.assertTrue(np.array_equal(result[:50], before[:50]))
        self.assertGreater(np.abs(result.astype(int) - before.astype(int)).max(), 100)

    def test_png_save_white_and_transparent(self) -> None:
        canvas = Canvas(W, H)
        canvas.draw_line([(60, 60), (200, 200)], (255, 0, 0), 12)
        with tempfile.TemporaryDirectory() as tmp:
            white = canvas.save(Path(tmp) / "white.png", transparent=False)
            alpha = canvas.save(Path(tmp) / "alpha.png", transparent=True)
            img_w = cv2.imread(str(white), cv2.IMREAD_UNCHANGED)
            img_a = cv2.imread(str(alpha), cv2.IMREAD_UNCHANGED)
            self.assertEqual(img_w.shape, (H, W, 3))
            self.assertEqual(img_a.shape, (H, W, 4))
            self.assertEqual(tuple(img_w[0, 0]), (255, 255, 255))
            self.assertEqual(img_a[0, 0, 3], 0)
            self.assertEqual(img_a[125, 125, 3], 255)

    def test_history_limit(self) -> None:
        canvas = Canvas(W, H, max_history=3)
        for i in range(5):
            canvas.draw_line([(20 + i * 10, 20), (40 + i * 10, 40)], (0, 255, 0), 6)
        undos = 0
        while canvas.undo():
            undos += 1
        self.assertEqual(undos, 2)

    def test_resize_keeps_drawing(self) -> None:
        canvas = Canvas(320, 240)
        canvas.draw_line([(50, 50), (200, 150)], (0, 255, 0), 10)
        canvas.resize(640, 480)
        self.assertEqual((canvas.width, canvas.height), (640, 480))
        self.assertFalse(canvas.is_empty)


class TestUI(unittest.TestCase):
    def test_no_overlapping_elements_at_multiple_resolutions(self) -> None:
        for w, h in [(640, 480), (960, 540), (1280, 720), (1920, 1080)]:
            ui = UIRenderer(w, h)
            elements = list(ui.elements.values())
            with self.subTest(size=(w, h)):
                for i, a in enumerate(elements):
                    x1, y1, x2, y2 = a.rect
                    self.assertGreaterEqual(x1, 0)
                    self.assertGreaterEqual(y1, 0)
                    self.assertLessEqual(x2, w)
                    self.assertLessEqual(y2, h)
                    for b in elements[i + 1:]:
                        u1, v1, u2, v2 = b.rect
                        self.assertFalse(x1 < u2 and u1 < x2 and y1 < v2 and v1 < y2,
                                         f"{a.element_id} overlaps {b.element_id}")

    def test_hit_test_and_render(self) -> None:
        ui = UIRenderer(W, H)
        for eid in ("color:0", "color:7", "eraser", "undo", "redo",
                    "clear", "save", "help", "quit", "brush_plus",
                    "eraser_minus", "background"):
            x1, y1, x2, y2 = ui.elements[eid].rect
            self.assertEqual(ui.hit_test((x1 + x2) // 2, (y1 + y2) // 2), eid)
        self.assertIsNone(ui.hit_test(W // 2, H // 2))

        frame = sample_frame()
        state = UIState(show_help=True, gesture=Gesture.SELECT,
                        hover_id="save", dwell_progress=0.5, toast="Saved!")
        out = ui.draw(frame, state)
        ui.draw_cursor(out, state, (W // 2, H // 2))
        self.assertEqual(out.shape, frame.shape)


class TestAppIntegration(unittest.TestCase):
    def test_all_buttons_and_shortcuts(self) -> None:
        app = make_app()
        try:
            # Colours and eraser tool
            for idx in range(len(config.PALETTE)):
                app.activate(f"color:{idx}")
                self.assertEqual(app.color_index, idx)
                self.assertEqual(app.tool, "brush")
            app.activate("eraser")
            self.assertEqual(app.tool, "eraser")

            # Size controls
            b0, e0 = app.brush_size, app.eraser_size
            app.activate("brush_plus")
            app.activate("brush_minus")
            self.assertEqual(app.brush_size, b0)
            app.activate("eraser_plus")
            app.activate("eraser_minus")
            self.assertEqual(app.eraser_size, e0)

            # Toggles
            app.activate("help")
            self.assertTrue(app.show_help)
            app.activate("help")
            self.assertFalse(app.show_help)
            app.activate("background")
            self.assertTrue(app.transparent_png)

            # Draw something, then undo/redo/clear buttons
            app.canvas.draw_line([(100, 200), (300, 260)], (0, 0, 255), 10)
            app.activate("undo")
            self.assertTrue(app.canvas.is_empty)
            app.activate("redo")
            self.assertFalse(app.canvas.is_empty)
            app.activate("clear")
            self.assertTrue(app.canvas.is_empty)
            app.activate("undo")
            self.assertFalse(app.canvas.is_empty)

            # Keyboard shortcuts
            app._on_key(ord('3'))
            self.assertEqual(app.color_index, 2)
            app._on_key(ord('e'))
            self.assertEqual(app.tool, "eraser")
            app._on_key(ord('+'))
            self.assertGreater(app.brush_size, b0)
            app._on_key(ord(']'))
            self.assertGreater(app.eraser_size, e0)
            app._on_key(ord('l'))
            self.assertTrue(app.show_landmarks)
            app._on_key(ord('t'))
            self.assertFalse(app.transparent_png)
            app._on_key(ord('c'))
            self.assertTrue(app.canvas.is_empty)
            app._on_key(ord('z'))
            self.assertFalse(app.canvas.is_empty)
            app._on_key(ord('y'))
            self.assertTrue(app.canvas.is_empty)
            app._on_key(ord('h'))
            self.assertTrue(app.show_help)
            app._on_key(27)
            self.assertFalse(app.running)
        finally:
            app.shutdown()

    def test_gestures_draw_select_erase_undo_redo(self) -> None:
        states = [
            hand_state(Gesture.DRAW, (150, 200)),
            hand_state(Gesture.DRAW, (200, 230)),
            hand_state(Gesture.DRAW, (250, 200)),
            hand_state(Gesture.ERASE, (200, 220)),
            hand_state(Gesture.NO_HAND, (200, 220)),
            hand_state(Gesture.UNDO, (200, 220)),
            hand_state(Gesture.REDO, (200, 220)),
        ]
        app = make_app(tracker=FakeTracker(states))
        try:
            for i in range(3):  # DRAW stroke
                app.process_frame(sample_frame(), now=100.0 + i * 0.1)
            ink_drawn = int(np.count_nonzero(app.canvas.alpha))
            self.assertGreater(ink_drawn, 0)
            app.process_frame(sample_frame(), now=100.3)  # ERASE over the stroke
            ink_erased = int(np.count_nonzero(app.canvas.alpha))
            self.assertLess(ink_erased, ink_drawn)
            app.process_frame(sample_frame(), now=100.4)  # NO_HAND commits erase
            app.process_frame(sample_frame(), now=100.7)  # UNDO -> restores drawing
            self.assertEqual(int(np.count_nonzero(app.canvas.alpha)), ink_drawn)
            app.process_frame(sample_frame(), now=101.0)  # REDO -> back to erased
            self.assertEqual(int(np.count_nonzero(app.canvas.alpha)), ink_erased)
        finally:
            app.shutdown()

    def test_selection_dwell_clicks_toolbar_button(self) -> None:
        ui = UIRenderer(W, H)
        x1, y1, x2, y2 = ui.elements["color:3"].rect
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        # Long dwell (0.8s) over Yellow swatch
        states = [hand_state(Gesture.SELECT, (cx, cy))] * 4
        app = make_app(tracker=FakeTracker(states))
        try:
            for i in range(4):
                app.process_frame(sample_frame(), now=100.0 + i * 0.3)
            self.assertEqual(app.color_index, 3)
        finally:
            app.shutdown()

    def test_save_artwork_to_disk(self) -> None:
        app = make_app()
        try:
            app.canvas.draw_line([(80, 80), (220, 220)], (0, 0, 255), 10)
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "art.png"
                self.assertTrue(app.save_artwork(target))
                self.assertTrue(target.is_file())
                self.assertEqual(cv2.imread(str(target)).shape, (H, W, 3))
                # Automatic save into --save-dir
                app.settings.save_dir = tmp
                self.assertTrue(app.save_artwork())
                self.assertEqual(len(list(Path(tmp).glob("air_draw_*.png"))), 1)
        finally:
            app.shutdown()

    def test_camera_failure_and_headless_run(self) -> None:
        settings = config.Settings(headless=True, show_help=False,
                                   use_save_dialog=False, max_frames=3)
        cam = FakeCamera(failures=1)
        app = AirDrawApp(settings, camera=cam, tracker=FakeTracker())
        with tempfile.TemporaryDirectory() as tmp:
            app.settings.output_path = str(Path(tmp) / "final.png")
            app.run()
            self.assertEqual(app._frame_count, 3)
            self.assertTrue((Path(tmp) / "final.png").is_file())

    def test_demo_tracker_drives_full_pipeline(self) -> None:
        settings = config.Settings(headless=True, show_help=False,
                                   demo_mode=True, max_frames=30)
        app = AirDrawApp(settings, camera=FakeCamera(), tracker=DemoTracker(
            steps=[DemoTracker.default_steps()[0]]))
        try:
            app.run()
            self.assertFalse(app.canvas.is_empty)
        finally:
            app.shutdown()


def scripted_tracker() -> HandTracker:
    """Real HandTracker with MediaPipe inference stubbed by synthetic landmarks."""
    tracker = HandTracker(model_path=str(ROOT / "hand_landmarker.task"))
    tracker.find_hands = lambda img, draw=True: None  # results set by feed_tracker
    return tracker


def feed_tracker(tracker: HandTracker, gesture: Gesture, tip: tuple[float, float],
                 noise: float = 0.0, seed: int | None = None,
                 drop: bool = False, w: int = W, h: int = H,
                 now: float | None = None) -> HandState:
    """Feed normalised synthetic landmarks so index tip lands exactly on `tip`."""
    if drop:
        tracker.results = SimpleNamespace(hand_landmarks=[], handedness=[])
    else:
        rng = np.random.default_rng(seed)
        fingers = gesture_to_fingers(gesture)
        # Offset hand centre so landmark 8 (index tip) sits at `tip`.
        center = (tip[0] + 0.18 * 0.30, tip[1] + 0.52 * 0.30)
        points = make_hand_landmarks(fingers, center=center, scale=0.30)
        if noise:
            points = [(x + rng.normal(0, noise), y + rng.normal(0, noise))
                      for x, y in points]
        lm = [SimpleNamespace(x=x, y=y) for x, y in points]
        handedness = [[SimpleNamespace(category_name="Right", score=0.99)]]
        tracker.results = SimpleNamespace(hand_landmarks=[lm], handedness=handedness)
    return tracker.process(np.zeros((h, w, 3), dtype=np.uint8), now=now)


class TestTrackingAccuracy(unittest.TestCase):
    def test_pointing_detected_across_rotations_scales_and_thumb(self) -> None:
        def rotate(points, angle: float, scale: float):
            c, s = math.cos(angle), math.sin(angle)
            return [(0.5 + scale * ((x - 0.5) * c - (y - 0.5) * s),
                     0.5 + scale * ((x - 0.5) * s + (y - 0.5) * c))
                    for x, y in points]

        total = 0
        for thumb in (False, True):
            for degrees in range(0, 360, 30):
                for scale in (0.2, 0.5, 1.0):
                    fingers = gesture_to_fingers(Gesture.DRAW)
                    fingers["thumb"] = thumb
                    points = rotate(make_hand_landmarks(fingers),
                                    math.radians(degrees), scale)
                    detected = HandTracker.fingers_extended(points)
                    with self.subTest(thumb=thumb, degrees=degrees, scale=scale):
                        self.assertEqual(GestureRecognizer.classify(detected), Gesture.DRAW)
                    total += 1
        self.assertEqual(total, 72)

    def test_all_gestures_stable_under_rotation(self) -> None:
        for gesture in (Gesture.DRAW, Gesture.SELECT, Gesture.ERASE,
                        Gesture.UNDO, Gesture.REDO, Gesture.FIST):
            for degrees in (0, 45, 135, 225, 315):
                fingers = gesture_to_fingers(gesture)
                if gesture in (Gesture.DRAW, Gesture.SELECT, Gesture.ERASE):
                    fingers["thumb"] = not fingers["thumb"]  # thumb must not matter
                c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
                points = [(0.5 + (x - 0.5) * c - (y - 0.5) * s,
                           0.5 + (x - 0.5) * s + (y - 0.5) * c)
                          for x, y in make_hand_landmarks(fingers)]
                with self.subTest(gesture=gesture, degrees=degrees):
                    self.assertEqual(
                        GestureRecognizer.classify(HandTracker.fingers_extended(points)),
                        gesture)

    def test_smooth_cursor_accurately_follows_pointing_in_all_directions(self) -> None:
        tracker = scripted_tracker()
        try:
            w, h = 1280, 720
            errors = []
            steps = []
            last = None
            now = 100.0
            for i in range(60):
                u = i / 59.0
                # Horizontal, vertical and diagonal strokes in one continuous path.
                if u < 0.33:
                    tip = (0.15 + 0.70 * (u / 0.33), 0.30)
                elif u < 0.66:
                    tip = (0.85, 0.30 + 0.40 * ((u - 0.33) / 0.33))
                else:
                    tip = (0.85 - 0.70 * ((u - 0.66) / 0.34),
                           0.70 - 0.40 * ((u - 0.66) / 0.34))
                state = feed_tracker(tracker, Gesture.DRAW, tip, noise=0.004,
                                     seed=i, w=w, h=h, now=now)
                now += 0.05
                if state.cursor:
                    errors.append(math.hypot(state.cursor[0] - tip[0] * w,
                                             state.cursor[1] - tip[1] * h))
                    if last:
                        steps.append(math.hypot(state.cursor[0] - last[0],
                                                state.cursor[1] - last[1]))
                    last = state.cursor
            self.assertLess(float(np.mean(errors)), 18.0)
            self.assertLess(float(np.max(steps)), 60.0)
            self.assertEqual(sum(1 for c in errors if c > 60), 0)
        finally:
            tracker.close()

    def test_brief_dropouts_bridge_without_teleporting(self) -> None:
        tracker = scripted_tracker()
        try:
            w, h = 1280, 720
            now = 100.0
            cursors = []
            for i in range(40):
                tip = (0.25 + 0.40 * (i / 39.0), 0.45)
                drop = i in (15, 16, 30)
                state = feed_tracker(tracker, Gesture.DRAW, tip,
                                     noise=0.003, seed=i, drop=drop,
                                     w=w, h=h, now=now)
                now += 0.05
                if drop:
                    self.assertTrue(state.lost)
                    self.assertEqual(state.gesture, Gesture.DRAW)
                    self.assertIsNotNone(state.cursor)
                cursors.append(state.cursor)
            for a, b in zip(cursors, cursors[1:]):
                self.assertLess(math.hypot(b[0] - a[0], b[1] - a[1]), 60.0)
                self.assertLess(b[0], w)
                self.assertLess(b[1], h)
        finally:
            tracker.close()

    def test_app_keeps_one_continuous_stroke_through_detection_gaps(self) -> None:
        tracker = scripted_tracker()
        settings = config.Settings(headless=True, show_help=False, use_save_dialog=False)
        app = AirDrawApp(settings, camera=FakeCamera(), tracker=tracker)
        app.setup()
        try:
            now = 100.0
            for i in range(45):
                tip = (0.20 + 0.55 * (i / 44.0), 0.45 + 0.10 * math.sin(i / 5.0))
                drop = i in (12, 13, 28)
                state = feed_tracker(tracker, Gesture.DRAW, tip,
                                     noise=0.003, seed=i, drop=drop, now=now)
                now += 0.05
                app.process_frame(sample_frame(), hand_state=state, now=now)
            self.assertGreater(int(np.count_nonzero(app.canvas.alpha)), 500)
            self.assertTrue(app._drawing_active)
            self.assertEqual(len(app.canvas._states), 1)  # no mid-stroke commits
            app.process_frame(sample_frame(),
                              hand_state=HandState(gesture=Gesture.NO_HAND), now=now + 0.05)
            self.assertFalse(app._drawing_active)
            # Exactly one stroke was committed (blank + drawing snapshot).
            self.assertEqual(len(app.canvas._states), 2)
            self.assertTrue(app.canvas.undo())
            self.assertTrue(app.canvas.is_empty)
        finally:
            app.shutdown()

    def test_selection_and_eraser_never_trigger_false_drawing(self) -> None:
        app = make_app()
        try:
            now = 100.0
            # SELECT sweeping over canvas and toolbar.
            for i in range(10):
                app.process_frame(sample_frame(),
                                  hand_state=hand_state(Gesture.SELECT, (120 + i * 40, 240)),
                                  now=now)
                now += 0.05
            # A single flicker frame of DRAW must not leave a mark.
            app.process_frame(sample_frame(),
                              hand_state=hand_state(Gesture.DRAW, (300, 240)), now=now)
            now += 0.05
            app.process_frame(sample_frame(),
                              hand_state=hand_state(Gesture.SELECT, (300, 240)), now=now)
            self.assertTrue(app.canvas.is_empty)
            # ERASE over the canvas also must not draw.
            for i in range(4):
                app.process_frame(sample_frame(),
                                  hand_state=hand_state(Gesture.ERASE, (300, 240)), now=now)
                now += 0.05
            self.assertTrue(app.canvas.is_empty)
            self.assertEqual(len(app.canvas._states), 1)
        finally:
            app.shutdown()


if __name__ == "__main__":
    unittest.main()
