"""Central configuration for Air Draw.

All adjustable defaults, palette entries, gesture descriptions and keyboard
shortcuts live here so the rest of the application stays simple to maintain.
"""

from __future__ import annotations

from dataclasses import dataclass

APP_NAME = "Air Draw"
APP_VERSION = "2.0"
WINDOW_NAME = "Air Draw - AI Gesture Drawing"

# Palette entries are (display name, BGR tuple). OpenCV uses BGR, not RGB.
PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("Magenta", (255, 0, 255)),
    ("Red", (0, 0, 255)),
    ("Orange", (0, 165, 255)),
    ("Yellow", (0, 255, 255)),
    ("Green", (0, 255, 0)),
    ("Cyan", (255, 255, 0)),
    ("Blue", (255, 0, 0)),
    ("Purple", (255, 0, 180)),
]

ERASER_COLOR = (0, 0, 0)
BRUSH_MIN, BRUSH_MAX = 2, 40
ERASER_MIN, ERASER_MAX = 10, 120

DWELL_SECONDS = 0.65          # Hover time needed to "click" a toolbar button
GESTURE_DEBOUNCE = 0.06       # Minimum hold time for a confirmed gesture
GESTURE_COOLDOWN = 0.20       # Minimum time between one-shot gesture actions
GESTURE_CONFIRM_FRAMES = 3    # Consecutive frames required to accept a new gesture
GESTURE_DROP_FRAMES = 5       # Extra frames of loss tolerated before ending a stroke
TRACKING_GRACE_FRAMES = 5     # Frames of missed detection before resetting filters
MAX_JUMP_PX = 140             # Legacy alias kept for backwards compatibility
MAX_TELEPORT_RATIO = 0.55     # Reject single-frame hand jumps > 55% of frame size
BRIDGE_MAX_PX = 90            # Max extrapolation while the hand is briefly lost
FPS_SMOOTHING = 0.9

GESTURE_GUIDE: list[tuple[str, str]] = [
    ("1 finger (index)", "Draw with selected color"),
    ("2 fingers (index + middle)", "Select / hover toolbar (dwell or pinch to click)"),
    ("3 fingers (+ ring)", "Eraser anywhere on canvas"),
    ("4 fingers (+ pinky)", "Undo last stroke"),
    ("Open palm (5 fingers)", "Redo stroke"),
    ("Fist", "Neutral / pause drawing"),
]

KEYBOARD_GUIDE: list[tuple[str, str]] = [
    ("1 - 8", "Choose brush color"),
    ("0 / E", "Eraser tool"),
    ("+ / -", "Brush size"),
    ("[ / ]", "Eraser size"),
    ("Z / Y", "Undo / Redo"),
    ("C", "Clear canvas"),
    ("S", "Save artwork as PNG"),
    ("H", "Toggle this help"),
    ("L / T", "Landmarks / transparent PNG"),
    ("Q / Esc", "Quit"),
]


@dataclass
class Settings:
    """Runtime configuration, exposed through command-line arguments."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    camera_fps: int = 30
    model_path: str = "hand_landmarker.task"
    max_hands: int = 1
    detection_con: float = 0.5
    presence_con: float = 0.4
    tracking_con: float = 0.5
    smoothing: bool = True
    show_landmarks: bool = False
    mirror: bool = True
    color_index: int = 0
    brush_size: int = 8
    eraser_size: int = 45
    max_history: int = 25
    save_dir: str = "artworks"
    use_save_dialog: bool = True
    transparent_png: bool = False
    show_help: bool = True
    demo_mode: bool = False
    headless: bool = False
    max_frames: int = 0          # 0 = unlimited
    output_path: str = ""        # Optional auto-save path on exit
