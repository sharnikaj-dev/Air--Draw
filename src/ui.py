"""Modern, responsive OpenCV interface: toolbar, sliders, overlays and cursor."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .hand_tracker import Gesture

try:
    from . import config
except ImportError:
    import config  # type: ignore[no-redef]

Rect = tuple[int, int, int, int]

# Colour palette for the UI itself (BGR)
PANEL = (34, 28, 23)          # Dark slate
PANEL_LIGHT = (52, 44, 36)
BORDER = (95, 78, 62)
TEXT = (238, 238, 238)
TEXT_MUTED = (170, 170, 170)
ACCENT = (255, 155, 45)       # Warm amber
ACCENT_CYAN = (255, 210, 80)
SUCCESS = (110, 220, 120)
DANGER = (90, 90, 230)
DISABLED = (70, 68, 68)


@dataclass
class UIElement:
    element_id: str
    rect: Rect
    label: str
    kind: str = "button"       # button | swatch | spin | toggle


@dataclass
class UIState:
    color_index: int = 0
    brush_size: int = 8
    eraser_size: int = 45
    can_undo: bool = False
    can_redo: bool = False
    transparent_png: bool = False
    show_help: bool = True
    show_landmarks: bool = False
    gesture: Gesture = Gesture.NO_HAND
    hand_detected: bool = False
    fps: float = 0.0
    hover_id: str | None = None
    dwell_progress: float = 0.0
    toast: str = ""
    demo: bool = False
    tool: str = "brush"


def rounded_rect(img: np.ndarray, rect: Rect, color: tuple[int, int, int],
                 radius: int = 10, border: tuple[int, int, int] | None = None,
                 thickness: int = 1) -> None:
    """Draw a filled rounded rectangle with an optional outline."""
    x1, y1, x2, y2 = (int(v) for v in rect)
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    if r == 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, cv2.FILLED)
        if border:
            cv2.rectangle(img, (x1, y1), (x2, y2), border, thickness)
        return

    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, cv2.FILLED)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, cv2.FILLED)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                   (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, cv2.FILLED, cv2.LINE_AA)

    if border:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, border, thickness, cv2.LINE_AA)


def translucent_panel(img: np.ndarray, rect: Rect, color: tuple[int, int, int],
                      alpha: float = 0.88, radius: int = 0) -> None:
    """Blend a semi-transparent panel over the image."""
    x1, y1, x2, y2 = (int(v) for v in rect)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    blended = cv2.addWeighted(roi, 1.0 - alpha, overlay, alpha, 0)
    if radius > 0:
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        rounded_rect(mask, (0, 0, x2 - x1, y2 - y1), 255, radius)
        roi[:] = np.where(mask[:, :, None] > 0, blended, roi)
    else:
        roi[:] = blended


def put_text(img: np.ndarray, text: str, x: int, y: int,
             font_scale: float = 0.5, color: tuple[int, int, int] = TEXT,
             thickness: int = 1, align: str = "left") -> None:
    """Draw anti-aliased Hershey text with optional horizontal alignment."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if align != "left":
        (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x -= tw // 2 if align == "center" else tw
    cv2.putText(img, text, (int(x), int(y)), font, font_scale, color,
                thickness, cv2.LINE_AA)


class UIRenderer:
    """Builds clickable toolbar elements and renders the full HUD."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.elements: dict[str, UIElement] = {}
        self._layout()

    def _layout(self) -> None:
        w, h = self.width, self.height
        # Fit the whole 1120-unit design into the available width.
        s = min(w / 1280.0, h / 720.0, (w - 16) / 1120.0)
        s = max(0.5, min(s, 1.4))
        self.scale = s
        self.top_h = int(max(74, 96 * s))
        self.bottom_h = int(max(58, 72 * s))

        el = self.elements
        sw = int(42 * s)
        gap = int(8 * s)
        swatch_y1 = int(20 * s)
        swatch_y2 = swatch_y1 + sw

        # --- Brand / title ---
        title_x = int(18 * s)

        # --- Palette swatches ---
        x = int(190 * s)
        for idx, (name, _bgr) in enumerate(config.PALETTE):
            el[f"color:{idx}"] = UIElement(f"color:{idx}", (x, swatch_y1, x + sw, swatch_y2),
                                           name, "swatch")
            x += sw + gap
        el["eraser"] = UIElement("eraser", (x, swatch_y1, x + sw, swatch_y2),
                                 "Eraser", "swatch")

        # --- Action buttons ---
        btn_w = int(64 * s)
        btn_h = int(42 * s)
        btn_y1 = int(22 * s)
        btn_y2 = btn_y1 + btn_h
        actions = [
            ("undo", "UNDO"), ("redo", "REDO"), ("clear", "CLEAR"),
            ("save", "SAVE"), ("help", "HELP"), ("quit", "QUIT"),
        ]
        ax = max(x + sw + int(24 * s), int(660 * s))
        for btn_id, label in actions:
            el[btn_id] = UIElement(btn_id, (ax, btn_y1, ax + btn_w, btn_y2), label, "button")
            ax += btn_w + int(8 * s)

        # --- Bottom bar: brush / eraser size controls & toggles ---
        by1 = h - self.bottom_h + int(14 * s)
        by2 = h - int(14 * s)
        ctrl_w = int(34 * s)
        ctrl_gap = int(6 * s)

        def size_controls(prefix: str, start_x: int) -> int:
            cx = start_x
            el[f"{prefix}_minus"] = UIElement(f"{prefix}_minus",
                                              (cx, by1, cx + ctrl_w, by2), "-", "spin")
            cx += ctrl_w + ctrl_gap
            el[f"{prefix}_value"] = UIElement(f"{prefix}_value",
                                              (cx, by1, cx + int(64 * s), by2), "", "spin")
            cx += int(64 * s) + ctrl_gap
            el[f"{prefix}_plus"] = UIElement(f"{prefix}_plus",
                                             (cx, by1, cx + ctrl_w, by2), "+", "spin")
            return cx + ctrl_w

        brush_end = size_controls("brush", int(20 * s))
        eraser_end = size_controls("eraser", brush_end + int(34 * s))
        bg_x = eraser_end + int(28 * s)
        el["background"] = UIElement("background",
                                     (bg_x, by1, bg_x + int(138 * s), by2),
                                     "PNG: WHITE", "toggle")

        self.title_x = title_x
        self.swatch_label_y = swatch_y2 + int(16 * s)

    def hit_test(self, x: int, y: int) -> str | None:
        """Return the id of the toolbar element under (x, y), or None."""
        for element in self.elements.values():
            x1, y1, x2, y2 = element.rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                return element.element_id
        return None

    def draw(self, frame: np.ndarray, state: UIState) -> np.ndarray:
        """Render toolbar, status bar, help card, toast and hand cursor."""
        s = self.scale
        w, h = self.width, self.height

        translucent_panel(frame, (0, 0, w, self.top_h), PANEL, 0.92)
        cv2.line(frame, (0, self.top_h), (w, self.top_h), BORDER, 1, cv2.LINE_AA)
        translucent_panel(frame, (0, h - self.bottom_h, w, h), PANEL, 0.92)
        cv2.line(frame, (0, h - self.bottom_h), (w, h - self.bottom_h), BORDER, 1, cv2.LINE_AA)

        self._draw_title(frame, state, s)
        self._draw_palette(frame, state, s)
        self._draw_actions(frame, state, s)
        self._draw_status_bar(frame, state, s)

        if state.show_help:
            self._draw_help(frame, s)
        if state.toast:
            self._draw_toast(frame, state.toast, s)
        return frame

    def _draw_title(self, frame: np.ndarray, state: UIState, s: float) -> None:
        put_text(frame, "AIR DRAW", self.title_x, int(42 * s),
                 0.82 * s, ACCENT, max(1, int(2 * s)))
        put_text(frame, f"v{config.APP_VERSION}  AI GESTURE STUDIO", self.title_x,
                 int(66 * s), 0.34 * s, TEXT_MUTED, 1)

    def _draw_palette(self, frame: np.ndarray, state: UIState, s: float) -> None:
        for idx, (name, color) in enumerate(config.PALETTE):
            eid = f"color:{idx}"
            x1, y1, x2, y2 = self.elements[eid].rect
            selected = (state.color_index == idx and state.tool == "brush")
            hovered = state.hover_id == eid
            border = TEXT if selected else (ACCENT_CYAN if hovered else BORDER)
            thickness = max(2, int(3 * s)) if selected else max(1, int(2 * s))
            rounded_rect(frame, (x1, y1, x2, y2), color, int(8 * s), border, thickness)
            if selected:
                cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), int(4 * s),
                           TEXT if sum(color) < 380 else (0, 0, 0), -1, cv2.LINE_AA)
            put_text(frame, name[:5], (x1 + x2) // 2, self.swatch_label_y,
                     0.32 * s, TEXT_MUTED if not selected else TEXT, 1, "center")

        # Eraser swatch: dark checker to communicate transparency
        x1, y1, x2, y2 = self.elements["eraser"].rect
        selected = state.tool == "eraser"
        hovered = state.hover_id == "eraser"
        rounded_rect(frame, (x1, y1, x2, y2), (45, 45, 45), int(8 * s),
                     TEXT if selected else (ACCENT_CYAN if hovered else BORDER),
                     max(2, int(3 * s)) if selected else max(1, int(2 * s)))
        cell = max(4, int(10 * s))
        for cy in range(y1 + 3, y2 - 3, cell):
            for cx in range(x1 + 3, x2 - 3, cell):
                if ((cx - x1) // cell + (cy - y1) // cell) % 2 == 0:
                    cv2.rectangle(frame, (cx, cy),
                                  (min(cx + cell, x2 - 3), min(cy + cell, y2 - 3)),
                                  (190, 190, 190), -1)
        put_text(frame, "ERASE", (x1 + x2) // 2, self.swatch_label_y,
                 0.32 * s, TEXT if selected else TEXT_MUTED, 1, "center")

        self._draw_dwell(frame, state, s)

    def _draw_actions(self, frame: np.ndarray, state: UIState, s: float) -> None:
        disabled = {"undo": not state.can_undo, "redo": not state.can_redo}
        for eid in ("undo", "redo", "clear", "save", "help", "quit"):
            x1, y1, x2, y2 = self.elements[eid].rect
            is_disabled = disabled.get(eid, False)
            hovered = state.hover_id == eid and not is_disabled
            bg = DANGER if eid == "quit" else (ACCENT if eid == "save" else PANEL_LIGHT)
            if is_disabled:
                bg = DISABLED
            elif hovered:
                bg = tuple(min(255, c + 35) for c in bg)
            border = ACCENT_CYAN if hovered else BORDER
            rounded_rect(frame, (x1, y1, x2, y2), bg, int(9 * s), border, max(1, int(2 * s)))
            put_text(frame, self.elements[eid].label, (x1 + x2) // 2,
                     (y1 + y2) // 2 + int(5 * s), 0.40 * s,
                     TEXT_MUTED if is_disabled else TEXT, max(1, int(1.3 * s)), "center")

        self._draw_dwell(frame, state, s)

    def _draw_status_bar(self, frame: np.ndarray, state: UIState, s: float) -> None:
        h = self.height
        y_text = h - int(26 * s)

        put_text(frame, "BRUSH", int(20 * s), y_text, 0.38 * s, TEXT_MUTED, 1)
        self._spin_button(frame, "brush_minus", state, s)
        self._spin_value(frame, "brush_value", str(state.brush_size), state, s)
        self._spin_button(frame, "brush_plus", state, s)

        bx = self.elements["eraser_minus"].rect[0] - int(24 * s)
        put_text(frame, "ERASER", bx, y_text, 0.38 * s, TEXT_MUTED, 1)
        self._spin_button(frame, "eraser_minus", state, s)
        self._spin_value(frame, "eraser_value", str(state.eraser_size), state, s)
        self._spin_button(frame, "eraser_plus", state, s)

        bg_el = self.elements["background"]
        x1, y1, x2, y2 = bg_el.rect
        rounded_rect(frame, bg_el.rect, PANEL_LIGHT, int(8 * s),
                     ACCENT_CYAN if state.hover_id == "background" else BORDER, 1)
        put_text(frame, "PNG: ALPHA" if state.transparent_png else "PNG: WHITE",
                 (x1 + x2) // 2, (y1 + y2) // 2 + int(5 * s),
                 0.36 * s, ACCENT_CYAN if state.transparent_png else TEXT, 1, "center")

        # Right-hand mode / status readout
        mode_color = {"DRAW": SUCCESS, "SELECT": ACCENT_CYAN, "ERASE": (180, 180, 180),
                      "UNDO": ACCENT, "REDO": ACCENT, "FIST": TEXT_MUTED,
                      "NO_HAND": TEXT_MUTED}.get(state.gesture.value, TEXT_MUTED)
        status = f"{state.gesture.value:<7} | {state.fps:4.1f} FPS | HAND: {'YES' if state.hand_detected else 'NO'}"
        put_text(frame, status, self.width - int(18 * s), y_text,
                 0.40 * s, mode_color, 1, "right")
        hint = "Demo mode | " if state.demo else ""
        hint += "1=Draw  2=Select+dwell  3=Erase  4=Undo  5=Redo  |  H=Help"
        put_text(frame, hint, self.width - int(18 * s), h - self.bottom_h - int(8 * s),
                 0.34 * s, (215, 215, 215), 1, "right")

        self._draw_dwell(frame, state, s)

    def _spin_button(self, frame: np.ndarray, eid: str, state: UIState, s: float) -> None:
        x1, y1, x2, y2 = self.elements[eid].rect
        hovered = state.hover_id == eid
        rounded_rect(frame, (x1, y1, x2, y2),
                     ACCENT_CYAN if hovered else PANEL_LIGHT, int(7 * s),
                     ACCENT_CYAN if hovered else BORDER, 1)
        put_text(frame, self.elements[eid].label, (x1 + x2) // 2,
                 (y1 + y2) // 2 + int(6 * s), 0.60 * s, TEXT, 2, "center")

    def _spin_value(self, frame: np.ndarray, eid: str, value: str,
                    state: UIState, s: float) -> None:
        x1, y1, x2, y2 = self.elements[eid].rect
        rounded_rect(frame, (x1, y1, x2, y2), PANEL, int(7 * s), BORDER, 1)
        put_text(frame, value, (x1 + x2) // 2, (y1 + y2) // 2 + int(6 * s),
                 0.52 * s, TEXT, 2, "center")

    def _draw_dwell(self, frame: np.ndarray, state: UIState, s: float) -> None:
        if state.hover_id and state.dwell_progress > 0.01 and state.hover_id in self.elements:
            x1, y1, x2, y2 = self.elements[state.hover_id].rect
            pw = int((x2 - x1) * min(state.dwell_progress, 1.0))
            cv2.rectangle(frame, (x1, y2 - max(2, int(4 * s))),
                          (x1 + pw, y2), ACCENT_CYAN, -1)

    def _draw_help(self, frame: np.ndarray, s: float) -> None:
        h, w = frame.shape[:2]
        translucent_panel(frame, (0, 0, w, h), (0, 0, 0), 0.55)
        card_w = int(min(760, w - 40))
        card_h = int(min(500, h - self.top_h - self.bottom_h - 16))
        x1 = (w - card_w) // 2
        y1 = (h - card_h) // 2
        x2, y2 = x1 + card_w, y1 + card_h
        rounded_rect(frame, (x1, y1, x2, y2), (30, 26, 22), int(14 * s), ACCENT, 2)
        put_text(frame, "AIR DRAW  -  GESTURE & SHORTCUT GUIDE",
                 (x1 + x2) // 2, y1 + int(38 * s), 0.62 * s, ACCENT,
                 max(1, int(2 * s)), "center")

        col1 = x1 + int(24 * s)
        col2 = x1 + card_w // 2 + int(4 * s)
        y = y1 + int(72 * s)
        put_text(frame, "HAND GESTURES", col1, y, 0.44 * s, ACCENT_CYAN, 1)
        put_text(frame, "KEYBOARD", col2, y, 0.44 * s, ACCENT_CYAN, 1)
        line_h = int(24 * s)
        foot_y = y2 - int(42 * s)

        gy = y + int(26 * s)
        row_h = int(42 * s)
        for gesture, desc in config.GESTURE_GUIDE:
            if gy + row_h > foot_y:
                break
            put_text(frame, gesture, col1, gy, 0.35 * s, TEXT, 1)
            if s >= 0.65:
                put_text(frame, "  " + desc, col1, gy + int(17 * s),
                         0.29 * s, TEXT_MUTED, 1)
            gy += row_h

        ky = y + int(26 * s)
        for key, desc in config.KEYBOARD_GUIDE:
            if ky + line_h > foot_y:
                break
            put_text(frame, key, col2, ky, 0.34 * s, TEXT, 1)
            put_text(frame, desc, col2 + int(80 * s), ky, 0.28 * s, TEXT_MUTED, 1)
            ky += line_h

        put_text(frame, "Press H or click anywhere to close this guide",
                 (x1 + x2) // 2, y2 - int(20 * s), 0.36 * s, TEXT_MUTED, 1, "center")

    def _draw_toast(self, frame: np.ndarray, message: str, s: float) -> None:
        w, h = self.width, self.height
        font = 0.48 * s
        (tw, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        pad_x, pad_y = int(18 * s), int(12 * s)
        bw, bh = tw + 2 * pad_x, int(38 * s)
        x1 = (w - bw) // 2
        y1 = h - self.bottom_h - bh - int(18 * s)
        rounded_rect(frame, (x1, y1, x1 + bw, y1 + bh), (22, 60, 35),
                     int(10 * s), SUCCESS, 2)
        put_text(frame, message, w // 2, y1 + bh - pad_y, font, TEXT, 1, "center")

    def draw_cursor(self, frame: np.ndarray, state: UIState,
                    cursor: tuple[int, int] | None) -> None:
        """Draw a mode-aware cursor at the index fingertip."""
        if cursor is None or state.gesture in (Gesture.NO_HAND, Gesture.FIST):
            return
        x, y = cursor
        s = self.scale
        if state.gesture == Gesture.SELECT:
            cv2.circle(frame, (x, y), int(12 * s), ACCENT_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (x - int(18 * s), y), (x - int(6 * s), y), ACCENT_CYAN, 1)
            cv2.line(frame, (x + int(6 * s), y), (x + int(18 * s), y), ACCENT_CYAN, 1)
            cv2.line(frame, (x, y - int(18 * s)), (x, y - int(6 * s)), ACCENT_CYAN, 1)
            cv2.line(frame, (x, y + int(6 * s)), (x, y + int(18 * s)), ACCENT_CYAN, 1)
            if state.dwell_progress > 0:
                cv2.ellipse(frame, (x, y), (int(20 * s), int(20 * s)), -90, 0,
                            int(360 * min(state.dwell_progress, 1.0)),
                            ACCENT_CYAN, max(2, int(3 * s)), cv2.LINE_AA)
        elif state.gesture == Gesture.ERASE:
            cv2.circle(frame, (x, y), max(6, state.eraser_size // 2), TEXT, 2, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 3, ACCENT_CYAN, -1, cv2.LINE_AA)
        elif state.gesture == Gesture.DRAW:
            color = config.PALETTE[state.color_index][1] if state.tool == "brush" else (0, 0, 0)
            if state.tool == "eraser":
                cv2.circle(frame, (x, y), max(6, state.eraser_size // 2), TEXT, 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), max(3, state.brush_size // 2), color,
                           -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), max(4, state.brush_size // 2), TEXT, 1, cv2.LINE_AA)
