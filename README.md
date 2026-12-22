# Air Draw 🎨 — AI Gesture Drawing

A modern, real-time virtual drawing application that turns hand gestures in front of a webcam into smooth digital strokes. Built with **MediaPipe HandLandmarker**, **OpenCV**, and **NumPy**, with an adaptive One Euro filter, curved stroke smoothing, a full undo/redo history, and PNG export.

_designed for college demos, GitHub portfolios, and technical interviews._

---

## ✨ Features

| Area | What's included |
| --- | --- |
| **Hand tracking** | MediaPipe Tasks `HandLandmarker` in VIDEO mode with detection/presence/tracking confidence controls and 21-point hand skeleton |
| **Smooth drawing** | One Euro Filter per landmark (low jitter when still, low lag when moving fast) + midpoint quadratic Bézier curve interpolation + anti-aliased strokes + tracking-glitch rejection |
| **Brushes** | 8 vivid colours, adjustable brush size (2–40 px) and eraser size (10–120 px), clickable toolbar buttons and `+/-` controls |
| **True eraser** | Separate alpha layer removes ink and reveals the live webcam feed (not a black line painted over it) |
| **History** | 25-step undo/redo for strokes, erases, and clear (snapshots are committed per stroke) |
| **Export** | Save artwork as PNG with a **white** or **transparent** background via Windows Save As dialog or automatic `artworks/` folder |
| **Interface** | Dark rounded toolbar, colour swatches, live mode/FPS/hand status, dwell progress indicator, cursor preview, toast notifications, gesture help card |
| **Controls** | Gesture control (hover + dwell or pinch to click buttons), mouse clicks, and keyboard shortcuts |
| **Reliability** | Windows DirectShow/Media Foundation backend fallback, automatic camera reconnect, friendly error screens, `--demo` mode with no webcam required |

---

## 📁 Project structure

```text
Air--Draw-main/
├── hand_landmarker.task    # MediaPipe hand landmark model (already included)
├── requirements.txt
├── README.md
├── src/
│   ├── main.py             # CLI entry point (python src/main.py)
│   ├── config.py           # Palette, defaults, gesture & shortcut descriptions
│   ├── filters.py          # Low-pass & One Euro filters, landmark smoother
│   ├── hand_tracker.py     # MediaPipe wrapper + finger/gesture recognition
│   ├── canvas.py           # Colour + alpha layers, smoothing, undo/redo, PNG export
│   ├── camera.py           # Webcam backends, reconnect, DemoCamera
│   ├── ui.py               # Toolbar layout, hit-testing, overlays, cursor
│   ├── app.py              # AirDrawApp controller and main loop
│   └── demo.py             # Synthetic hand landmarks & scripted demo tracker
└── tests/
    └── test_airdraw.py     # 22 unit + integration tests (unittest)
```

---

## 🚀 Installation (Windows, Python 3.9+)

1. **Clone or open the project folder** in a terminal.

2. **Create and activate a virtual environment** (recommended):

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use `.\venv\Scripts\activate.bat` in Command Prompt.

3. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Verify the model file** `hand_landmarker.task` exists in the project root (it is bundled). If you need to re-download it:

   ```powershell
   Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"
   ```

   Or pass a custom location with `--model PATH`.

---

## ▶️ Running

```powershell
# Standard webcam mode (from project root)
python src/main.py

# Equivalent module invocation
python -m src.main

# Camera-free animated demonstration (great for presenting without a webcam)
python -m src.main --demo

# If your webcam is on another index (0, 1, 2...)
python -m src.main --camera 1

# Save PNGs automatically without opening the Save As dialog
python -m src.main --no-dialog
```

Press **Q** or **Esc** to quit. A help card with all gestures and shortcuts is shown on startup; press **H** to toggle it.

### Useful CLI flags

| Flag | Description |
| --- | --- |
| `--camera N` | Webcam index (default `0`) |
| `--width` / `--height` / `--fps` | Camera capture settings (default `1280x720`, `30`) |
| `--model PATH` | Path to `hand_landmarker.task` |
| `--detection-confidence` / `--tracking-confidence` | Tune MediaPipe sensitivity |
| `--no-smoothing` | Disable One Euro landmark filtering |
| `--no-mirror` | Disable mirrored selfie view |
| `--landmarks` | Show detected 21-point hand skeleton |
| `--brush-size` / `--eraser-size` | Starting sizes |
| `--transparent` | Export PNGs with an alpha channel |
| `--no-dialog` / `--save-dir` | Auto-save PNGs into `artworks/` instead of a dialog |
| `--demo` | Run synthetic scripted hand demo (no webcam) |
| `--headless` / `--frames N` / `--output PATH` | Automation / testing options |

---

## ✋ Hand gestures

Keep **one hand** in view, well lit, ~50–80 cm from the camera.

| Gesture | Action |
| --- | --- |
| ☝️ **Index finger only** | **Draw** with the active colour and brush size |
| ✌️ **Index + Middle** | **Selection mode**: move over the toolbar; a button is clicked after hovering **0.65 s** (dwell) or immediately on a **thumb-index pinch** |
| 🖐️ **Index + Middle + Ring** | **Eraser** anywhere on the drawing area |
| 🖖 **Index + Middle + Ring + Pinky** | **Undo** the last stroke (triggers once per gesture) |
| 🖐️ **Open palm (all 5 fingers)** | **Redo** (triggers once per gesture) |
| ✊ **Fist** | Neutral / pause drawing |

> **Tip:** Selection mode uses your **index fingertip** as the cursor. You can also click any toolbar button directly with the mouse.

### Toolbar & mouse

- **Top bar:** 8 colour swatches + Eraser (checkerboard), Undo, Redo, Clear, Save, Help, Quit.
- **Bottom bar:** Brush size `[-] value [+]`, Eraser size `[-] value [+]`, `PNG: WHITE / ALPHA` toggle, and live mode/FPS/hand status.
- Hovering with the mouse or with the ✌️ gesture highlights buttons; gesture hovering shows an amber dwell progress bar.

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| `1` – `8` | Select brush colour (Magenta, Red, Orange, Yellow, Green, Cyan, Blue, Purple) |
| `0` / `E` | Select eraser tool |
| `+` / `-` | Increase / decrease brush size |
| `]` / `[` | Increase / decrease eraser size |
| `Z` | Undo |
| `Y` | Redo |
| `C` | Clear canvas (undoable) |
| `S` | Save artwork as PNG (Windows Save As dialog; `artworks/` with `--no-dialog`) |
| `H` | Toggle help guide |
| `L` | Toggle hand landmark overlay |
| `T` | Toggle white / transparent PNG background |
| `Q` / `Esc` | Quit |

---

## 🧠 How it works (interview notes)

1. **Capture & mirror** — `CameraManager` opens the webcam via DirectShow → Media Foundation → default backend on Windows, sets resolution/FPS, buffersize 1, and reconnects automatically if frames stall.
2. **Detection** — `HandTracker` sends BGR → RGB frames to MediaPipe's `HandLandmarker` in `VIDEO` mode with strictly increasing timestamps for temporal consistency and returns normalised landmarks.
3. **Smoothing** — `LandmarkSmoother` applies a **One Euro Filter** to each of the 42 x/y coordinates: heavy low-pass filtering on a steady hand, higher cutoff (freedom to move) on fast strokes.
4. **Gesture recognition** — `fingers_extended()` uses **scale- and rotation-invariant distances** (fingertip-to-wrist vs. PIP-to-wrist; thumb-tip-to-pinky-MCP vs. thumb-IP-to-pinky-MCP), so gestures work at any hand angle and distance. `GestureRecognizer` debounces transitions (120 ms) and the app edge-triggers one-shot commands.
5. **Rendering** — `Canvas` stores separate colour and alpha layers, draws midpoint quadratic Bézier segments with `LINE_AA`, rejects sudden >140 px jumps, and commits a bounded snapshot history (25 states) per completed stroke.
6. **Compositing** — Only the cached ink bounding box is alpha-blended over the webcam frame using vectorised OpenCV 8-bit ops (~0.7 ms at 720p), then the HUD and mode-aware cursor are drawn on top.
7. **Export** — `Canvas.to_image()` blends ink onto white (or emits BGRA for transparent PNG) and writes via `cv2.imwrite`.

---

## 🧪 Running tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers smoothing filters, all gesture classifications, debouncing, the legacy `HandTracker` API, canvas drawing/erasing/undo/redo/history/PNG export, UI layout and hit-testing, all toolbar buttons and keyboard shortcuts, gesture-driven actions, dwell-clicking, camera failures, and the synthetic demo pipeline.

---

## 🛠️ Troubleshooting

| Problem | Fix |
| --- | --- |
| `Unable to access webcam #0` | Close other apps using the camera (Zoom, Teams, browser tabs) or try `--camera 1` |
| `MediaPipe hand model ... not found` | Keep `hand_landmarker.task` in the project root or pass `--model PATH` |
| Hands not detected | Use even lighting, avoid backlighting, keep the whole hand in frame, lower `--detection-confidence 0.5` |
| Jittery or laggy strokes | Keep `--smoothing` enabled, use good lighting, try `--width 960 --height 540` |
| Low FPS | MediaPipe CPU inference takes ~35–45 ms/frame; reduce camera resolution or close heavy apps |
| Save dialog does not appear / is behind window | Use `--no-dialog` to save automatically into `artworks/` |
| `cv2.error` on window creation | Ensure a desktop session is active; `--headless` skips windows for automated use |

---

## 📄 License

MIT — free to use, modify, and showcase. Built with MediaPipe and OpenCV.
