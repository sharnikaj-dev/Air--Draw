"""Command-line entry point for Air Draw.

Run with:
    python src/main.py
or:
    python -m src.main
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # Running `python src/main.py` directly
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config
    from src.app import AirDrawApp
    from src.camera import DemoCamera
    from src.demo import DemoTracker
else:  # Running `python -m src.main`
    from . import config
    from .app import AirDrawApp
    from .camera import DemoCamera
    from .demo import DemoTracker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="air-draw",
        description="AI-powered virtual drawing with webcam hand gestures.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width")
    parser.add_argument("--height", type=int, default=720, help="Requested frame height")
    parser.add_argument("--fps", type=int, default=30, help="Target camera FPS")
    parser.add_argument("--model", default="hand_landmarker.task",
                        help="Path to MediaPipe hand_landmarker.task")
    parser.add_argument("--detection-confidence", type=float, default=0.6)
    parser.add_argument("--tracking-confidence", type=float, default=0.5)
    parser.add_argument("--no-mirror", action="store_true",
                        help="Disable mirrored (selfie) webcam view")
    parser.add_argument("--no-smoothing", action="store_true",
                        help="Disable One Euro landmark smoothing")
    parser.add_argument("--landmarks", action="store_true", help="Show hand skeleton overlay")
    parser.add_argument("--no-help", action="store_true", help="Start with help panel hidden")
    parser.add_argument("--brush-size", type=int, default=8)
    parser.add_argument("--eraser-size", type=int, default=45)
    parser.add_argument("--history", type=int, default=25, help="Undo history depth")
    parser.add_argument("--save-dir", default="artworks", help="Folder for automatic PNG saves")
    parser.add_argument("--no-dialog", action="store_true",
                        help="Save directly to --save-dir without a file dialog")
    parser.add_argument("--transparent", action="store_true",
                        help="Save PNGs with a transparent background")
    parser.add_argument("--demo", action="store_true",
                        help="Run scripted synthetic hand demo (no webcam required)")
    parser.add_argument("--headless", "--no-window", action="store_true",
                        help="Run without OpenCV windows (for automated tests)")
    parser.add_argument("--frames", type=int, default=0,
                        help="Stop automatically after N frames (0 = unlimited)")
    parser.add_argument("--output", default="", help="Save final canvas PNG to this path on exit")
    parser.add_argument("--version", action="version", version=f"Air Draw {config.APP_VERSION}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = config.Settings(
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height,
        camera_fps=args.fps,
        model_path=args.model,
        detection_con=args.detection_confidence,
        tracking_con=args.tracking_confidence,
        smoothing=not args.no_smoothing,
        mirror=not args.no_mirror,
        show_landmarks=args.landmarks,
        show_help=not args.no_help,
        brush_size=args.brush_size,
        eraser_size=args.eraser_size,
        max_history=args.history,
        save_dir=args.save_dir,
        use_save_dialog=not args.no_dialog,
        transparent_png=args.transparent,
        demo_mode=args.demo,
        headless=args.headless,
        max_frames=args.frames,
        output_path=args.output,
    )

    camera = DemoCamera(settings.frame_width, settings.frame_height, settings.camera_fps) \
        if settings.demo_mode else None
    tracker = DemoTracker() if settings.demo_mode else None

    app = AirDrawApp(settings, camera=camera, tracker=tracker)
    try:
        app.run()
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"\n[Air Draw] Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
