"""Robust webcam handling with Windows backend selection and demo fallback."""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np


class CameraManager:
    """Opens and reads from a webcam, trying reliable Windows backends in order."""

    def __init__(self, index: int = 0, width: int = 1280,
                 height: int = 720, fps: int = 30) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: cv2.VideoCapture | None = None
        self.backend_name = "none"
        self._failures = 0
        self._max_failures = 15

    @property
    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def frame_size(self) -> tuple[int, int]:
        if not self.is_opened:
            return self.width, self.height
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
        return w, h

    def _backends(self) -> list[int]:
        if sys.platform == "win32":
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        return [cv2.CAP_ANY]

    def open(self) -> bool:
        """Try each backend until one yields a valid frame."""
        self.release()
        errors: list[str] = []

        for backend in self._backends():
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                errors.append(f"backend {backend}: could not open camera {self.index}")
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                self.cap = cap
                self.backend_name = {cv2.CAP_DSHOW: "DirectShow",
                                     cv2.CAP_MSMF: "Media Foundation",
                                     cv2.CAP_ANY: "Default"}.get(backend, str(backend))
                self._failures = 0
                return True

            errors.append(f"backend {backend}: opened but could not read a frame")
            cap.release()

        self.cap = None
        raise RuntimeError(
            f"Unable to access webcam #{self.index}. Check that it is connected "
            "and not in use by another app.\n"
            + "\n".join(errors)
            + "\nTip: try --camera 1 or --demo for camera-free demonstration mode."
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a frame; transparently attempt one reconnect on sustained failure."""
        if not self.is_opened:
            return False, None
        assert self.cap is not None

        ok, frame = self.cap.read()
        if ok and frame is not None and frame.size > 0:
            self._failures = 0
            return True, frame

        self._failures += 1
        if self._failures >= self._max_failures:
            print("[Camera] Frame stream stalled; attempting to reopen...")
            try:
                if self.open():
                    return self.read()
            except RuntimeError as exc:
                print(f"[Camera] Reconnect failed: {exc}")
            self._failures = 0
        return False, None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class DemoCamera:
    """Generates an animated background so the app can run without a webcam."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._frame_count = 0
        self.backend_name = "Demo generator"
        self._grid = self._build_background(width, height)

    @staticmethod
    def _build_background(width: int, height: int) -> np.ndarray:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        # Subtle dark slate-blue gradient
        bg = np.zeros((height, width, 3), dtype=np.float32)
        bg[:, :, 0] = 42 + 18 * (yy / max(height, 1))
        bg[:, :, 1] = 34 + 12 * (xx / max(width, 1))
        bg[:, :, 2] = 28 + 16 * (1 - yy / max(height, 1))
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        # Faint grid for depth/spatial reference
        bg[::60, :, :] = np.clip(bg[::60, :, :].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        bg[:, ::60, :] = np.clip(bg[:, ::60, :].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        return bg

    @property
    def is_opened(self) -> bool:
        return True

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.width, self.height

    def open(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        frame = self._grid.copy()
        cv2.putText(frame, "DEMO MODE - synthetic hand input", (20, self.height - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 190, 255), 1, cv2.LINE_AA)
        self._frame_count += 1
        time.sleep(1.0 / max(self.fps, 1))
        return True, frame

    def release(self) -> None:
        pass

    def __enter__(self) -> "DemoCamera":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()
