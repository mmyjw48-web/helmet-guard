"""Grab frames from a region of the computer screen (e.g. a CCTV web player playing in a browser).

Regions are in *logical* screen points (what macOS/Windows report as screen size), measured from the
top-left of the primary monitor. On Retina displays the captured image has more pixels than points;
this class converts between the two so a selected area always matches what the user sees.
Needs: pip install mss  (+ macOS Screen Recording permission for the terminal app).
"""
from __future__ import annotations

import sys

import cv2
import numpy as np


class ScreenSource:
    def __init__(self, region=None, monitor: int = 1):
        import mss
        with mss.mss() as sct:
            self.mon = dict(sct.monitors[monitor])
        self.region = tuple(int(v) for v in region) if region else None
        if self.region and (self.region[2] <= 0 or self.region[3] <= 0):
            raise ValueError("width and height must be > 0")

    @property
    def box(self) -> dict:
        if self.region is None:
            return self.mon
        x, y, w, h = self.region
        return {"left": self.mon["left"] + x, "top": self.mon["top"] + y, "width": w, "height": h}

    def _grab(self, box) -> np.ndarray:
        import mss
        with mss.mss() as sct:  # short-lived instance: safe across worker threads
            return cv2.cvtColor(np.array(sct.grab(box)), cv2.COLOR_BGRA2BGR)

    def grab(self) -> np.ndarray:
        return self._grab(self.box)

    def full(self) -> np.ndarray:
        return self._grab(self.mon)

    def scale(self, full_img: np.ndarray) -> float:
        """pixels per logical point (2.0 on Retina)."""
        return full_img.shape[1] / self.mon["width"]

    def preview(self) -> np.ndarray:
        """Full-screen screenshot (BGR) with the capture region outlined."""
        img = self.full()
        if self.region:
            s = self.scale(img)
            x, y, w, h = (int(v * s) for v in self.region)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 99, 99), max(3, int(3 * s)))
        return img

    def pick_region(self):
        """Let the user drag a box on a screenshot (OpenCV window). Stores and returns the region."""
        img = self.full()
        s = self.scale(img)
        d = min(1.0, 1400 / img.shape[1])
        small = cv2.resize(img, None, fx=d, fy=d)
        print("Draw a box around the video player, then press ENTER (c = cancel).")
        x, y, w, h = cv2.selectROI("Select video area", small, showCrosshair=False)
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            sys.exit("No area selected.")
        self.region = tuple(int(v / d / s) for v in (x, y, w, h))
        return self.region

    # --- cv2.VideoCapture-like interface (used by realtime_cam.py)
    def isOpened(self):
        return True

    def read(self):
        return True, self.grab()

    def get(self, _prop):
        return 5

    def release(self):
        pass
