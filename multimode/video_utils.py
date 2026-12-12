"""Frame-by-frame video analysis with an H.264 (browser-playable) output file."""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from helmet_core import CumulativeCounter, FrameResult, HelmetDetector


class VideoWriter:
    """Writes H.264 via imageio-ffmpeg when available, otherwise falls back to OpenCV mp4v."""

    def __init__(self, path: str, fps: float, size: tuple[int, int]):
        self.path, self.fps = path, fps
        self.w, self.h = size[0] - size[0] % 2, size[1] - size[1] % 2  # yuv420p needs even sizes
        self._gen = None
        self._cv = None
        try:
            import imageio_ffmpeg
            self._gen = imageio_ffmpeg.write_frames(
                path, (self.w, self.h), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p", macro_block_size=1,
                output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"])
            self._gen.send(None)
        except Exception:
            self._gen = None
            self._cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))

    def write(self, frame: np.ndarray):
        frame = np.ascontiguousarray(frame[: self.h, : self.w])
        if self._gen is not None:
            self._gen.send(frame)
        else:
            self._cv.write(frame)

    def close(self):
        if self._gen is not None:
            self._gen.close()
        if self._cv is not None:
            self._cv.release()


def iter_analyze_video(detector: HelmetDetector, src: str, out_dir: str, conf: float = 0.35,
                       imgsz: int = 640, stride: int = 2, require_bike: bool = True, track: bool = True,
                       max_seconds: float = 0, max_width: int = 1280,
                       progress: Callable[[float, str], None] | None = None, push_every: float = 0.5):
    """Analyse a video file. Every `stride`-th frame is run through the model; the frames in
    between reuse the last detections so the output video stays smooth.

    A generator: about every `push_every` seconds it yields ("counts", (helmet, no_helmet)) with the running
    totals of riders counted so far (they only go up), and at the end ("done", stats)."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_seconds and max_seconds > 0:
        total = min(total, int(max_seconds * fps)) if total else int(max_seconds * fps)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = str(out_dir / "annotated.mp4")
    out_csv = str(out_dir / "detections.csv")

    det = detector.new_tracking_session() if track else detector
    writer = None
    last = FrameResult()
    frame_idx = analysed = violation_frames = 0
    counter = CumulativeCounter()
    last_push = 0.0
    snapshots: list[tuple[str, np.ndarray]] = []
    last_snap_t = -10.0
    t0 = time.time()

    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as fcsv:
            log = csv.writer(fcsv)
            log.writerow(["frame", "time_s", "class", "confidence", "track_id", "on_motorcycle", "x1", "y1", "x2", "y2"])
            while True:
                ok, frame = cap.read()
                if not ok or (total and frame_idx >= total):
                    break
                if frame.shape[1] > max_width:  # keep CPU inference fast on 4K/1080p input
                    s = max_width / frame.shape[1]
                    frame = cv2.resize(frame, (max_width, int(frame.shape[0] * s)))
                if writer is None:
                    writer = VideoWriter(out_video, fps, (frame.shape[1], frame.shape[0]))

                t_s = frame_idx / fps
                if frame_idx % max(1, stride) == 0:
                    last = det.detect(frame, conf=conf, imgsz=imgsz, require_bike=require_bike, track=track)
                    analysed += 1
                    for d in last.detections:
                        log.writerow([frame_idx, f"{t_s:.2f}", d.kind, f"{d.conf:.3f}", d.track_id,
                                      int(d.on_bike), *d.box])
                    if track:
                        counter.update(last)
                    if last.violation:
                        violation_frames += 1
                    if track and time.time() - last_push >= push_every:
                        last_push = time.time()
                        yield "counts", (counter.helmet, counter.no_helmet)

                annotated = det.draw(frame, last)
                cv2.putText(annotated, f"t={t_s:5.1f}s", (10, annotated.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(annotated)

                if last.violation and t_s - last_snap_t >= 1.0 and len(snapshots) < 12 and frame_idx % max(1, stride) == 0:
                    snapshots.append((cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), f"t = {t_s:.1f}s"))  # (image, caption)
                    last_snap_t = t_s

                frame_idx += 1
                if progress and total and frame_idx % 10 == 0:
                    progress(frame_idx / total, f"frame {frame_idx}/{total}")
    finally:
        cap.release()
        if writer:
            writer.close()

    elapsed = time.time() - t0
    yield "done", {
        "video": out_video,
        "csv": out_csv,
        "snapshots": snapshots,
        "frames": frame_idx,
        "analysed_frames": analysed,
        "violation_frames": violation_frames,
        "duration_s": frame_idx / fps,
        "processing_s": elapsed,
        "processing_fps": analysed / elapsed if elapsed else 0.0,
        "unique_helmet": counter.helmet if track else None,
        "unique_violators": counter.no_helmet if track else None,
    }


def analyze_video(*args, **kwargs) -> dict:
    """Same as iter_analyze_video, but returns only the final statistics."""
    stats = None
    for kind, payload in iter_analyze_video(*args, **kwargs):
        if kind == "done":
            stats = payload
    return stats
