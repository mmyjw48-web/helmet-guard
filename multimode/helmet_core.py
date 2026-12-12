"""Shared detection logic for the three input modes (image, video, live camera).

Works with the repository's model (model/helmet_best.pt: bike, helmet, no-helmet, number-plate)
and with most other helmet models, because class names are normalised (e.g. "With Helmet",
"No_Helmet", "without helmet" are all understood).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

# Load .pt files with torch's restricted unpickler (no arbitrary code execution from weights).
os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "model" / "helmet_best.pt"
# COCO model used only to find motorcycles/people for the rider check (same idea as the original repo).
_LOCAL_COCO = PROJECT_ROOT / "model" / "coco" / "yolov8n.pt"
DEFAULT_COCO = str(_LOCAL_COCO) if _LOCAL_COCO.is_file() else "yolov8n.pt"  # downloads from Ultralytics if missing
COCO_PERSON, COCO_MOTORCYCLE = 0, 3
# Second look for close riders: yolov8n was trained at 640 and often misses a large motorcycle seen from the
# front or back at 960-1280 px. Only large boxes are taken from this pass, so small parked bikes are not added.
CLOSE_IMGSZ, CLOSE_CONF, CLOSE_MIN_HEIGHT = 640, 0.20, 0.18   # min height = share of the frame height
# A rider's head is not tiny next to the motorcycle; far-away bystanders behind a close motorcycle are.
MIN_HEAD_TO_BIKE = 0.12        # head height as a share of the motorcycle height

# One lock for all inference: the web app serves several modes at once and YOLO models are not thread-safe.
_INFER_LOCK = threading.RLock()

# BGR colours
COLORS = {
    "helmet": (60, 180, 75),
    "no_helmet": (40, 40, 230),
    "bike": (230, 160, 40),
    "plate": (0, 200, 230),
    "unverified": (150, 150, 150),
}
LABELS = {"helmet": "Helmet", "no_helmet": "NO HELMET", "bike": "Motorcycle", "plate": "Plate"}


def canonical(name: str) -> str | None:
    """Map a model's class name to one of: helmet, no_helmet, bike, plate (or None)."""
    n = name.lower().replace("_", " ").replace("-", " ").strip()
    if any(k in n for k in ("no helmet", "without helmet", "nohelmet", "without")):
        return "no_helmet"
    if "helmet" in n:
        return "helmet"
    if any(k in n for k in ("bike", "motor", "rider")):
        return "bike"
    if "plate" in n:
        return "plate"
    return None


@dataclass
class Detection:
    kind: str                 # helmet | no_helmet | bike | plate
    conf: float
    box: tuple[int, int, int, int]
    track_id: int | None = None
    on_bike: bool = False     # head associated with a detected motorcycle


@dataclass
class FrameResult:
    detections: list[Detection] = field(default_factory=list)
    violation: bool = False

    def count(self, kind: str, only_on_bike: bool = False) -> int:
        return sum(1 for d in self.detections if d.kind == kind and (d.on_bike or not only_on_bike))


class CumulativeCounter:
    """Running totals of riders that only ever go up (unlike the per-frame counts, which fall to 0 when the
    rider leaves the picture).

    A rider is a head on a motorcycle that has a tracker id. Each rider is counted once, in the first category
    (helmet / no_helmet) that was seen in `confirm` analysed frames, so a one-frame flicker is not counted.
    A counted rider is never moved to the other category, so neither total can decrease.
    Call `update()` once per analysed frame, with a result produced with tracking on."""

    def __init__(self, confirm: int = 2):
        self.confirm = max(1, int(confirm))
        self.helmet = 0
        self.no_helmet = 0
        self._seen: dict[tuple[int, str], int] = {}
        self._counted: set[int] = set()

    def update(self, result: FrameResult) -> None:
        for d in result.detections:
            if d.kind not in ("helmet", "no_helmet") or not d.on_bike or d.track_id is None:
                continue
            if d.track_id in self._counted:
                continue
            key = (d.track_id, d.kind)
            self._seen[key] = self._seen.get(key, 0) + 1
            if self._seen[key] < self.confirm:
                continue
            self._counted.add(d.track_id)
            self._seen.pop((d.track_id, "helmet"), None)
            self._seen.pop((d.track_id, "no_helmet"), None)
            if d.kind == "helmet":
                self.helmet += 1
            else:
                self.no_helmet += 1


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _overlap_ratio(a, b) -> float:
    """Fraction of box a covered by box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


class HelmetDetector:
    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, device: str | None = None,
                 coco_weights: str | None = DEFAULT_COCO):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}\nRun: python multimode/download_models.py")
        self.weights = weights
        self.device = device
        self.coco_weights = coco_weights
        self.model = YOLO(str(weights))
        self.kind_of = {i: canonical(n) for i, n in self.model.names.items()}
        self._coco = None

    @property
    def coco(self):
        if self._coco is None and self.coco_weights:
            with _INFER_LOCK:
                if self._coco is None:
                    self._coco = YOLO(self.coco_weights)
        return self._coco

    def warmup(self, imgsz: int = 640) -> None:
        """Load both models and run one dummy frame so the first real request is fast."""
        self.detect(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, require_bike=True)

    def new_tracking_session(self) -> "HelmetDetector":
        """Fresh helmet-model instance so tracking IDs restart for each video (COCO model is shared)."""
        fresh = HelmetDetector(self.weights, self.device, self.coco_weights)
        fresh._coco = self._coco
        return fresh

    # ------------------------------------------------------------------ inference
    def detect(self, frame_bgr: np.ndarray, conf: float = 0.35, imgsz: int = 640,
               require_bike: bool = True, track: bool = False) -> FrameResult:
        kwargs = dict(conf=conf, imgsz=imgsz, verbose=False)
        if self.device:
            kwargs["device"] = self.device
        with _INFER_LOCK:
            if track:
                res = self.model.track(frame_bgr, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
            else:
                res = self.model.predict(frame_bgr, **kwargs)[0]

            dets: list[Detection] = []
            boxes = res.boxes
            if boxes is not None and len(boxes):
                ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
                for xyxy, c, k, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids):
                    kind = self.kind_of.get(k)
                    if kind:
                        dets.append(Detection(kind, float(c), tuple(int(v) for v in xyxy), tid))

            persons = []
            if require_bike and self.coco is not None:
                ckw = dict(conf=0.25, imgsz=imgsz, classes=[COCO_PERSON, COCO_MOTORCYCLE], verbose=False)
                if self.device:
                    ckw["device"] = self.device
                cres = self.coco.predict(frame_bgr, **ckw)[0]
                own_bikes = [d.box for d in dets if d.kind == "bike"]
                for xyxy, c, k in zip(cres.boxes.xyxy.tolist(), cres.boxes.conf.tolist(), cres.boxes.cls.int().tolist()):
                    box = tuple(int(v) for v in xyxy)
                    if k == COCO_PERSON:
                        persons.append(box)
                    elif all(_iou(box, b) < 0.5 for b in own_bikes):  # add motorcycles the helmet model missed
                        dets.append(Detection("bike", float(c), box))
                if imgsz > CLOSE_IMGSZ:
                    ckw.update(imgsz=CLOSE_IMGSZ, conf=CLOSE_CONF, classes=[COCO_MOTORCYCLE])
                    near = self.coco.predict(frame_bgr, **ckw)[0]
                    bikes_now = [d.box for d in dets if d.kind == "bike"]
                    for xyxy, c in zip(near.boxes.xyxy.tolist(), near.boxes.conf.tolist()):
                        box = tuple(int(v) for v in xyxy)
                        large = box[3] - box[1] >= CLOSE_MIN_HEIGHT * frame_bgr.shape[0]
                        if large and all(_iou(box, b) < 0.5 for b in bikes_now):
                            dets.append(Detection("bike", float(c), box))
                            bikes_now.append(box)
        return self._associate(dets, persons, require_bike)

    @staticmethod
    def _associate(dets: list[Detection], persons: list, require_bike: bool) -> FrameResult:
        """A head counts when it belongs to a rider/passenger: it sits on/above a motorcycle box,
        or it lies inside a person box that overlaps a motorcycle."""
        bikes = [d.box for d in dets if d.kind == "bike"]
        for d in dets:
            if d.kind not in ("helmet", "no_helmet"):
                continue
            if not require_bike:
                d.on_bike = True
                continue
            cx = (d.box[0] + d.box[2]) / 2
            cy = (d.box[1] + d.box[3]) / 2
            fits = [b for b in bikes if d.box[3] - d.box[1] >= MIN_HEAD_TO_BIKE * (b[3] - b[1])]
            # a close motorcycle only claims heads that are large enough; other motorcycles are unaffected
            for x1, y1, x2, y2 in fits:
                w, h = x2 - x1, y2 - y1
                if x1 - 0.2 * w <= cx <= x2 + 0.2 * w and y1 - 1.0 * h <= cy <= y2:
                    d.on_bike = True
                    break
            if not d.on_bike:
                riders = [p for p in persons if any(_overlap_ratio(p, b) > 0.15 for b in fits)]
                d.on_bike = any(p[0] <= cx <= p[2] and p[1] <= cy <= p[1] + 0.5 * (p[3] - p[1]) for p in riders)
        violation = any(d.kind == "no_helmet" and d.on_bike for d in dets)
        return FrameResult(dets, violation)

    # ------------------------------------------------------------------ drawing
    @staticmethod
    def draw(frame_bgr: np.ndarray, result: FrameResult, banner: bool = True) -> np.ndarray:
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        thick = max(2, round(min(h, w) / 400))
        scale = max(0.45, min(h, w) / 1100)
        for d in result.detections:
            kind = d.kind if (d.on_bike or d.kind in ("bike", "plate")) else "unverified"
            color = COLORS[kind]
            x1, y1, x2, y2 = d.box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
            text = f"{LABELS[d.kind]} {d.conf:.2f}"
            if d.track_id is not None and d.kind in ("helmet", "no_helmet"):
                text = f"#{d.track_id} " + text
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
            cv2.putText(out, text, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if banner:
            n_ok = result.count("helmet", True)
            n_bad = result.count("no_helmet", True)
            msg = "VIOLATION" if result.violation else "OK"
            color = COLORS["no_helmet"] if result.violation else COLORS["helmet"]
            text = f"{msg} | helmet: {n_ok}  no-helmet: {n_bad}"
            fs = scale * 1.1
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            if tw > 0.6 * w:  # shrink to fit narrow (e.g. portrait) frames
                fs *= 0.6 * w / tw
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            bh = int(34 * max(fs, 0.4) / 0.66)
            cv2.rectangle(out, (0, 0), (w, bh), color, -1)
            # centred so UI label badges / toolbar icons in the corners don't hide it
            cv2.putText(out, text, ((w - tw) // 2, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), 2, cv2.LINE_AA)
        return out
