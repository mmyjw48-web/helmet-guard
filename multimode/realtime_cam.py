"""Low-latency real-time detection in an OpenCV window (webcam, video file or RTSP/IP camera).

Examples (from the repository root):
    python multimode/realtime_cam.py                    # default webcam (index 0)
    python multimode/realtime_cam.py --source 1         # second camera
    python multimode/realtime_cam.py --source traffic.mp4 --save out.mp4
    python multimode/realtime_cam.py --source rtsp://user:pass@192.168.1.10:554/stream
    python multimode/realtime_cam.py --source screen --require-bike --imgsz 960   # CCTV player open in a browser
Keys: q = quit, s = save a snapshot, b = toggle "require motorcycle".
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from helmet_core import DEFAULT_WEIGHTS, HelmetDetector  # noqa: E402
from video_utils import VideoWriter  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index, video path, stream URL, or 'screen'")
    ap.add_argument("--region", default=None, help="with --source screen: x,y,w,h in screen points (default: pick with mouse)")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--device", default=None)
    ap.add_argument("--require-bike", action="store_true", help="only count heads on a detected motorcycle")
    ap.add_argument("--save", default=None, help="optional output .mp4")
    ap.add_argument("--no-window", action="store_true", help="headless mode (with --save)")
    args = ap.parse_args()

    det = HelmetDetector(args.weights, args.device)
    if args.source == "screen":
        from screen_source import ScreenSource
        cap = ScreenSource(tuple(int(v) for v in args.region.split(",")) if args.region else None)
        if not args.region:
            cap.pick_region()
    else:
        src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open source {args.source!r}. Try --source 1, or check camera permissions.")

    writer, require_bike, fps_avg, n = None, args.require_bike, 0.0, 0
    snap_dir = Path("snapshots")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        result = det.detect(frame, conf=args.conf, imgsz=args.imgsz, require_bike=require_bike)
        out = det.draw(frame, result)
        fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / max(1e-6, time.time() - t)) if n else 1.0 / max(1e-6, time.time() - t)
        n += 1
        cv2.putText(out, f"{fps_avg:4.1f} FPS  bike-filter={'on' if require_bike else 'off'}",
                    (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if args.save:
            if writer is None:
                writer = VideoWriter(args.save, cap.get(cv2.CAP_PROP_FPS) or 20, (out.shape[1], out.shape[0]))
            writer.write(out)
        if not args.no_window:
            try:
                cv2.imshow("Helmet detection (q = quit)", out)
            except cv2.error:
                sys.exit("This OpenCV build has no GUI (opencv-python-headless). Fix:\n"
                         "  pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python\n"
                         "or use the web app instead: python multimode/app.py")
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                snap_dir.mkdir(exist_ok=True)
                path = snap_dir / f"snap_{int(time.time())}.jpg"
                cv2.imwrite(str(path), out)
                print("saved", path)
            if key == ord("b"):
                require_bike = not require_bike
    cap.release()
    if writer:
        writer.close()
    if not args.no_window:
        cv2.destroyAllWindows()
    print(f"frames: {n}, average speed: {fps_avg:.1f} FPS")


if __name__ == "__main__":
    main()
