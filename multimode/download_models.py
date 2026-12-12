

"""Download the two model files into model/ and check that they are exactly the expected files.

    python multimode/download_models.py

Only needed if a file in model/ is missing or damaged.
helmet_best.pt was trained by our team (Ultralytics YOLOv8n); coco/yolov8n.pt is the official COCO-pretrained
YOLOv8n from Ultralytics. Every download is checked against a SHA-256 hash.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {   # file in model/  ->  (download URL, SHA-256)
    "helmet_best.pt": (
        "https://raw.githubusercontent.com/mmyjw48-web/helmet-guard/main/model/helmet_best.pt",
        "ac03d007cc8eeaf8bf974aa2caae030fae4e6a797426e3d4e4a6bef037daed25",
    ),
    "coco/yolov8n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt",
        "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for name, (url, expected) in MODELS.items():
        target = ROOT / "model" / name
        if target.is_file() and sha256(target) == expected:
            print(f"already there   model/{name}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        print(f"downloading     model/{name} ...")
        try:
            urllib.request.urlretrieve(url, partial)
        except OSError as e:
            sys.exit(f"Download failed: {e}\nCheck your internet connection and run the command again.")
        if sha256(partial) != expected:
            partial.unlink()
            sys.exit(f"model/{name}: the downloaded file is not the expected one. Nothing was installed.")
        partial.replace(target)
        print(f"ok              model/{name}")
    print("Models are ready.")


if __name__ == "__main__":
    main()
