"""Assemble the folder to upload to Hugging Face Spaces.

    python multimode/deploy/prepare_space.py                      # Gradio Space (ZeroGPU)
    python multimode/deploy/prepare_space.py --docker             # Docker Space (CPU)
    python multimode/deploy/prepare_space.py --models path/to/model   # or copy them from a local model/ folder

Output: multimode/hf_space/  (README.md, requirements.txt, packages.txt or Dockerfile, .gitattributes,
multimode/, model/)
Run it again after every code change, then upload the folder.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
SRC = DEPLOY.parent                 # the multimode/ folder
OUT = SRC / "hf_space"

URLS = {"helmet_best.pt": "https://raw.githubusercontent.com/mmyjw48-web/helmet-guard/main/model/helmet_best.pt",
        "coco/yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"}
MODELS = {"helmet_best.pt": 6503274, "coco/yolov8n.pt": 6549796}       # expected size in bytes
CODE = ["app.py", "helmet_core.py", "video_utils.py", "screen_source.py", "ui_assets.py", "i18n.py", "runtime.py"]


def get_model(name: str, size: int, local: Path | None) -> Path:
    dst = OUT / "model" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.is_file() and dst.stat().st_size == size):
        if local:
            shutil.copy2(local / name, dst)
        else:
            print("downloading", URLS[name])
            urllib.request.urlretrieve(URLS[name], dst)
    if dst.stat().st_size != size:
        raise SystemExit(f"{dst}: unexpected size {dst.stat().st_size} (expected {size})")
    print(f"model ok  {name}  {size} bytes  sha256={hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=None, help="local model/ folder to copy from instead of downloading")
    ap.add_argument("--docker", action="store_true", help="make a Docker Space (CPU) instead of a ZeroGPU one")
    args = ap.parse_args()
    shutil.rmtree(OUT / "multimode", ignore_errors=True)          # always rebuild the code from the sources
    (OUT / "multimode" / "locales").mkdir(parents=True, exist_ok=True)
    for f in CODE:
        shutil.copy2(SRC / f, OUT / "multimode" / f)
    for f in (SRC / "locales").glob("*.json"):
        shutil.copy2(f, OUT / "multimode" / "locales" / f.name)
    page = (SRC.parent / "README.md").read_text(encoding="utf-8")
    page = "\n".join(l for l in page.splitlines() if "](docs/" not in l) + "\n"   # screenshots stay on GitHub
    header = "space_header_docker.yml" if args.docker else "space_header.yml"
    readme = (DEPLOY / header).read_text(encoding="utf-8") + page
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    if args.docker:
        shutil.copy2(DEPLOY / "requirements-docker.txt", OUT / "requirements.txt")
        shutil.copy2(DEPLOY / "Dockerfile", OUT / "Dockerfile")
        (OUT / "packages.txt").unlink(missing_ok=True)          # left over from the other kind of Space
    else:
        shutil.copy2(DEPLOY / "requirements.txt", OUT / "requirements.txt")
        shutil.copy2(DEPLOY / "packages.txt", OUT / "packages.txt")
        (OUT / "Dockerfile").unlink(missing_ok=True)
    (OUT / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    for name, size in MODELS.items():
        get_model(name, size, args.models)
    print("\nReady to upload:", OUT)
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            print(f"  {p.relative_to(OUT)}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
