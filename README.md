# Helmet Guard — Motorcycle Helmet Violation Detection

A web application that checks whether motorcycle riders are wearing helmets, from **images, video, a camera or a live CCTV stream**, with an interface in **Arabic, English and Indonesian**.

![Home page in dark mode](docs/home-dark.png)

## Team

A team project (Kelompok 3), **led by Mohammed Nasser**.

| | |
|---|---|
| **Mohammed Nasser** (team lead) | Naaim |
| Buana | Wisnu |
| Amell | Java |
| Fikri | Salsa |

## Features

| Mode | What it does |
|---|---|
| **Image** | Detects helmets and violations, with a result card, a before/after slider and a table of detections |
| **Video** | Tracks riders and returns an annotated MP4, violation snapshots and a CSV log |
| **Camera** | Takes a photo from a computer or phone; continuous live stream when run locally |
| **Live CCTV** | Analyzes an `m3u8` / `rtsp` stream; when run locally it can also watch a player on your screen |

Also: light and dark themes, a responsive layout and a language switcher with right-to-left support.

![The four modes](docs/modes.png)

## How it works

```mermaid
flowchart LR
    A[Frame] --> B[Helmet model<br/>bike, helmet, no-helmet, plate]
    A --> C[COCO model<br/>people and motorcycles]
    B --> D[Link each head<br/>to a motorcycle]
    C --> D
    D --> E{Rider without<br/>a helmet?}
    E -->|yes| F[Violation]
    E -->|no| G[No violation]
```

A head counts only when it belongs to a rider:

1. it sits on or above a motorcycle box, **or** it is in the upper half of a person who overlaps a motorcycle;
2. it is not tiny compared with that motorcycle, which filters out distant bystanders;
3. at large input sizes, a second pass at 640 px finds close motorcycles seen from the front or back.

## Tech stack

Python · PyTorch · Ultralytics YOLOv8 · ByteTrack · Gradio · OpenCV · FFmpeg · HTML/CSS/JavaScript

## Quick start

You need **Python 3.13**, Git and an internet connection. Tested on macOS (Apple Silicon); the Windows and Linux steps have not been tested yet.

### macOS / Linux

```bash
git clone https://github.com/mmyjw48-web/helmet-guard.git helmet-guard
cd helmet-guard
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r multimode/requirements.txt
python multimode/app.py
```

### Windows (PowerShell)

```powershell
git clone https://github.com/mmyjw48-web/helmet-guard.git helmet-guard
cd helmet-guard
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r multimode/requirements.txt
python multimode/app.py
```

Then open <http://127.0.0.1:7860>. The installation downloads large libraries and may take several minutes. The model files are in `model/`; if one is missing or damaged, run `python multimode/download_models.py`.

| Option | Meaning |
|---|---|
| `--share` | Temporary public link (screen capture and private-network streams are disabled) |
| `--server` | Behave like a public website, with tighter limits |
| `--port 7861` | Use another port |
| `--device mps` | Choose the device (`cpu`, `mps`, `0`) |
| `--weights best.pt` | Use another model |

There is also a lightweight desktop window: `python multimode/realtime_cam.py`.

## Project structure

```
multimode/
├── app.py               web application
├── helmet_core.py       detection and violation logic
├── video_utils.py       video analysis and tracking
├── screen_source.py     screen capture (local only)
├── realtime_cam.py      desktop window
├── ui_assets.py         design and motion
├── i18n.py, locales/    translations
├── runtime.py           server mode
├── download_models.py   restores the model files
└── deploy/              Hugging Face Spaces scripts
```

## Deployment

`python multimode/deploy/prepare_space.py` builds a folder for a Hugging Face Space (ZeroGPU); add `--docker` for a Docker Space on CPU. It contains the model weights: our own helmet model and the Ultralytics COCO model. Check the licenses in Acknowledgements before publishing.

## Limitations

- Hoods and beanies can be mistaken for helmets.
- Small, distant heads in CCTV views reduce accuracy, and riders can be missed when their motorcycle is not detected.
- Some CCTV streams only allow their own web player (HTTP 403).
- Labels drawn on result images are in English.
- This is an educational prototype. It must not be used to issue penalties without human review.

## Privacy

Do not publish images or clips that show recognizable faces or number plates.

## Acknowledgements

Helmet model: trained by our team with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), starting from the official `yolov8n.pt`, on the Roboflow Universe dataset [Helmet and Number Plate Detection for Motorbike Safety](https://universe.roboflow.com/helmet-and-number-plate-detection-project/helmet-and-number-plate-detection-for-motorbike-safety-iityz) by Helmet and Number Plate Detection Project (version 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Changes we made: polygon annotations were converted to bounding boxes. · COCO model: official YOLOv8n from Ultralytics.
