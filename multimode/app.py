"""Helmet detection web app (English / Arabic / Indonesian): image, video, camera and live CCTV modes.

Run from the repository root:
    python multimode/app.py               # http://127.0.0.1:7860
    python multimode/app.py --share       # public link (screen capture and private-network streams are disabled)
    python multimode/app.py --server      # behave like the public website (automatic on Hugging Face Spaces)

All user-visible text comes from multimode/locales/<lang>.json through i18n.t(); nothing is hardcoded here.
"""
from __future__ import annotations

import argparse
import base64
import ipaddress
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runtime  # noqa: E402  (must come before anything that imports torch: ZeroGPU needs `spaces` first)

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from helmet_core import DEFAULT_WEIGHTS, CumulativeCounter, HelmetDetector  # noqa: E402
from i18n import DEFAULT_LANG, missing_keys, norm, t  # noqa: E402
from ui_assets import (HEAD, SKELETON, THEME, card, camera_wait_card, compare_html, counter_card, empty_card, empty_compare,  # noqa: E402
                       hero_html, how_html, tip_camera, tip_cctv, tip_cctv_public, tip_live)
from video_utils import iter_analyze_video  # noqa: E402

detector: HelmetDetector | None = None

# ---- limits & safety switches (the public server uses tighter limits to stay responsive and save GPU quota)
SERVER = runtime.SERVER
MAX_SIDE = 1600 if SERVER else 2560          # larger photos are downscaled before inference
MAX_UPLOAD_MB = 50 if SERVER else 200
MAX_UPLOAD = f"{MAX_UPLOAD_MB}mb"
MAX_VIDEO_SECONDS = 30 if SERVER else 900    # hard cap per analysis so one upload cannot block the worker
MAX_LIVE_SECONDS = 30 if SERVER else 1800    # live sessions stop by themselves
VIDEO_MAX_WIDTH = 960 if SERVER else 1280
IMGSZ_CHOICES = [320, 480, 640, 960] if SERVER else [320, 480, 640, 960, 1280]
IMGSZ_IMAGE, IMGSZ_VIDEO, IMGSZ_CAMERA, IMGSZ_CCTV = (640, 480, 480, 480) if SERVER else (1280, 640, 480, 960)
STRIDE_DEFAULT = 3 if SERVER else 2
FPS_DEFAULT, FPS_MAX = (2, 4) if SERVER else (3, 10)
LIVE_CAMERA = not SERVER                     # continuous webcam streaming would use up the shared GPU quota
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
LOCAL_MODE = not SERVER       # False on the server or with --share: no screen capture, no private-network streams

# language-independent values for radio buttons (the visible labels are translated)
CAM_PHOTO, CAM_LIVE = "photo", "live"
SRC_SCREEN, SRC_URL = "screen", "url"


# =============================================================== helpers
def _limit_size(rgb, max_side: int = MAX_SIDE):
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    return rgb if s >= 1 else cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _cleanup_temp(max_age_s: int = 3600) -> None:
    """Delete old video output folders so the disk does not fill up."""
    now = time.time()
    for p in Path(tempfile.gettempdir()).glob("helmet_video_*"):
        try:
            if p.is_dir() and now - p.stat().st_mtime > max_age_s:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _check_stream_url(url: str, lang: str) -> str | None:
    """Return an error message if the URL must not be opened, else None (blocks SSRF when the app is public)."""
    u = urlparse(url)
    if u.scheme not in ("http", "https", "rtsp") or not u.hostname:
        return t(lang, "err.url_invalid")
    if LOCAL_MODE:
        return None  # trusted: the owner may use LAN cameras
    try:
        for info in socket.getaddrinfo(u.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return t(lang, "err.url_blocked")
    except OSError:
        return t(lang, "err.url_dns")
    return None


def _error_card(title: str, detail: str) -> str:
    return card("none", title, detail, [])


def _b64(rgb, max_w=1280) -> str:
    h, w = rgb.shape[:2]
    if w > max_w:
        rgb = cv2.resize(rgb, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode()


@runtime.gpu(15)
def _detect(bgr, conf, imgsz, require_bike):
    """One frame through the models. On ZeroGPU this is the only part of photo analysis that holds a GPU."""
    t0 = time.time()
    result = detector.detect(bgr, conf=conf, imgsz=int(imgsz), require_bike=require_bike)
    return result, (time.time() - t0) * 1000


@runtime.gpu(90)
def _analyze(video_path, out_dir, conf, imgsz, stride, require_bike, track, max_seconds, start_msg,
             progress=gr.Progress()):
    progress(0, desc=start_msg)
    yield from iter_analyze_video(detector, video_path, out_dir, conf=conf, imgsz=int(imgsz), stride=stride,
                         require_bike=require_bike, track=track, max_seconds=max_seconds,
                         max_width=VIDEO_MAX_WIDTH, progress=lambda p, msg: progress(p, desc=msg))


def status_text(result, lang: str, ms=None) -> str:
    ok, bad = result.count("helmet", True), result.count("no_helmet", True)
    metrics = [(t(lang, "m.no_helmet"), bad), (t(lang, "m.helmet"), ok)]
    if ms is not None:
        metrics.append((t(lang, "m.time"), int(ms), t(lang, "u.ms")))
    if result.violation:
        return card("bad", t(lang, "res.viol.title"), t(lang, "res.viol.sub", n=bad), metrics)
    if ok:
        return card("ok", t(lang, "res.ok.title"), t(lang, "res.ok.sub", n=ok), metrics)
    return card("none", t(lang, "res.none.title"), t(lang, "res.none.sub"), metrics)


def summary_rows(result, lang: str):
    return [[t(lang, f"kind.{d.kind}"), round(d.conf, 2),
             (t(lang, "yes") if d.on_bike else t(lang, "no")) if d.kind in ("helmet", "no_helmet") else "—",
             str(d.box)] for d in result.detections]


# =============================================================== mode 1: image
def run_image(image, conf, imgsz, require_bike, lang):
    lang = norm(lang)
    if image is None:
        raise gr.Error(t(lang, "err.upload_image"))
    yield None, SKELETON, empty_compare(lang), []
    image = _limit_size(image)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result, ms = _detect(bgr, conf, imgsz, require_bike)
    annotated = cv2.cvtColor(detector.draw(bgr, result), cv2.COLOR_BGR2RGB)
    yield annotated, status_text(result, lang, ms), compare_html(_b64(image), _b64(annotated), lang), summary_rows(result, lang)


# =============================================================== mode 2: video
def run_video(video_path, conf, imgsz, stride, require_bike, track, max_seconds, lang, progress=gr.Progress()):
    lang = norm(lang)
    if not video_path:
        raise gr.Error(t(lang, "err.upload_video"))
    if Path(video_path).suffix.lower() not in VIDEO_EXT:
        raise gr.Error(t(lang, "err.video_ext", exts=", ".join(sorted(VIDEO_EXT))))
    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        probe.release()
        raise gr.Error(t(lang, "err.video_open"))
    fps0 = probe.get(cv2.CAP_PROP_FPS) or 25.0
    dur = (probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps0
    probe.release()
    empty_totals = counter_card(lang) if track else counter_card(lang, None, None)  # reset at every run
    yield None, SKELETON, None, None, empty_totals
    _cleanup_temp()
    stride = min(30, max(1, int(stride or 1)))
    max_seconds = min(MAX_VIDEO_SECONDS, max(0, float(max_seconds or 0)) or MAX_VIDEO_SECONDS)
    out_dir = tempfile.mkdtemp(prefix="helmet_video_")
    try:
        stats = None
        for kind, payload in _analyze(video_path, out_dir, conf, imgsz, stride, require_bike, track, max_seconds,
                                      t(lang, "progress.start"), progress=progress):
            if kind == "done":
                stats = payload
            else:  # running totals while the video is still being analysed
                yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), counter_card(lang, *payload)
    except gr.Error:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(out_dir, ignore_errors=True)
        print("video analysis failed:", repr(e))
        raise gr.Error(t(lang, "err.video_fail", e=e if LOCAL_MODE else type(e).__name__))
    if dur > max_seconds:
        gr.Warning(t(lang, "warn.video_cut", s=int(max_seconds)))
    pct = 100 * stats["violation_frames"] / max(1, stats["analysed_frames"])
    metrics = [(t(lang, "m.duration"), round(stats["duration_s"]), t(lang, "u.s")),
               (t(lang, "m.analysed"), stats["analysed_frames"]),
               (t(lang, "m.viol_frames"), stats["violation_frames"]),
               (t(lang, "m.viol_pct"), round(pct), "%"),
               (t(lang, "m.speed"), f"{stats['processing_fps']:.1f}", t(lang, "u.fps"))]
    if stats["unique_violators"] is not None:
        metrics += [(t(lang, "m.uniq_viol"), stats["unique_violators"]), (t(lang, "m.uniq_helmet"), stats["unique_helmet"])]
    if stats["violation_frames"]:
        html = card("bad", t(lang, "vres.viol.title"), t(lang, "vres.viol.sub", pct=f"{pct:.0f}"), metrics)
    else:
        html = card("ok", t(lang, "vres.ok.title"), t(lang, "vres.ok.sub"), metrics)
    totals = counter_card(lang, stats["unique_helmet"], stats["unique_violators"])
    yield stats["video"], html, stats["snapshots"], stats["csv"], totals


# =============================================================== mode 3: camera
def run_stream(frame, conf, imgsz, require_bike, lang):
    """Photo mode: analyze one captured picture."""
    lang = norm(lang)
    if frame is None:
        yield None, camera_wait_card(lang)
        return
    yield None, SKELETON
    bgr = cv2.cvtColor(_limit_size(frame), cv2.COLOR_RGB2BGR)
    result, ms = _detect(bgr, conf, imgsz, require_bike)
    yield cv2.cvtColor(detector.draw(bgr, result), cv2.COLOR_BGR2RGB), status_text(result, lang, ms)


def run_stream_live(frame, conf, imgsz, require_bike, lang):
    """Live mode: one frame of the webcam stream. Never raises, so the stream keeps running."""
    lang = norm(lang)
    if frame is None:
        return None, camera_wait_card(lang)
    try:
        bgr = cv2.cvtColor(_limit_size(frame, 1280), cv2.COLOR_RGB2BGR)
        t0 = time.time()
        result = detector.detect(bgr, conf=conf, imgsz=int(imgsz), require_bike=require_bike)
        ms = (time.time() - t0) * 1000
        return cv2.cvtColor(detector.draw(bgr, result), cv2.COLOR_BGR2RGB), status_text(result, lang, ms)
    except Exception as e:  # noqa: BLE001
        return None, _error_card(t(lang, "err.frame_fail"), str(e)[:120])


# =============================================================== mode 4: live CCTV
def run_cctv(url, referer, conf, imgsz, require_bike, fps, lang):
    """Validate the request, then analyze an HLS/m3u8 (or RTSP/HTTP) stream. No GPU is used for refused URLs."""
    lang = norm(lang)
    url = (url or "").strip()
    bad = _check_stream_url(url, lang)
    if bad:
        yield None, _error_card(t(lang, "err.url.title"), bad), counter_card(lang)
        return
    ref = "".join(ch for ch in (referer or "") if ch.isprintable()).strip()[:300]  # no CR/LF header injection
    if ref and not ref.startswith(("http://", "https://")):
        yield None, _error_card(t(lang, "err.ref.title"), t(lang, "err.ref.detail")), counter_card(lang)
        return
    yield None, SKELETON, counter_card(lang)
    fps = min(FPS_MAX, max(1.0, float(fps or FPS_DEFAULT)))
    yield from _stream_frames(url, ref, conf, imgsz, require_bike, fps, lang)


def _ffmpeg_input_params(url: str, ref: str) -> list[str]:
    params: list[str] = []
    if url.startswith(("http://", "https://")):
        params += ["-user_agent", "Mozilla/5.0", "-rw_timeout", "10000000"]   # 10 s network timeout
        if ref:
            params += ["-headers", f"Referer: {ref}\r\n"]
        if not LOCAL_MODE:
            params += ["-max_redirects", "0"]  # a public URL must not bounce the server to an internal one
    if not LOCAL_MODE:                          # never let a remote playlist read local files
        params += ["-protocol_whitelist", "http,https,tcp,tls,crypto,rtsp,rtp,udp"]
    return params


@runtime.gpu(MAX_LIVE_SECONDS + 30 if SERVER else 60)
def _stream_frames(url, ref, conf, imgsz, require_bike, fps, lang):
    """Pull frames with ffmpeg (OpenCV's URL capture is unreliable on macOS wheels) and annotate them."""
    import imageio_ffmpeg

    det, counter = detector.new_tracking_session(), CumulativeCounter()  # fresh ids and totals for every run
    reader = imageio_ffmpeg.read_frames(url, pix_fmt="rgb24", input_params=_ffmpeg_input_params(url, ref),
                                        output_params=["-vf", f"fps={fps}"])
    t_end = time.time() + MAX_LIVE_SECONDS
    try:
        meta = next(reader)
        w, h = meta["size"]
        for raw in reader:
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            bgr = cv2.cvtColor(_limit_size(frame), cv2.COLOR_RGB2BGR)
            t0 = time.time()
            result = det.detect(bgr, conf=conf, imgsz=int(imgsz), require_bike=require_bike, track=True)
            counter.update(result)
            totals = counter_card(lang, counter.helmet, counter.no_helmet)
            ms = (time.time() - t0) * 1000
            annotated = cv2.cvtColor(det.draw(bgr, result), cv2.COLOR_BGR2RGB)
            yield annotated, status_text(result, lang, ms), totals
            if time.time() > t_end:
                yield annotated, _time_limit_card(lang), totals
                return
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        print("stream failed:", msg[-300:])
        if "403" in msg:
            detail = t(lang, "err.s403.detail" if LOCAL_MODE else "err.s403.server")
            yield None, _error_card(t(lang, "err.s403.title"), detail), gr.skip()
        else:  # raw ffmpeg output is only shown to the owner, never to public visitors
            detail = msg[-200:] if LOCAL_MODE else t(lang, "err.stream_hint")
            yield None, _error_card(t(lang, "err.stream_fail"), detail), gr.skip()
    finally:
        reader.close()


def _time_limit_card(lang: str) -> str:
    return _error_card(t(lang, "err.live_end.title"), t(lang, "err.live_end.detail", sec=MAX_LIVE_SECONDS))


def _region(full, x, y, w, h, lang):
    if full:
        return None
    x, y, w, h = (int(v or 0) for v in (x, y, w, h))
    if w < 16 or h < 16 or x < 0 or y < 0:
        raise gr.Error(t(lang, "err.region"))
    return x, y, w, h


def _need_local(lang):
    if not LOCAL_MODE:
        raise gr.Error(t(lang, "err.screen_disabled"))


def preview_screen(full, x, y, w, h, lang):
    lang = norm(lang)
    _need_local(lang)
    from screen_source import ScreenSource
    try:
        img = ScreenSource(_region(full, x, y, w, h, lang)).preview()
    except gr.Error:
        raise
    except Exception as e:  # noqa: BLE001
        raise gr.Error(t(lang, "err.screen_fail_gr", e=e))
    return cv2.cvtColor(_limit_size(img, 1600), cv2.COLOR_BGR2RGB)


def run_screen(full, x, y, w, h, conf, imgsz, require_bike, fps, lang):
    """Continuously capture a screen region (the CCTV web player) and yield annotated frames."""
    lang = norm(lang)
    _need_local(lang)
    from screen_source import ScreenSource
    try:
        src = ScreenSource(_region(full, x, y, w, h, lang))
        src.grab()
    except gr.Error:
        raise
    except Exception as e:  # noqa: BLE001
        yield None, _error_card(t(lang, "err.screen_fail.title"), t(lang, "err.screen_fail.detail", e=e)), counter_card(lang)
        return
    yield None, SKELETON, counter_card(lang)
    det, counter = detector.new_tracking_session(), CumulativeCounter()  # fresh ids and totals for every run
    period = 1.0 / max(1.0, float(fps))
    t_end = time.time() + MAX_LIVE_SECONDS
    while time.time() < t_end:  # also ends when the user presses Stop (event is cancelled)
        t0 = time.time()
        bgr = _limit_size(src.grab(), 1920)
        result = det.detect(bgr, conf=conf, imgsz=int(imgsz), require_bike=require_bike, track=True)
        counter.update(result)
        ms = (time.time() - t0) * 1000
        yield (cv2.cvtColor(det.draw(bgr, result), cv2.COLOR_BGR2RGB), status_text(result, lang, ms),
               counter_card(lang, counter.helmet, counter.no_helmet))
        time.sleep(max(0.0, period - (time.time() - t0)))
    yield None, _time_limit_card(lang), gr.skip()


def run_live(mode, full, x, y, w, h, conf, imgsz, require_bike, fps, url, referer, lang):
    if mode == SRC_SCREEN:
        yield from run_screen(full, x, y, w, h, conf, imgsz, require_bike, fps, lang)
    else:
        yield from run_cctv(url, referer, conf, imgsz, require_bike, fps, lang)


# =============================================================== UI
def build_app() -> gr.Blocks:
    L = DEFAULT_LANG          # language the page is first rendered in; the browser's choice is applied on load
    reg: list[tuple[object, dict]] = []   # (component, {property: locale key | callable(lang) -> value})

    def R(comp, **props):
        reg.append((comp, props))
        return comp

    def lbl(key: str) -> str:
        return t(L, key)

    def common_controls(default_imgsz: int, default_require_bike: bool):
        with gr.Accordion(lbl("ctl.advanced"), open=False) as acc:
            R(acc, label="ctl.advanced")
            conf = R(gr.Slider(0.10, 0.90, value=0.35, step=0.05, label=lbl("ctl.conf")), label="ctl.conf")
            imgsz = R(gr.Dropdown(IMGSZ_CHOICES, value=default_imgsz, label=lbl("ctl.imgsz")), label="ctl.imgsz")
            bike = R(gr.Checkbox(value=default_require_bike, label=lbl("ctl.bike")), label="ctl.bike")
        return conf, imgsz, bike

    model_name, n_classes = Path(detector.weights).name, len(detector.model.names)
    hero_opts = dict(server=SERVER, max_res=max(IMGSZ_CHOICES))
    footer = (lambda lg: how_html(lg, limits=(MAX_VIDEO_SECONDS, MAX_LIVE_SECONDS, MAX_UPLOAD_MB))) if SERVER else how_html
    with gr.Blocks(title=t(L, "page.title"), delete_cache=(3600, 3600)) as demo:
        lang_state = gr.State(L)
        R(gr.HTML(hero_html(model_name, n_classes, L, **hero_opts)), value=lambda lg: hero_html(model_name, n_classes, lg, **hero_opts))

        with gr.Tabs(elem_classes="ws-card"):
            # ---------------------------------------------------------- image
            with gr.Tab(lbl("tab.image")) as tab_i:
                R(tab_i, label="tab.image")
                with gr.Row(equal_height=False):
                    with gr.Column():
                        img_in = R(gr.Image(type="numpy", label=lbl("img.upload"), placeholder=lbl("img.placeholder"),
                                            sources=["upload", "clipboard"]), label="img.upload", placeholder="img.placeholder")
                        conf_i, imgsz_i, bike_i = common_controls(IMGSZ_IMAGE, True)
                        btn_i = R(gr.Button(lbl("img.analyze"), variant="primary"), value="img.analyze")
                    with gr.Column():
                        status_i = R(gr.HTML(empty_card(L)), value=empty_card)
                        cmp_i = R(gr.HTML(empty_compare(L)), value=empty_compare)
                        img_out = R(gr.Image(label=lbl("img.result_dl"), interactive=False), label="img.result_dl")
                with gr.Accordion(lbl("img.details"), open=False) as acc_d:
                    R(acc_d, label="img.details")
                    table_i = R(gr.Dataframe(headers=[lbl(k) for k in ("tbl.class", "tbl.conf", "tbl.onbike", "tbl.box")]),
                                headers=lambda lg: [t(lg, k) for k in ("tbl.class", "tbl.conf", "tbl.onbike", "tbl.box")])
                btn_i.click(run_image, [img_in, conf_i, imgsz_i, bike_i, lang_state], [img_out, status_i, cmp_i, table_i],
                            trigger_mode="once", show_progress="hidden")

            # ---------------------------------------------------------- video
            with gr.Tab(lbl("tab.video")) as tab_v:
                R(tab_v, label="tab.video")
                with gr.Row(equal_height=False):
                    with gr.Column():
                        vid_in = R(gr.Video(label=lbl("vid.upload")), label="vid.upload")
                        conf_v, imgsz_v, bike_v = common_controls(IMGSZ_VIDEO, True)
                        with gr.Accordion(lbl("vid.options"), open=False) as acc_vo:
                            R(acc_vo, label="vid.options")
                            stride = R(gr.Slider(1, 10, value=STRIDE_DEFAULT, step=1, label=lbl("vid.stride")), label="vid.stride")
                            max_s = R(gr.Number(value=0, label=lbl("vid.max")), label="vid.max")
                            track = R(gr.Checkbox(value=True, label=lbl("vid.track")), label="vid.track")
                        btn_v = R(gr.Button(lbl("vid.analyze"), variant="primary"), value="vid.analyze")
                    with gr.Column():
                        counter_v = gr.HTML(counter_card(L))
                        summary_v = R(gr.HTML(empty_card(L)), value=empty_card)
                        vid_out = R(gr.Video(label=lbl("vid.out"), interactive=False), label="vid.out")
                with gr.Accordion(lbl("vid.snaps_acc"), open=True) as acc_vs:
                    R(acc_vs, label="vid.snaps_acc")
                    gallery_v = R(gr.Gallery(label=lbl("vid.snaps"), columns=[2, 3, 4], height=260), label="vid.snaps")
                    csv_v = R(gr.File(label=lbl("vid.csv")), label="vid.csv")
                btn_v.click(run_video, [vid_in, conf_v, imgsz_v, stride, bike_v, track, max_s, lang_state],
                            [vid_out, summary_v, gallery_v, csv_v, counter_v], trigger_mode="once",
                            show_progress_on=[vid_out])  # keep the totals visible while it runs

            # ---------------------------------------------------------- camera
            with gr.Tab(lbl("tab.camera")) as tab_c:
                R(tab_c, label="tab.camera")
                cam_choices = lambda lg: [(t(lg, "cam.photo"), CAM_PHOTO), (t(lg, "cam.live"), CAM_LIVE)]  # noqa: E731
                cam_mode = R(gr.Radio(cam_choices(L), value=CAM_PHOTO, label=lbl("cam.mode"), visible=LIVE_CAMERA),
                             label="cam.mode", choices=cam_choices)
                tip_photo = R(gr.HTML(tip_camera(L)), value=tip_camera)
                tip_live_c = R(gr.HTML(tip_live(L, MAX_LIVE_SECONDS), visible=False),
                               value=lambda lg: tip_live(lg, MAX_LIVE_SECONDS))
                with gr.Row(equal_height=False):
                    with gr.Column():
                        # Photo mode: camera only (saved pictures belong to the Image tab). Browsers give camera
                        # access on localhost or https only.
                        cam = R(gr.Image(sources=["webcam"], type="numpy", label=lbl("cam.label"), elem_id="hv-cam"),
                                label="cam.label")
                        # Live mode: continuous frames from the webcam (laptop / localhost or https)
                        cam_live = R(gr.Image(sources=["webcam"], streaming=True, type="numpy", label=lbl("cam.live_label"),
                                              visible=False), label="cam.live_label")
                        conf_c, imgsz_c, bike_c = common_controls(IMGSZ_CAMERA, False)
                    with gr.Column():
                        status_c = R(gr.HTML(camera_wait_card(L)), value=camera_wait_card)
                        cam_out = R(gr.Image(label=lbl("cam.result"), interactive=False), label="cam.result")
                cam.change(run_stream, [cam, conf_c, imgsz_c, bike_c, lang_state], [cam_out, status_c],
                           concurrency_limit=1, show_progress="hidden")
                if LIVE_CAMERA:
                    cam_live.stream(run_stream_live, [cam_live, conf_c, imgsz_c, bike_c, lang_state], [cam_out, status_c],
                                    stream_every=0.25, time_limit=MAX_LIVE_SECONDS, show_progress="hidden",
                                    concurrency_limit=1)

                def on_cam_mode(mode, lang):
                    live = mode == CAM_LIVE
                    return (gr.update(visible=not live), gr.update(visible=not live), gr.update(visible=live),
                            gr.update(visible=live), None, camera_wait_card(norm(lang)))
                cam_mode.change(on_cam_mode, [cam_mode, lang_state], [cam, tip_photo, cam_live, tip_live_c, cam_out, status_c])

            # ---------------------------------------------------------- live CCTV
            with gr.Tab(lbl("tab.cctv")) as tab_t:
                R(tab_t, label="tab.cctv")
                cctv_tip = tip_cctv if LOCAL_MODE else (lambda lg: tip_cctv_public(lg, MAX_LIVE_SECONDS))
                R(gr.HTML(cctv_tip(L)), value=cctv_tip)
                src_choices = lambda lg: ([(t(lg, "cctv.src_screen"), SRC_SCREEN)] if LOCAL_MODE else []) + [(t(lg, "cctv.src_url"), SRC_URL)]  # noqa: E731
                src_mode = R(gr.Radio(src_choices(L), value=SRC_SCREEN if LOCAL_MODE else SRC_URL, label=lbl("cctv.source")),
                             label="cctv.source", choices=src_choices)
                with gr.Row(equal_height=False):
                    with gr.Column():
                        with gr.Group(visible=LOCAL_MODE) as grp_screen:
                            full_s = R(gr.Checkbox(value=True, label=lbl("cctv.full")), label="cctv.full")
                            with gr.Row():
                                x_s = R(gr.Number(value=0, label=lbl("cctv.x"), precision=0), label="cctv.x")
                                y_s = R(gr.Number(value=0, label=lbl("cctv.y"), precision=0), label="cctv.y")
                                w_s = R(gr.Number(value=1280, label=lbl("cctv.w"), precision=0), label="cctv.w")
                                h_s = R(gr.Number(value=720, label=lbl("cctv.h"), precision=0), label="cctv.h")
                            btn_prev = R(gr.Button(lbl("cctv.preview_btn"), variant="secondary"), value="cctv.preview_btn")
                            prev_img = R(gr.Image(label=lbl("cctv.preview_label"), interactive=False), label="cctv.preview_label")
                        with gr.Group(visible=not LOCAL_MODE) as grp_url:
                            url_t = R(gr.Textbox(label=lbl("cctv.url"), placeholder="https://.../index.m3u8"), label="cctv.url")
                            ref_t = R(gr.Textbox(label=lbl("cctv.ref"), placeholder="https://cctv.salatiga.go.id/"), label="cctv.ref")
                        fps_t = R(gr.Slider(1, FPS_MAX, value=FPS_DEFAULT, step=1, label=lbl("cctv.fps")), label="cctv.fps")
                        conf_t, imgsz_t, bike_t = common_controls(IMGSZ_CCTV, True)
                        with gr.Row():
                            btn_go = R(gr.Button(lbl("cctv.start"), variant="primary"), value="cctv.start")
                            btn_stop = R(gr.Button(lbl("cctv.stop"), variant="secondary"), value="cctv.stop")
                    with gr.Column():
                        counter_t = gr.HTML(counter_card(L))
                        status_t = R(gr.HTML(empty_card(L)), value=empty_card)
                        out_t = R(gr.Image(label=lbl("cctv.out"), interactive=False), label="cctv.out")
                src_mode.change(lambda m: (gr.update(visible=m == SRC_SCREEN), gr.update(visible=m != SRC_SCREEN)),
                                src_mode, [grp_screen, grp_url])
                btn_prev.click(preview_screen, [full_s, x_s, y_s, w_s, h_s, lang_state], prev_img)
                ev_live = btn_go.click(
                    run_live, [src_mode, full_s, x_s, y_s, w_s, h_s, conf_t, imgsz_t, bike_t, fps_t, url_t, ref_t, lang_state],
                    [out_t, status_t, counter_t], concurrency_limit=1, concurrency_id="cctv", trigger_mode="once",
                    show_progress_on=[out_t])
                btn_stop.click(lambda lang: _error_card(t(norm(lang), "status.stopped.title"), t(norm(lang), "status.stopped.sub")),
                               lang_state, status_t, cancels=[ev_live])

        R(gr.HTML(footer(L)), value=footer)

        # ------------------------------------------------------------ language switching
        # The header buttons (plain HTML, see ui_assets) store the choice in localStorage, then click this hidden
        # button, which re-translates every registered component. The same function runs once on page load.
        lang_box = gr.Textbox(visible=False)
        apply_btn = gr.Button("apply", elem_id="hv-apply", elem_classes="hv-hidden")
        targets = [c for c, _ in reg]

        def apply_lang(lang):
            lang = norm(lang)
            updates = [gr.update(**{p: (v(lang) if callable(v) else t(lang, v)) for p, v in props.items()})
                       for _, props in reg]
            return updates + [lang]

        counters = [counter_v, counter_t]  # translated on page load only: a language switch must not zero them

        def apply_lang_load(lang):
            out = apply_lang(lang)
            code = out[-1]
            return out[:-1] + [counter_card(code), counter_card(code)] + [code]

        js_lang = "(x) => [window.hvLang()]"
        js_ready = "() => { window.hvReady && window.hvReady(); }"
        demo.load(apply_lang_load, [lang_box], targets + counters + [lang_state], js=js_lang, show_progress="hidden").then(
            None, None, None, js=js_ready)
        apply_btn.click(apply_lang, [lang_box], targets + [lang_state], js=js_lang, show_progress="hidden").then(
            None, None, None, js=js_ready)
    return demo


def main():
    global detector, LOCAL_MODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to a YOLO .pt model")
    ap.add_argument("--device", default=None, help="cpu, 0 (first GPU), mps ... (default: auto)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--server", action="store_true", help="public website mode (automatic on Hugging Face Spaces)")
    args = ap.parse_args()
    problems = missing_keys()
    if problems:
        print("WARNING: translation files differ from English:", problems)
    LOCAL_MODE = not (args.share or SERVER)
    device = args.device or ("cuda:0" if runtime.ZERO_GPU else None)
    detector = HelmetDetector(args.weights, device)
    detector.coco  # load the second model now (fails early if the file is missing)
    print("Model classes:", detector.model.names)
    if not runtime.ZERO_GPU:  # on ZeroGPU there is no GPU until a request arrives, so nothing can be warmed up
        t0 = time.time()
        detector.warmup()
        print(f"Models warmed up in {time.time() - t0:.1f}s")
    if not LOCAL_MODE:
        print("Public mode: screen capture and private-network streams are disabled for safety.")
    if SERVER:
        print(f"Server mode (ZeroGPU={runtime.ZERO_GPU}): video <= {MAX_VIDEO_SECONDS}s, live <= {MAX_LIVE_SECONDS}s, "
              f"upload <= {MAX_UPLOAD_MB} MB")
    _cleanup_temp()
    options = dict(server_port=args.port, share=args.share, theme=THEME, head=HEAD,
                   max_file_size=MAX_UPLOAD, show_error=LOCAL_MODE)
    if SERVER:
        options.update(server_name="0.0.0.0", share=False, ssr_mode=False)
    build_app().queue(max_size=16 if SERVER else 32).launch(**options)


if __name__ == "__main__":
    main()
