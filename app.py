"""
YT Clipper - High-quality 9:16 Shorts generator with:
  - Hinglish (Roman Hindi) auto-captions with multi-colour word highlight combos (NO background box!)
  - Live incremental clip delivery (each clip shows & plays as soon as it finishes rendering)
  - Full custom Start / End / Duration controls + Auto Clips mode
  - Aspect-safe 1080x1920 H.264 CRF 18 + synced 48kHz stereo AAC audio
  - Render.com cloud deployment ready (Dockerfile + render.yaml + /healthz)
"""
import gc
import glob
import hashlib
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import zipfile

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from flask import Flask, jsonify, request, send_from_directory
import yt_dlp

from hinglish import to_hinglish
from highlights import find_best_highlights

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "outputs")
CACHE_DIR = os.path.join(OUT_DIR, "_cache")
FONTS_DIR = os.path.join(BASE, "fonts")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
IS_RENDER = bool(os.environ.get("RENDER"))
MAX_CACHE_BYTES = 800 * 1024 * 1024  # 800 MB cap so disk never fills up
MAX_CACHE_FILES = 2
_hw_encoder = None
_hw_lock = threading.Lock()

app = Flask(__name__, static_folder=os.path.join(BASE, "static"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB direct upload cap

JOBS = {}
JOBS_LOCK = threading.Lock()
PIPE_LOCK = threading.Lock()
ACTIVE_PROCS = {}
PROCS_LOCK = threading.Lock()
_model = None
_model_name = None
_model_lock = threading.Lock()

YT_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
CLIP_NAME_RE = re.compile(r"^clip_\d{1,3}\.mp4$")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
UPLOAD_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
BGM_EXTS = {".mp3", ".m4a", ".wav", ".ogg", ".aac"}
LOGO_EXTS = {".png", ".webp", ".jpg", ".jpeg"}

QUALITY_PRESETS = {
    "ultra": {"height": 1440, "crf": "17", "preset": "faster", "audio_br": "256k"},
    "high": {"height": 1080, "crf": "19", "preset": "veryfast", "audio_br": "192k"},
    "balanced": {"height": 1080, "crf": "21", "preset": "veryfast", "audio_br": "160k"},
    "fast": {"height": 720, "crf": "22", "preset": "superfast", "audio_br": "128k"},
}

COLOUR_COMBOS = {
    "white_yellow": {"base": "#ffffff", "accent": "#ffd60a"},
    "white_green": {"base": "#ffffff", "accent": "#34d399"},
    "white_cyan": {"base": "#ffffff", "accent": "#22d3ee"},
    "white_pink": {"base": "#ffffff", "accent": "#ff4d8d"},
    "yellow_white": {"base": "#ffd60a", "accent": "#ffffff"},
    "cyan_pink": {"base": "#22d3ee", "accent": "#ff4d8d"},
    "rainbow": {"base": "#ffffff", "accent": "#ffd60a", "palette": [
        "#ffd60a", "#22d3ee", "#34d399", "#ff4d8d", "#c084fc",
    ]},
}

ANIM_PRESETS = {
    "pop", "word_pop", "fade_slide", "glow_pulse", "typewriter", "wave",
    "zoom_blur", "shake", "stretch", "underline", "color_flash", "drop_in",
    "glitch", "blur_in", "flip_x", "flip_y", "elastic", "fade_pop",
    "tracking", "heartbeat", "tilt_slam", "rainbow_wave", "outline_pop", "spotlight",
}

ALLOWED_MODELS = {"tiny", "base", "small", "medium"}
MAX_JOB_AGE_SEC = 24 * 3600  # auto-delete ALL old clips, downloads, uploads after 1 day (24h)
MAX_TOTAL_OUTPUT_BYTES = 1500 * 1024 * 1024  # hard 1.5 GB cap so local PC NEVER fills up!


# ---------------------------------------------------------------- helpers

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def valid_url(url):
    u = (url or "").strip()
    if not u:
        return False
    try:
        p = urllib.parse.urlparse(u)
        return p.scheme in ("http", "https") and bool(p.netloc)
    except ValueError:
        return False


def is_youtube_url(url):
    return bool(YT_RE.search(url or ""))


def is_safe_public_url(url):
    """Blocks loopback, private, link-local, and metadata IPs (SSRF protection)."""
    try:
        p = urllib.parse.urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                return False
        return bool(infos)
    except (ValueError, socket.gaierror, OSError):
        return False


def to_direct_media_url(url):
    """Converts Google Drive / Dropbox share URLs or direct video URLs -> direct download URL or None."""
    u = (url or "").strip()
    # Google Drive share link
    gd = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?.*id=)([A-Za-z0-9_-]{15,})", u)
    if gd:
        return f"https://drive.google.com/uc?export=download&id={gd.group(1)}"
    # Dropbox share link
    if "dropbox.com/" in u:
        parsed = urllib.parse.urlparse(u)
        qs = urllib.parse.parse_qs(parsed.query)
        qs["dl"] = ["1"]
        return urllib.parse.urlunparse(parsed._replace(query=urllib.parse.urlencode(qs, doseq=True)))
    # Direct video file link
    path_low = urllib.parse.urlparse(u).path.lower()
    if any(path_low.endswith(ext) for ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v")):
        return u
    return None


def download_direct_url(url, job_dir, job_id):
    """Streams a direct MP4 / Google Drive / Dropbox video URL safely (max 500MB)."""
    if not is_safe_public_url(url):
        raise RuntimeError("Ye URL secure/public nahi hai. Sirf public video link use karo.")
    max_bytes = 500 * 1024 * 1024
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 YT-Clipper/1.0"})
    out_path = os.path.join(job_dir, "source.mp4")

    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        if not is_safe_public_url(final_url):
            raise RuntimeError("Redirect target blocked for security.")
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise RuntimeError(
                "Ye link direct video file nahi hai (Google Drive mein file 'Anyone with the link' public honi chahiye, ya Upload File use karo)."
            )
        total = int(resp.headers.get("Content-Length") or 0)
        if total > max_bytes:
            raise RuntimeError("Video 500 MB se badi hai — chhoti video ya Upload File use karo.")

        got = 0
        with open(out_path, "wb") as f:
            while True:
                if is_cancelled(job_id):
                    raise RuntimeError("Job cancel kar diya gaya.")
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                got += len(chunk)
                if got > max_bytes:
                    raise RuntimeError("Video 500 MB limit cross kar gayi.")
                f.write(chunk)
                if total > 0:
                    pct = int(clamp((got / total) * 100, 0, 100))
                    update_job(
                        job_id,
                        status="downloading",
                        progress=5 + int(pct * 0.30),
                        message=f"Direct link se download ho raha hai... {pct}%",
                    )

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError("Downloaded file empty mili.")
    media = probe_media(out_path)
    if media["duration"] <= 0 or media["width"] <= 0:
        raise RuntimeError("Ye URL valid video file nahi hai.")
    return out_path, media["duration"], media


def normalize_yt_url(url):
    m = YT_RE.search(url or "")
    if not m:
        return (url or "").strip()
    return f"https://www.youtube.com/watch?v={m.group(1)}"


def parse_time_sec(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if val >= 0 else None
    s = str(val).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if any(n < 0 for n in nums):
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def fmt_time(sec):
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def hex_to_ass(hex_color, alpha=0):
    c = (hex_color or "").strip()
    if not HEX_RE.match(c):
        c = "#ffffff"
    r, g, b = c[1:3], c[3:5], c[5:7]
    return f"&H{alpha:02X}{b.upper()}{g.upper()}{r.upper()}"


def hex_to_ass_bgr(hex_color):
    """Inline ASS \\c tag format: &HBBGGRR& (no alpha)."""
    c = (hex_color or "").strip()
    if not HEX_RE.match(c):
        c = "#ffd60a"
    r, g, b = c[1:3], c[3:5], c[5:7]
    return f"&H{b.upper()}{g.upper()}{r.upper()}&"


def ass_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def safe_font(name, script="hinglish"):
    cleaned = re.sub(r"[\r\n,;{}]", " ", (name or "")).strip()
    if script == "hindi":
        # Avoid broken dotted circles when Devanagari is rendered with Latin-only fonts
        if not cleaned or cleaned.lower() in ("arial black", "impact", "arial", "verdana"):
            return "Nirmala UI" if os.name == "nt" else "Noto Sans Devanagari"
    return cleaned or "Arial Black"


def clean_ass_text(text):
    return (
        (text or "")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\\", "/")
        .replace("{", "(")
        .replace("}", ")")
        .strip()
    )


def detect_js_runtimes():
    """Returns yt-dlp js_runtimes config for whichever official JS runtime is available."""
    runtimes = {}
    if shutil.which("deno"):
        runtimes["deno"] = {}
    elif shutil.which("node"):
        runtimes["node"] = {}
    return runtimes


def friendly_yt_error(exc):
    msg = str(exc or "")
    low = msg.lower()
    if "failed to extract any player response" in low:
        return "YouTube ne is video player response ko block kar diya (cloud server IP par aksar hota hai). 'Upload Video' tab se video file directly upload karo ya local app (http://127.0.0.1:5000) use karo."
    if "403" in low or "forbidden" in low:
        return "YouTube ne download temporarily block kiya (HTTP 403). Dobara try karo ya 'Upload Video' tab use karo."
    if "private video" in low:
        return "Ye video private hai, download nahi ho sakti."
    if "unavailable" in low or "removed" in low:
        return "Ye video available nahi hai ya delete ho chuki hai."
    if "sign in" in low or "age-restricted" in low or "age gate" in low or "confirm you're not a bot" in low:
        return "YouTube verification / login maang raha hai is server IP par. 'Upload Video' tab se file upload karke instant clip banao!"
    if "live" in low and "ended" not in low:
        return "Live stream abhi chal rahi hai; stream khatam hone ke baad clip banao."
    if "timed out" in low or "connection" in low or "network" in low:
        return "Internet connection slow ya break ho gaya. Dobara try karo."
    return f"Video download error: {msg.splitlines()[-1][:220]}" if msg else "Video download nahi ho paya."


def register_proc(job_id, proc):
    if not job_id or proc is None:
        return
    with PROCS_LOCK:
        ACTIVE_PROCS.setdefault(job_id, set()).add(proc)


def unregister_proc(job_id, proc):
    if not job_id or proc is None:
        return
    with PROCS_LOCK:
        s = ACTIVE_PROCS.get(job_id)
        if s:
            s.discard(proc)
            if not s:
                ACTIVE_PROCS.pop(job_id, None)


def kill_job_procs(job_id):
    with PROCS_LOCK:
        procs = list(ACTIVE_PROCS.pop(job_id, set()))
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        try:
            p.wait(timeout=0.5)
        except Exception:  # noqa: BLE001
            pass


def acquire_pipe_lock(job_id):
    while True:
        if is_cancelled(job_id):
            return False
        if PIPE_LOCK.acquire(timeout=0.15):
            if is_cancelled(job_id):
                PIPE_LOCK.release()
                return False
            return True


def is_cancelled(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return bool(job and job.get("cancel_requested"))


def update_job(job_id, **kw):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        # Never let an unwinding cancelled job overwrite "cancelled" status
        if job.get("cancel_requested") and kw.get("status") not in (None, "cancelled"):
            return
        if job.get("cancel_requested") and "status" not in kw:
            return
        job.update(kw)


def update_slot(job_id, idx, **kw):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for slot in job.get("slots", []):
            if slot["index"] == idx:
                slot.update(kw)
                break


def _dir_size(path):
    total = 0
    if not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _active_job_ids():
    with JOBS_LOCK:
        return {jid for jid, j in JOBS.items() if j.get("status") not in ("done", "error", "cancelled")}


def _delete_job_and_source(job_id, remove_source=True):
    """Deletes a job folder AND (optionally) its uploaded/cached downloaded source videos."""
    freed = 0
    job_dir = os.path.join(OUT_DIR, job_id)
    upload_ids = set()
    urls = set()
    if os.path.isdir(job_dir) and remove_source:
        for fn in glob.glob(os.path.join(job_dir, "meta_*.json")):
            try:
                with open(fn, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("upload_id"):
                    upload_ids.add(meta["upload_id"])
                if meta.get("url"):
                    urls.add((meta["url"], meta.get("quality") or "high"))
            except Exception:  # noqa: BLE001
                pass
    if os.path.isdir(job_dir):
        freed += _dir_size(job_dir)
        shutil.rmtree(job_dir, ignore_errors=True)
    with JOBS_LOCK:
        JOBS.pop(job_id, None)
    if remove_source:
        for uid in upload_ids:
            if JOB_ID_RE.match(uid):
                ud = os.path.join(OUT_DIR, f"up_{uid}")
                if os.path.isdir(ud):
                    freed += _dir_size(ud)
                    shutil.rmtree(ud, ignore_errors=True)
        for u, q in urls:
            try:
                ck = cache_key(u, q)
                cp = os.path.join(CACHE_DIR, f"{ck}.mp4")
                if os.path.isfile(cp):
                    freed += os.path.getsize(cp)
                    os.remove(cp)
            except Exception:  # noqa: BLE001
                pass
    return freed


def prune_old_jobs():
    now = time.time()
    active = _active_job_ids()
    with JOBS_LOCK:
        for jid, j in list(JOBS.items()):
            if now - j.get("created_at", now) > MAX_JOB_AGE_SEC and j.get("status") in ("done", "error", "cancelled"):
                JOBS.pop(jid, None)
    # Sweep ALL on-disk folders older than 24h (even ones created before a server restart!)
    if os.path.isdir(OUT_DIR):
        for name in os.listdir(OUT_DIR):
            if name in active or name in ("_cache", "_sfx_hook.wav"):
                continue
            full = os.path.join(OUT_DIR, name)
            try:
                age = now - os.path.getmtime(full)
                if os.path.isdir(full):
                    if JOB_ID_RE.match(name) and age > MAX_JOB_AGE_SEC:
                        shutil.rmtree(full, ignore_errors=True)
                    elif name.startswith(("up_", "bgm_", "logo_")) and age > MAX_JOB_AGE_SEC:
                        shutil.rmtree(full, ignore_errors=True)
            except OSError:
                pass
    # Also prune downloaded _cache/* files older than 24h / over size cap
    if os.path.isdir(CACHE_DIR):
        for name in os.listdir(CACHE_DIR):
            fp = os.path.join(CACHE_DIR, name)
            try:
                if os.path.isfile(fp) and now - os.path.getmtime(fp) > MAX_JOB_AGE_SEC:
                    os.remove(fp)
            except OSError:
                pass
    prune_cache()

    # Hard total disk cap (1.5 GB): if still over limit, delete oldest non-active folders first!
    if os.path.isdir(OUT_DIR):
        entries = []
        total_sz = 0
        for name in os.listdir(OUT_DIR):
            if name in active or name == "_sfx_hook.wav":
                continue
            full = os.path.join(OUT_DIR, name)
            if name == "_cache" and os.path.isdir(full):
                for fn in os.listdir(full):
                    fp = os.path.join(full, fn)
                    if os.path.isfile(fp):
                        sz = os.path.getsize(fp)
                        total_sz += sz
                        entries.append((os.path.getmtime(fp), sz, fp, False))
            elif os.path.isdir(full) and (JOB_ID_RE.match(name) or name.startswith(("up_", "bgm_", "logo_"))):
                sz = _dir_size(full)
                total_sz += sz
                entries.append((os.path.getmtime(full), sz, full, True))
        if total_sz > MAX_TOTAL_OUTPUT_BYTES:
            entries.sort(key=lambda x: x[0])  # oldest first
            for _mt, sz, path, is_dir in entries:
                if total_sz <= MAX_TOTAL_OUTPUT_BYTES:
                    break
                try:
                    if is_dir:
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.remove(path)
                    total_sz -= sz
                except OSError:
                    pass


def _start_auto_cleanup_daemon():
    """Runs 24h disk cleanup immediately on startup and every 30 minutes automatically."""
    def _loop():
        while True:
            try:
                prune_old_jobs()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1800)
    threading.Thread(target=_loop, daemon=True).start()


_start_auto_cleanup_daemon()


def default_model_name():
    if IS_RENDER:
        env = (os.environ.get("WHISPER_MODEL") or "tiny").strip().lower()
        return env if env in ("tiny", "base") else "tiny"
    env = (os.environ.get("WHISPER_MODEL") or "").strip().lower()
    if env in ALLOWED_MODELS:
        return env
    return "small"


def detect_hw_encoder():
    """Probes fast H.264 hardware encoders once at startup (nvenc/qsv/amf -> libx264)."""
    global _hw_encoder
    with _hw_lock:
        if _hw_encoder is not None:
            return _hw_encoder
        if IS_RENDER:
            _hw_encoder = "libx264"
            return _hw_encoder
        for enc in ("h264_nvenc", "h264_qsv", "h264_amf"):
            try:
                res = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                     "-i", "color=c=black:s=640x360:d=0.3", "-c:v", enc, "-f", "null", "-"],
                    capture_output=True, timeout=8, check=False,
                )
                if res.returncode == 0:
                    _hw_encoder = enc
                    return _hw_encoder
            except Exception:  # noqa: BLE001
                pass
        _hw_encoder = "libx264"
        return _hw_encoder


def prune_cache():
    """Keeps source cache tiny (<= 2 files, <= 800 MB, <= 24h)."""
    if not os.path.isdir(CACHE_DIR):
        return
    entries = []
    now = time.time()
    for name in os.listdir(CACHE_DIR):
        p = os.path.join(CACHE_DIR, name)
        if not os.path.isfile(p):
            continue
        try:
            st = os.stat(p)
            if now - st.st_mtime > 86400:
                os.remove(p)
                continue
            entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            pass
    entries.sort(reverse=True)  # newest first
    total = 0
    for idx, (_mt, sz, p) in enumerate(entries):
        if idx >= MAX_CACHE_FILES or total + sz > MAX_CACHE_BYTES:
            try:
                os.remove(p)
            except OSError:
                pass
        else:
            total += sz


def cache_key_for(url, quality_key):
    m = YT_RE.search(url or "")
    tag = m.group(1) if m else hashlib.sha1((url or "").strip().encode("utf-8")).hexdigest()[:16]
    return f"{tag}_{quality_key}"


def get_cached_video(url, quality_key):
    if IS_RENDER:
        return None
    ck = cache_key_for(url, quality_key)
    p = os.path.join(CACHE_DIR, f"{ck}.mp4")
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        try:
            os.utime(p, None)  # mark recently used
        except OSError:
            pass
        return p
    return None


def store_cached_video(src_path, url, quality_key):
    if IS_RENDER or not src_path or not os.path.isfile(src_path):
        return src_path
    try:
        prune_cache()
        if os.path.getsize(src_path) > MAX_CACHE_BYTES // 2:
            return src_path
        ck = cache_key_for(url, quality_key)
        dst = os.path.join(CACHE_DIR, f"{ck}.mp4")
        if os.path.abspath(src_path) != os.path.abspath(dst):
            shutil.copy2(src_path, dst)
        if os.path.isfile(dst):
            os.utime(dst, None)
        prune_cache()
        return dst if os.path.isfile(dst) else src_path
    except OSError:
        return src_path


def get_model(requested=None, job_id=None):
    global _model, _model_name
    size = (requested or default_model_name()).strip().lower()
    if IS_RENDER and size not in ("tiny", "base"):
        size = "tiny"  # Prevent 512MB OOM crash on Render Free Tier
    if size not in ALLOWED_MODELS:
        size = default_model_name()
    with _model_lock:
        if _model is None or _model_name != size:
            if job_id:
                update_job(
                    job_id,
                    status="loading_model",
                    message=f"Speech model '{size}' load ho raha hai...",
                )
            from faster_whisper import WhisperModel  # lazy import saves ~120MB RAM on boot!
            if IS_RENDER:
                _model = WhisperModel(
                    size, device="cpu", compute_type="int8",
                    cpu_threads=1, num_workers=1,
                )
            else:
                # Half logical threads = exact physical cores (avoids OpenMP spinlock: 28s -> 5.3s!)
                threads = max(2, min(6, (os.cpu_count() or 4) // 2))
                _model = WhisperModel(
                    size, device="cpu", compute_type="int8",
                    cpu_threads=threads, num_workers=1,
                )
            _model_name = size
    return _model


def release_model():
    """Frees Whisper model RAM before ffmpeg runs on low-RAM cloud servers."""
    global _model, _model_name
    with _model_lock:
        _model = None
        _model_name = None
    gc.collect()


def probe_media(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height",
        "-of", "json",
        path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    data = {"duration": 0.0, "width": 0, "height": 0, "has_audio": False}
    if res.returncode != 0 or not res.stdout.strip():
        return data
    try:
        info = json.loads(res.stdout)
        fmt = info.get("format") or {}
        if fmt.get("duration"):
            data["duration"] = float(fmt["duration"])
        for st in info.get("streams") or []:
            if st.get("codec_type") == "video" and data["width"] == 0:
                data["width"] = int(st.get("width") or 0)
                data["height"] = int(st.get("height") or 0)
            elif st.get("codec_type") == "audio":
                data["has_audio"] = True
    except (ValueError, TypeError, KeyError):
        pass
    return data


def plan_auto_clips(total, count, length, skip):
    if skip >= total:
        return []
    usable = total - skip
    if usable < 2:
        return []
    if usable < length:
        return [(round(skip, 2), round(total, 2))]
    count = max(1, min(count, int(usable // length)))
    gap = (usable - length * count) / (count - 1) if count > 1 else 0
    clips, cur = [], float(skip)
    for _ in range(count):
        if cur + length > total + 0.05:
            break
        end = min(total, cur + length)
        clips.append((round(cur, 2), round(end, 2)))
        cur += length + gap
    return clips


def sanitize_custom_ranges(ranges, total):
    cleaned = []
    for r in ranges:
        s = float(r["start"])
        e = float(r["end"])
        if s >= total:
            continue
        s = max(0.0, s)
        e = min(total, e)
        if e - s < 1.0:
            continue
        cleaned.append((round(s, 2), round(e, 2)))
    return cleaned


def chunk_words(words, max_words=4, max_chars=26, max_gap=0.75, max_dur=2.6):
    max_words = int(clamp(max_words, 1, 8))
    chunks, cur = [], []
    cur_len = 0
    for w in words:
        wt = (w["text"] or "").strip()
        if not wt:
            continue
        add_len = len(wt) + (1 if cur else 0)
        if cur and (
            len(cur) >= max_words
            or cur_len + add_len > max_chars
            or w["start"] - cur[-1]["end"] > max_gap
            or w["end"] - cur[0]["start"] > max_dur
        ):
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(w)
        cur_len += add_len
    if cur:
        chunks.append(cur)
    return chunks


def resolve_combo(style):
    combo_key = (style.get("combo") or "white_yellow").strip().lower()
    if combo_key == "custom":
        base = style.get("color") or "#ffffff"
        accent = style.get("accent_color") or "#ffd60a"
        return base, accent, None
    c = COLOUR_COMBOS.get(combo_key, COLOUR_COMBOS["white_yellow"])
    return c["base"], c["accent"], c.get("palette")


# Hinglish / English keyword -> subtle viral emoji boost
EMOJI_MAP = {
    "aag": "🔥", "fire": "🔥", "op": "🔥", "mast": "🔥", "lit": "🔥", "khatarnak": "⚠️",
    "paisa": "💰", "paise": "💰", "money": "💰", "crore": "💰", "lakh": "💰", "rich": "💸",
    "hasna": "😂", "haha": "😂", "lol": "😂", "funny": "😂", "comedy": "😂", "joke": "😂",
    "maar": "💥", "boom": "💥", "blast": "💥", "fight": "👊", "kill": "💀", "dead": "💀",
    "gaadi": "🚗", "car": "🚗", "truck": "🚛", "bike": "🏍️",
    "pyaar": "❤️", "love": "❤️", "dil": "❤️",
    "win": "🏆", "jeeta": "🏆", "winner": "🏆", "champion": "🏆", "boss": "👑", "king": "👑",
    "omg": "😱", "wtf": "😱", "shock": "😱", "shocking": "😱", "wait": "⏳", "ruko": "✋", "roko": "✋", "stop": "✋",
    "bhaag": "🏃", "run": "🏃", "game": "🎮", "gaming": "🎮", "bhai": "💪", "bro": "💪",
    "subscribe": "🔔", "like": "👍", "share": "📤", "secret": "🤫", "warning": "⚠️",
}


def add_keyword_emoji(text):
    clean = re.sub(r"[^a-zA-Z0-9]", "", (text or "").lower())
    em = EMOJI_MAP.get(clean)
    return f"{text} {em}" if em else text


def srt_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(words, max_words=4):
    chunks = chunk_words(words or [], max_words=int(clamp(max_words, 1, 8)))
    lines = []
    for idx, ch in enumerate(chunks, 1):
        if not ch:
            continue
        txt = " ".join((w.get("text") or "").strip() for w in ch).strip()
        if not txt:
            continue
        s = float(ch[0].get("start", 0.0))
        e = max(s + 0.4, float(ch[-1].get("end", s + 1.0)))
        lines.append(f"{idx}\n{srt_time(s)} --> {srt_time(e)}\n{txt}\n")
    return "\n".join(lines)


def generate_clip_meta(text, hook_title="", reason=""):
    """Generates a ready-to-paste viral Hinglish Shorts title + hashtags (zero API cost)."""
    txt = (text or "").strip()
    hk = (hook_title or "").strip()
    low = txt.lower()
    if hk:
        title = hk[:90]
    elif txt:
        first = " ".join(txt.split()[:10]).rstrip(".,!?")
        title = (first[0].upper() + first[1:]) if first else "Viral Moment"
        if len(title) < 42 and reason and reason not in ("Custom", "Auto"):
            title = f"{title} | {reason}"
        if "!" not in title and "?" not in title:
            title += " 🔥"
        title = title[:95]
    else:
        title = f"Wait For This Moment ({reason}) 🔥" if reason and reason not in ("Custom", "Auto") else "Wait For This Moment 🔥"

    tags = ["#shorts", "#viral", "#trending", "#ytshorts"]
    topic_map = [
        (("game", "gaming", "kill", "win", "jeeta", "clutch", "headshot", "match", "boss", "pubg", "bgmi", "valorant", "gta"), "#gaming"),
        (("bhai", "yaar", "arey", "dekho", "kya", "nahi", "hai", "tha", "ho", "raha", "bhaiyo"), "#hindishorts"),
        (("haha", "funny", "hasna", "comedy", "joke", "masti", "lol"), "#funny"),
        (("paisa", "paise", "money", "rich", "crore", "lakh", "business"), "#money"),
        (("fight", "maar", "blast", "aag", "khatarnak", "boom"), "#epic"),
        (("love", "pyaar", "dil", "heart"), "#relatable"),
        (("podcast", "story", "secret", "fact", "truth"), "#podcast"),
    ]
    for kws, tag in topic_map:
        if any(k in low for k in kws) and tag not in tags:
            tags.append(tag)
        if len(tags) >= 8:
            break
    return title, " ".join(tags)


def extract_thumbnail(clip_path, thumb_path, duration):
    """Saves a crisp 540px JPEG thumbnail from the best mid-clip moment."""
    try:
        sec = clamp(float(duration or 0) * 0.35, 0.2, max(0.3, float(duration or 1.0) - 0.5))
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{sec:.2f}",
            "-i", clip_path,
            "-frames:v", "1",
            "-vf", "scale=540:-2",
            "-q:v", "4",
            thumb_path,
        ]
        subprocess.run(cmd, capture_output=True, timeout=15, check=False)
        return os.path.isfile(thumb_path) and os.path.getsize(thumb_path) > 0
    except Exception:  # noqa: BLE001
        return False


def find_bgm_file(bgm_id):
    if not bgm_id or not JOB_ID_RE.match(bgm_id):
        return None
    d = os.path.join(OUT_DIR, f"bgm_{bgm_id}")
    if not os.path.isdir(d):
        return None
    for p in glob.glob(os.path.join(d, "track.*")):
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def find_logo_file(logo_id):
    if not logo_id or not JOB_ID_RE.match(logo_id):
        return None
    d = os.path.join(OUT_DIR, f"logo_{logo_id}")
    if not os.path.isdir(d):
        return None
    for p in glob.glob(os.path.join(d, "logo.*")):
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def ensure_hook_sfx():
    """Synthesizes a crisp, copyright-free 0.42s viral whoosh+pop hook SFX WAV once."""
    import math
    import struct
    sfx_path = os.path.join(OUT_DIR, "_sfx_hook.wav")
    if os.path.isfile(sfx_path) and os.path.getsize(sfx_path) > 1000:
        return sfx_path
    sr = 48000
    dur = 0.42
    n = int(sr * dur)
    rng_state = 1234567
    samples = []
    for i in range(n):
        t = i / sr
        # Simple deterministic pseudo-noise for smooth air whoosh
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        noise = (rng_state / 0x7FFFFFFF) * 2.0 - 1.0
        env_w = math.sin(math.pi * min(1.0, t / dur)) ** 1.6
        # Rising soft pop at 0.08s
        pop_t = max(0.0, t - 0.08)
        pop = math.sin(2.0 * math.pi * (140 + 420 * math.exp(-pop_t * 28)) * pop_t) * math.exp(-pop_t * 22) * (1.0 if t >= 0.08 else 0.0)
        val = (noise * 0.22 * env_w + pop * 0.52)
        samples.append(int(clamp(val, -1.0, 1.0) * 32767))
    try:
        with wave.open(sfx_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return sfx_path
    except Exception:  # noqa: BLE001
        return None


def detect_speech_segments(src, start, length, noise_db=-30, min_sil=0.65):
    """Detects non-silent speech segments inside [start, start+length] using ffmpeg silencedetect."""
    cmd = [
        "ffmpeg", "-v", "info",
        "-ss", f"{start:.3f}",
        "-i", src,
        "-t", f"{length:.3f}",
        "-vn", "-af", f"silencedetect=n={noise_db}dB:d={min_sil}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=25, check=False)
    stderr = res.stderr or ""
    silences = []
    cur_s = None
    for line in stderr.splitlines():
        if "silence_start:" in line:
            try:
                cur_s = float(line.split("silence_start:", 1)[1].strip().split()[0])
            except ValueError:
                cur_s = None
        elif "silence_end:" in line and cur_s is not None:
            try:
                cur_e = float(line.split("silence_end:", 1)[1].strip().split()[0])
                silences.append((max(0.0, cur_s), min(length, cur_e)))
            except ValueError:
                pass
            cur_s = None
    if cur_s is not None and cur_s < length:
        silences.append((max(0.0, cur_s), length))
    if not silences:
        return [(0.0, length)]
    # Keep tiny 0.08s breathing pad around speech edges
    pad = 0.08
    keep = []
    cursor = 0.0
    for ss, se in silences:
        if ss - cursor > 0.25:
            keep.append((max(0.0, cursor - (pad if cursor > 0 else 0.0)), min(length, ss + pad)))
        cursor = se
    if length - cursor > 0.25:
        keep.append((max(0.0, cursor - pad), length))
    # Merge overlapping kept ranges
    merged = []
    for a, b in keep:
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((round(a, 3), round(b, 3)))
    return merged


def apply_jump_cuts(src, job_dir, stem, start, length, words, has_audio, job_id=None):
    """Removes boring silence pauses and remaps Whisper word timestamps cleanly. Returns (new_src, new_len, new_words, cut_saved)."""
    if not has_audio or length < 5.0:
        return src, start, length, words, 0.0
    segs = detect_speech_segments(src, start, length)
    kept_total = sum(b - a for a, b in segs)
    saved = length - kept_total
    # Only apply if there is meaningful dead air (>= 1.2s) and we still keep >= 35% of the clip
    if len(segs) < 1 or saved < 1.2 or kept_total < max(2.0, length * 0.35):
        return src, start, length, words, 0.0

    fc_parts = []
    concat_in = []
    for k, (a, b) in enumerate(segs):
        fc_parts.append(f"[0:v:0]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{k}]")
        fc_parts.append(f"[0:a:0]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{k}]")
        concat_in.append(f"[v{k}][a{k}]")
    fc = ";".join(fc_parts) + ";" + "".join(concat_in) + f"concat=n={len(segs)}:v=1:a=1[vout][aout]"
    out_jc = os.path.join(job_dir, f"jc_{stem}.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}",
        "-i", src,
        "-t", f"{length:.3f}",
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        out_jc,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    register_proc(job_id, proc)
    try:
        while proc.poll() is None:
            if job_id and is_cancelled(job_id):
                proc.kill()
                raise RuntimeError("Job cancel kar diya gaya.")
            time.sleep(0.1)
    finally:
        unregister_proc(job_id, proc)
    if proc.returncode != 0 or not os.path.isfile(out_jc) or os.path.getsize(out_jc) < 1000:
        return src, start, length, words, 0.0

    # Remap word timestamps into the compacted jump-cut timeline
    new_words = []
    acc = 0.0
    seg_map = []
    for a, b in segs:
        seg_map.append((a, b, acc))
        acc += (b - a)
    for w in words or []:
        ws = float(w.get("start", 0.0))
        we = float(w.get("end", ws + 0.2))
        mid = (ws + we) / 2.0
        for a, b, off in seg_map:
            if a - 0.15 <= mid <= b + 0.15:
                ns = max(0.0, off + max(0.0, ws - a))
                ne = max(ns + 0.08, off + min(b - a, max(0.08, we - a)))
                new_words.append({"start": round(ns, 3), "end": round(ne, 3), "text": w["text"]})
                break
    return out_jc, 0.0, acc, new_words, round(saved, 1)


def build_ass(chunks, style, clip_length, script="hinglish", hook_title="", watermark="", watermark_pos="br", watermark_opacity=75, seam_y=None):
    """
    Renders pure-transparent (NO background box) ASS captions with 6 real
    animation presets + multi-colour active-word highlighting:
      - pop        : bounce zoom-in on active spoken word (viral Reels)
      - word_pop   : 1 punchy word at a time with zoom burst + fade
      - fade_slide : smooth slide-up + fade-in line with active colour pop
      - glow_pulse : glowing neon halo pulsing on active spoken word
      - typewriter : word-by-word progressive reveal (upcoming words hidden)
      - wave       : playful tilt bounce on active spoken word
    """
    font = safe_font(style.get("font") or "Arial Black", script=script)
    base_size_px = int(clamp(int(style.get("size", 28)), 12, 72))
    anim = (style.get("anim") or "pop").strip().lower()
    if anim not in ANIM_PRESETS:
        anim = "pop"
    speed = (style.get("anim_speed") or "snappy").strip().lower()
    t_up = 75 if speed == "snappy" else 130
    t_settle = 165 if speed == "snappy" else 260

    # Single-word punch looks way better slightly larger
    size = int(base_size_px * (3.65 if anim == "word_pop" else 3.0))
    base_hex, accent_hex, rainbow = resolve_combo(style)
    primary = hex_to_ass(base_hex, alpha=0)
    base_tag = hex_to_ass_bgr(base_hex)
    outline_strength = (style.get("outline") or "").strip().lower()
    shadow_on = bool(style.get("shadow", True))
    pos = (style.get("pos") or "bottom").strip().lower()
    upper = bool(style.get("upper", False))
    highlight_on = bool(style.get("highlight", True))
    auto_emoji = bool(style.get("auto_emoji", False))

    # Strictly ZERO background box (BorderStyle=1)
    border_style = 1
    outline_col = "&H00000000"
    if outline_strength == "off" or (not outline_strength and not shadow_on):
        outline, shadow, back_col = 0, 0, "&HFF000000"
    elif outline_strength == "thin":
        outline, shadow, back_col = 3, 2, "&H80000000"
    elif outline_strength == "thick":
        outline, shadow, back_col = 8, 3, "&H60000000"
    else:
        outline, shadow, back_col = 5, 2, "&H80000000"

    if pos == "seam" and seam_y is not None:
        sy = int(clamp(float(seam_y), 360, 1560))
        alignment, margin_v = 2, int(clamp(1920 - sy - int(size * 0.55), 120, 1650))
        y_target = sy
        y_from = sy + 44
    else:
        alignment, margin_v = {
            "top": (8, 220),
            "middle": (5, 0),
            "bottom": (2, 320),
        }.get(pos, (2, 320))
        y_target = {"top": 220, "middle": 960, "bottom": 1920 - margin_v}.get(pos, 1600)
        y_from = y_target + (48 if pos != "top" else -48)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{size},{primary},&H000000FF,{outline_col},{back_col},"
        f"-1,0,0,0,100,100,1,0,{border_style},{outline},{shadow},{alignment},80,80,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = []
    # Optional viral Hook Title banner at top for the first 3.5s (no background box!)
    hk = clean_ass_text(hook_title or style.get("hook_title") or "")
    if hk:
        hk_end = min(clip_length, 3.6)
        hk_col = hex_to_ass_bgr(accent_hex)
        hk_txt = hk.upper() if upper else hk
        lines.append(
            f"Dialogue: 1,0:00:00.00,{ass_time(hk_end)},Default,,0,0,0,,"
            f"{{\\an8\\pos(540,145)\\fs{int(clamp(base_size_px * 2.7, 54, 108))}"
            f"\\c{hk_col}\\3c&H000000&\\bord6\\fad(120,250)"
            f"\\fscx85\\fscy85\\t(0,120,\\fscx108\\fscy108)\\t(120,220,\\fscx100\\fscy100)}}"
            f"{hk_txt}"
        )

    # Optional persistent Channel Watermark / Handle overlay (no background box!)
    wm = clean_ass_text(watermark or style.get("watermark") or "")
    if wm:
        op = clamp(float(watermark_opacity if watermark_opacity is not None else 75), 15.0, 100.0) / 100.0
        alpha_hex = f"{int(round((1.0 - op) * 255)):02X}"
        wm_pos_map = {
            "tl": (7, 48, 86),
            "tr": (9, 1032, 86),
            "bl": (1, 48, 1845),
            "br": (3, 1032, 1845),
            "mid": (5, 540, 1080),
        }
        w_an, wx, wy = wm_pos_map.get((watermark_pos or "br").strip().lower(), (3, 1032, 1845))
        lines.append(
            f"Dialogue: 2,0:00:00.00,{ass_time(clip_length)},Default,,0,0,0,,"
            f"{{\\an{w_an}\\pos({wx},{wy})\\fs40\\c&HFFFFFF&\\3c&H000000&\\bord3\\shad1"
            f"\\1a&H{alpha_hex}&\\3a&H{alpha_hex}&}}{wm}"
        )

    prev_end = 0.0
    word_counter = 0

    def pick_accent(idx):
        if rainbow:
            return rainbow[idx % len(rainbow)]
        return accent_hex

    # --- Special mode: Single Word Punch (1 big animated word at a time) ---
    if anim == "word_pop":
        flat = [w for ch in chunks for w in ch]
        for i, w in enumerate(flat):
            t = clean_ass_text(w["text"])
            if upper:
                t = t.upper()
            if not t:
                continue
            ws = max(prev_end, max(0.0, float(w["start"])))
            we = min(clip_length, max(ws + 0.18, float(w["end"])))
            if we <= ws:
                continue
            col_tag = hex_to_ass_bgr(pick_accent(i) if (highlight_on or rainbow) else base_hex)
            fx = (
                f"{{\\fad(45,45)\\c{col_tag}"
                f"\\fscx72\\fscy72"
                f"\\t(0,{t_up},\\fscx122\\fscy122)"
                f"\\t({t_up},{t_settle},\\fscx100\\fscy100)}}"
            )
            lines.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(we)},Default,,0,0,0,,{fx}{t}")
            prev_end = we
        return header + "\n".join(lines) + "\n"

    # --- Chunk-based animations ---
    for chunk in chunks:
        if not chunk:
            continue
        c_start = max(prev_end, max(0.0, float(chunk[0]["start"])))
        c_end = min(clip_length, max(c_start + 0.35, float(chunk[-1]["end"])))
        if c_end <= c_start:
            continue

        texts = [clean_ass_text(w["text"]) for w in chunk]
        if upper:
            texts = [t.upper() for t in texts]
        if auto_emoji:
            texts = [add_keyword_emoji(t) for t in texts]
        if not any(texts):
            continue

        # Emit word-timed sub-events for dynamic active-word animation
        for i, w in enumerate(chunk):
            ws = c_start if i == 0 else max(c_start, min(c_end - 0.05, float(w["start"])))
            if i < len(chunk) - 1:
                nxt_start = float(chunk[i + 1]["start"])
                we = max(ws + 0.08, min(c_end, nxt_start))
            else:
                we = c_end
            if we <= ws:
                continue

            prefix = ""
            if anim == "fade_slide" and i == 0:
                prefix = f"{{\\fad(120,0)\\move(540,{y_from},540,{y_target},0,{t_settle})}}"
            elif anim == "fade_slide":
                prefix = f"{{\\pos(540,{y_target})}}"

            parts = []
            for j, t in enumerate(texts):
                hi_tag = hex_to_ass_bgr(pick_accent(word_counter + j))
                is_active = (j == i) and (highlight_on or rainbow)
                reset_blur = f"\\3c&H000000&\\bord{outline}\\blur0"

                if anim == "typewriter":
                    if j > i:
                        parts.append(f"{{\\alpha&HFF&}}{t}{{\\alpha&H00&}}")
                    elif is_active:
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx85\\fscy85"
                            f"\\t(0,{t_up},\\fscx116\\fscy116)"
                            f"\\t({t_up},{t_settle},\\fscx104\\fscy104)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    else:
                        parts.append(f"{{\\c{base_tag}}}{t}")
                elif is_active:
                    if anim == "glow_pulse":
                        glow_bord = max(outline + 2, 6)
                        parts.append(
                            f"{{\\c&HFFFFFF&\\3c{hi_tag}\\bord{glow_bord}\\blur2.5"
                            f"\\fscx100\\fscy100"
                            f"\\t(0,{t_up},\\fscx118\\fscy118\\blur4)"
                            f"\\t({t_up},{t_settle},\\fscx108\\fscy108\\blur2.2)}}"
                            f"{t}{{\\c{base_tag}{reset_blur}\\fscx100\\fscy100}}"
                        )
                    elif anim == "wave":
                        tilt = -5 if ((word_counter + i) % 2 == 0) else 5
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx95\\fscy95\\frz0"
                            f"\\t(0,{t_up},\\fscx124\\fscy124\\frz{tilt})"
                            f"\\t({t_up},{t_settle},\\fscx108\\fscy108\\frz{tilt // 2})}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100\\frz0}}"
                        )
                    elif anim == "fade_slide":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx104\\fscy104"
                            f"\\t(0,{t_up},\\fscx116\\fscy116)"
                            f"\\t({t_up},{t_settle},\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "zoom_blur":
                        parts.append(
                            f"{{\\c{hi_tag}\\blur5\\fscx162\\fscy162"
                            f"\\t(0,{t_up},\\blur0\\fscx112\\fscy112)"
                            f"\\t({t_up},{t_settle},\\fscx104\\fscy104)}}"
                            f"{t}{{\\c{base_tag}\\blur0\\fscx100\\fscy100}}"
                        )
                    elif anim == "shake":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx124\\fscy124\\frz-7"
                            f"\\t(0,55,\\frz6)\\t(55,110,\\frz-4)"
                            f"\\t(110,165,\\frz2)\\t(165,220,\\frz0\\fscx108\\fscy108)}}"
                            f"{t}{{\\c{base_tag}\\frz0\\fscx100\\fscy100}}"
                        )
                    elif anim == "stretch":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx138\\fscy76"
                            f"\\t(0,{t_up},\\fscx92\\fscy122)"
                            f"\\t({t_up},{t_settle},\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "underline":
                        parts.append(
                            f"{{\\u1\\c{hi_tag}\\fscx100\\fscy100"
                            f"\\t(0,{t_up},\\fscx110\\fscy110)}}"
                            f"{t}{{\\u0\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "color_flash":
                        alt_tag = hex_to_ass_bgr(pick_accent(word_counter + j + 1) if rainbow else "#22d3ee" if accent_hex.lower() != "#22d3ee" else "#ff4d8d")
                        parts.append(
                            f"{{\\c&HFFFFFF&\\fscx126\\fscy126"
                            f"\\t(0,65,\\c{alt_tag})"
                            f"\\t(65,135,\\c{hi_tag}\\fscx112\\fscy112)"
                            f"\\t(135,210,\\c{hi_tag}\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "drop_in":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx125\\fscy18"
                            f"\\t(0,{t_up},\\fscx96\\fscy124)"
                            f"\\t({t_up},{t_settle},\\fscx104\\fscy104)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "glitch":
                        g_col = hex_to_ass_bgr("#ff006e") if accent_hex.lower() != "#ff006e" else hex_to_ass_bgr("#00f5d4")
                        parts.append(
                            f"{{\\c{g_col}\\fscx128\\fscy90\\frz-6\\fax0.25"
                            f"\\t(0,45,\\c&H00F5D4&\\fscx95\\fscy120\\frz5\\fax-0.25)"
                            f"\\t(45,95,\\c{hi_tag}\\fscx118\\fscy105\\frz-2\\fax0.1)"
                            f"\\t(95,150,\\c{hi_tag}\\fscx106\\fscy106\\frz0\\fax0)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100\\frz0\\fax0}}"
                        )
                    elif anim == "blur_in":
                        parts.append(
                            f"{{\\c{hi_tag}\\blur10\\fscx122\\fscy122"
                            f"\\t(0,{t_settle},\\blur0\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\blur0\\fscx100\\fscy100}}"
                        )
                    elif anim == "flip_x":
                        parts.append(
                            f"{{\\c{hi_tag}\\fry88\\fscx118\\fscy118"
                            f"\\t(0,{t_settle},\\fry0\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\fry0\\fscx100\\fscy100}}"
                        )
                    elif anim == "flip_y":
                        parts.append(
                            f"{{\\c{hi_tag}\\frx88\\fscx118\\fscy118"
                            f"\\t(0,{t_settle},\\frx0\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\frx0\\fscx100\\fscy100}}"
                        )
                    elif anim == "elastic":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx142\\fscy72"
                            f"\\t(0,65,\\fscx86\\fscy126)"
                            f"\\t(65,130,\\fscx116\\fscy94)"
                            f"\\t(130,195,\\fscx98\\fscy108)"
                            f"\\t(195,250,\\fscx105\\fscy105)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "fade_pop":
                        parts.append(
                            f"{{\\c{hi_tag}\\alpha&HCC&\\fscx90\\fscy90"
                            f"\\t(0,{t_settle},\\alpha&H00&\\fscx110\\fscy110)}}"
                            f"{t}{{\\c{base_tag}\\alpha&H00&\\fscx100\\fscy100}}"
                        )
                    elif anim == "tracking":
                        parts.append(
                            f"{{\\c{hi_tag}\\fsp10\\fscx112\\fscy112"
                            f"\\t(0,{t_settle},\\fsp0\\fscx105\\fscy105)}}"
                            f"{t}{{\\c{base_tag}\\fsp0\\fscx100\\fscy100}}"
                        )
                    elif anim == "heartbeat":
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx100\\fscy100"
                            f"\\t(0,70,\\fscx124\\fscy124)"
                            f"\\t(70,130,\\fscx102\\fscy102)"
                            f"\\t(130,195,\\fscx120\\fscy120)"
                            f"\\t(195,260,\\fscx106\\fscy106)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "tilt_slam":
                        slam = -16 if ((word_counter + i) % 2 == 0) else 16
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx152\\fscy152\\frz{slam}"
                            f"\\t(0,{t_up},\\fscx102\\fscy102\\frz0)"
                            f"\\t({t_up},{t_settle},\\fscx108\\fscy108\\frz0)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100\\frz0}}"
                        )
                    elif anim == "rainbow_wave":
                        pal = ["#ffd60a", "#22d3ee", "#34d399", "#ff4d8d", "#c084fc"]
                        rc = hex_to_ass_bgr(pal[(word_counter + i) % len(pal)])
                        rc2 = hex_to_ass_bgr(pal[(word_counter + i + 2) % len(pal)])
                        parts.append(
                            f"{{\\c{rc}\\fscx100\\fscy100"
                            f"\\t(0,{t_up},\\c{rc2}\\fscx128\\fscy128)"
                            f"\\t({t_up},{t_settle},\\c{rc}\\fscx108\\fscy108)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                    elif anim == "outline_pop":
                        big_b = max(outline + 5, 9)
                        parts.append(
                            f"{{\\c{hi_tag}\\bord2\\fscx104\\fscy104"
                            f"\\t(0,{t_up},\\bord{big_b}\\fscx118\\fscy118)"
                            f"\\t({t_up},{t_settle},\\bord{outline}\\fscx108\\fscy108)}}"
                            f"{t}{{\\c{base_tag}\\bord{outline}\\fscx100\\fscy100}}"
                        )
                    elif anim == "spotlight":
                        parts.append(
                            f"{{\\c{hi_tag}\\alpha&H00&\\fscx104\\fscy104"
                            f"\\t(0,{t_up},\\fscx120\\fscy120)"
                            f"\\t({t_up},{t_settle},\\fscx110\\fscy110)}}"
                            f"{t}{{\\c{base_tag}\\alpha&H85&\\fscx100\\fscy100}}"
                        )
                    else:  # default: pop (viral bounce)
                        parts.append(
                            f"{{\\c{hi_tag}\\fscx100\\fscy100"
                            f"\\t(0,{t_up},\\fscx128\\fscy128)"
                            f"\\t({t_up},{t_settle},\\fscx108\\fscy108)}}"
                            f"{t}{{\\c{base_tag}\\fscx100\\fscy100}}"
                        )
                else:
                    if anim == "spotlight":
                        parts.append(f"{{\\alpha&H85&}}{t}{{\\alpha&H00&}}")
                    elif rainbow and not highlight_on:
                        parts.append(f"{{\\c{hi_tag}}}{t}{{\\c{base_tag}}}")
                    else:
                        parts.append(t)

            lines.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(we)},Default,,0,0,0,,{prefix}{' '.join(parts)}")
        word_counter += len(chunk)
        prev_end = c_end

    return header + "\n".join(lines) + "\n"


def cleanup_temp(job_dir, keep_clips=True):
    if not os.path.isdir(job_dir):
        return
    for name in os.listdir(job_dir):
        full = os.path.join(job_dir, name)
        if keep_clips and (
            CLIP_NAME_RE.match(name)
            or re.match(r"^thumb_\d{1,3}\.jpg$", name)
            or re.match(r"^meta_\d{1,3}\.json$", name)
        ):
            continue
        try:
            if os.path.isdir(full):
                shutil.rmtree(full, ignore_errors=True)
            else:
                os.remove(full)
        except OSError:
            pass


# ---------------------------------------------------------------- pipeline

def _clean_partial_sources(job_dir):
    for p in glob.glob(os.path.join(job_dir, "source*")):
        try:
            os.remove(p)
        except OSError:
            pass


def download_video(url, job_dir, quality_key, job_id):
    # Handle Google Drive / Dropbox / direct .mp4 URLs directly (works 100% on Render!)
    direct = to_direct_media_url(url)
    if direct:
        return download_direct_url(direct, job_dir, job_id)

    # Check local cache first (0s instant re-edits when tweaking fonts/cam!)
    cached = get_cached_video(url, quality_key)
    if cached:
        media = probe_media(cached)
        if media["duration"] > 0:
            update_job(job_id, status="downloading", progress=36, message="⚡ Cached video mila (0s download)!")
            return cached, media["duration"], media

    q = QUALITY_PRESETS.get(quality_key, QUALITY_PRESETS["high"])
    h = q["height"]
    norm_url = normalize_yt_url(url) if is_youtube_url(url) else url.strip()

    format_attempts = [
        f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}][ext=mp4]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b",
        f"bv*[height<={h}]+ba/b[height<={h}]/b",
        "b[ext=mp4]/b",
    ]

    last_err = None
    for attempt, fmt in enumerate(format_attempts, 1):
        if is_cancelled(job_id):
            raise RuntimeError("Job cancel kar diya gaya.")
        if attempt > 1:
            _clean_partial_sources(job_dir)
            update_job(
                job_id,
                status="downloading",
                progress=5,
                message=f"Download retry ho raha hai ({attempt}/{len(format_attempts)})...",
            )

        def hook(d):
            if is_cancelled(job_id):
                raise RuntimeError("Job cancel kar diya gaya.")
            st = d.get("status")
            if st == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                got = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = int(clamp((got / total) * 100, 0, 100))
                    update_job(
                        job_id,
                        status="downloading",
                        progress=5 + int(pct * 0.30),
                        message=f"Video download ho raha hai... {pct}%",
                    )
            elif st == "finished":
                update_job(job_id, status="downloading", progress=36, message="Video & audio merge ho raha hai...")

        opts = {
            "format": fmt,
            "merge_output_format": "mp4",
            "outtmpl": os.path.join(job_dir, "source.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "retries": 5,
            "fragment_retries": 5,
            "concurrent_fragment_downloads": 6,
            "extractor_retries": 3,
            "file_access_retries": 3,
            "socket_timeout": 30,
            "progress_hooks": [hook],
        }
        js_rt = detect_js_runtimes()
        if js_rt:
            opts["js_runtimes"] = js_rt

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(norm_url, download=True)
            path = None
            req = info.get("requested_downloads") or []
            if req and req[0].get("filepath") and os.path.exists(req[0]["filepath"]):
                path = req[0]["filepath"]
            if not path:
                cand = os.path.splitext(ydl.prepare_filename(info))[0] + ".mp4"
                if os.path.exists(cand):
                    path = cand
            if not path:
                files = [
                    p for p in glob.glob(os.path.join(job_dir, "source.*"))
                    if not p.endswith((".part", ".ytdl", ".temp"))
                ]
                if files:
                    path = max(files, key=os.path.getsize)
            if path and os.path.exists(path) and os.path.getsize(path) > 0:
                media = probe_media(path)
                duration = media["duration"] or float(info.get("duration") or 0)
                if duration > 0:
                    path = store_cached_video(path, url, quality_key)
                    return path, duration, media
            last_err = RuntimeError("Downloaded file empty ya invalid mili.")
        except Exception as exc:  # noqa: BLE001
            if is_cancelled(job_id):
                raise RuntimeError("Job cancel kar diya gaya.")
            last_err = exc
            low = str(exc).lower()
            if any(k in low for k in ("private video", "unavailable", "removed", "age", "sign in")):
                break

    raise RuntimeError(friendly_yt_error(last_err))


def download_audio_only(url, job_dir, job_id):
    """Downloads only the lightweight audio stream (~3-8 MB) for fast AI highlight analysis."""
    norm_url = normalize_yt_url(url) if is_youtube_url(url) else url.strip()

    def hook(d):
        if is_cancelled(job_id):
            raise RuntimeError("Job cancel kar diya gaya.")

    opts = {
        "format": "ba[ext=m4a]/ba/b",
        "outtmpl": os.path.join(job_dir, "fast_audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "concurrent_fragment_downloads": 4,
        "retries": 3,
        "socket_timeout": 25,
        "progress_hooks": [hook],
    }
    js_rt = detect_js_runtimes()
    if js_rt:
        opts["js_runtimes"] = js_rt
    update_job(job_id, status="downloading", progress=8, message="⚡ Fast audio download ho raha hai (best parts scan ke liye)...")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(norm_url, download=True)
    files = [p for p in glob.glob(os.path.join(job_dir, "fast_audio.*")) if os.path.isfile(p) and os.path.getsize(p) > 0 and not p.endswith((".part", ".ytdl"))]
    if not files:
        return None, 0.0
    path = max(files, key=os.path.getsize)
    media = probe_media(path)
    dur = media["duration"] or float(info.get("duration") or 0)
    return path, dur


def download_video_section(url, out_dir, name_stem, start, end, quality_key, job_id):
    """Downloads ONLY a small padded time range from YouTube (5x-10x faster than full video!)."""
    q = QUALITY_PRESETS.get(quality_key, QUALITY_PRESETS["high"])
    h = q["height"]
    norm_url = normalize_yt_url(url)
    pad_s = max(0.0, float(start) - 1.5)
    pad_e = float(end) + 1.5

    def hook(d):
        if is_cancelled(job_id):
            raise RuntimeError("Job cancel kar diya gaya.")

    opts = {
        "format": f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b",
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(out_dir, f"{name_stem}.%(ext)s"),
        "download_ranges": yt_dlp.utils.download_range_func(None, [(pad_s, pad_e)]),
        "force_keyframes_at_cuts": False,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "concurrent_fragment_downloads": 4,
        "retries": 3,
        "socket_timeout": 25,
        "progress_hooks": [hook],
    }
    js_rt = detect_js_runtimes()
    if js_rt:
        opts["js_runtimes"] = js_rt

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.extract_info(norm_url, download=True)

    cand = os.path.join(out_dir, f"{name_stem}.mp4")
    if not os.path.exists(cand):
        files = [p for p in glob.glob(os.path.join(out_dir, f"{name_stem}.*")) if os.path.isfile(p) and not p.endswith((".part", ".ytdl", ".temp"))]
        if files:
            cand = max(files, key=os.path.getsize)
    if not os.path.exists(cand) or os.path.getsize(cand) == 0:
        raise RuntimeError("Section download empty")
    media = probe_media(cand)
    if media["duration"] <= 0 or media["width"] <= 0:
        raise RuntimeError("Section download invalid")
    return cand, pad_s, media


def extract_clip_audio(src, wav_path, start, length, job_id=None):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}",
        "-i", src,
        "-t", f"{length:.3f}",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        wav_path,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    register_proc(job_id, proc)
    try:
        while proc.poll() is None:
            if job_id and is_cancelled(job_id):
                proc.kill()
                raise RuntimeError("Job cancel kar diya gaya.")
            time.sleep(0.1)
        if proc.returncode != 0:
            err = (proc.stderr.read() or b"").decode("utf-8", errors="ignore")
            raise RuntimeError("Audio extract failed: " + err[-200:])
    finally:
        unregister_proc(job_id, proc)


def load_wav_float32(wav_path):
    """Reads 16kHz mono 16-bit PCM WAV directly into float32 numpy array (bypasses PyAV)."""
    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_with_groq(wav_path, language, script):
    """
    Uses Groq's free-tier Whisper API (whisper-large-v3-turbo) for fast, high-accuracy
    Hinglish captions with ZERO Whisper RAM usage on Render Free Tier.
    Returns list of {'start', 'end', 'text'} dicts, or raises on failure so caller falls back.
    """
    api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    boundary = "----YTClipperGroq" + uuid.uuid4().hex
    parts = []

    def add_field(name, val):
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )

    add_field("model", os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"))
    add_field("response_format", "verbose_json")
    add_field("timestamp_granularities[]", "word")
    if language:
        add_field("language", language)

    with open(wav_path, "rb") as f:
        wav_bytes = f.read()
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = (
        "https://api.groq.com/openai/v1/audio/translations"
        if script == "english"
        else "https://api.groq.com/openai/v1/audio/transcriptions"
    )
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "yt-clipper/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    words = []
    raw_words = data.get("words") or []
    if raw_words:
        for w in raw_words:
            txt = (w.get("word") or "").strip()
            if not txt:
                continue
            if script == "hinglish":
                txt = to_hinglish(txt)
            if txt:
                words.append({
                    "start": float(w.get("start") or 0),
                    "end": float(w.get("end") or 0),
                    "text": txt,
                })
    else:
        # Fallback if translations endpoint returns segments without word timings
        for seg in data.get("segments") or []:
            st = float(seg.get("start") or 0)
            en = float(seg.get("end") or st + 1.0)
            toks = [t for t in (seg.get("text") or "").split() if t.strip()]
            if not toks:
                continue
            step = max(0.08, (en - st) / len(toks))
            for idx, tok in enumerate(toks):
                txt = to_hinglish(tok) if script == "hinglish" else tok
                if txt:
                    words.append({
                        "start": st + idx * step,
                        "end": min(en, st + (idx + 1) * step),
                        "text": txt,
                    })
    return words


def transcribe_clip_wav(wav_path, language, script, model_name, job_id):
    # If user configured free GROQ_API_KEY, use ultra-fast 0MB-RAM cloud Whisper first!
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        try:
            return transcribe_with_groq(wav_path, language, script)
        except Exception:  # noqa: BLE001
            pass  # Gracefully fall back to local faster-whisper

    # On Render Free Tier (512MB RAM): run Whisper in an exiting child subprocess so
    # Linux reclaims 100% of CTranslate2 memory arenas BEFORE ffmpeg runs!
    if IS_RENDER:
        size = (model_name or default_model_name()).strip().lower()
        if size not in ("tiny", "base"):
            size = "tiny"
        worker = os.path.join(BASE, "transcribe_worker.py")
        proc = subprocess.Popen(
            [os.sys.executable, worker, wav_path, size, language or "", script],
            cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        register_proc(job_id, proc)
        t_start = time.time()
        try:
            while proc.poll() is None:
                if is_cancelled(job_id):
                    proc.kill()
                    raise RuntimeError("Job cancel kar diya gaya.")
                if time.time() - t_start > 180:
                    proc.kill()
                    return []
                time.sleep(0.15)
            out_s = proc.stdout.read() or ""
            if proc.returncode == 0 and out_s.strip():
                try:
                    return json.loads(out_s.strip())
                except ValueError:
                    return []
            return []
        finally:
            unregister_proc(job_id, proc)

    audio = load_wav_float32(wav_path)
    if audio.size < 1600:
        return []
    model = get_model(model_name, job_id=job_id)

    task = "translate" if script == "english" else "transcribe"
    if IS_RENDER:
        # Low-RAM mode: skip Silero ONNX VAD session & use greedy decoding
        segments, _info = model.transcribe(
            audio,
            language=language or None,
            task=task,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=False,
        )
    else:
        # beam_size=1 + best_of=1 + vad_filter=False + physical cores => 5x faster!
        segments, _info = model.transcribe(
            audio,
            language=language or None,
            task=task,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=False,
        )

    words = []
    for seg in segments:
        if is_cancelled(job_id):
            raise RuntimeError("Job cancel kar diya gaya.")
        for w in seg.words or []:
            txt = (w.word or "").strip()
            if not txt:
                continue
            if script == "hinglish":
                txt = to_hinglish(txt)
            if not txt:
                continue
            words.append({
                "start": float(w.start),
                "end": float(w.end),
                "text": txt,
            })
    del audio
    return words


def make_clip(
    src, job_dir, name, start, end, words, style, quality_key, framing, has_audio, script,
    on_progress=None, crop_x=50, cam_pos="bl", cam_layout="bottom", cam_ratio=40,
    split_style="pro_fill", cam_w_pct=28, cam_h_pct=40, cam_x_off=10, cam_y_off=60,
    game_cut_pct=None, game_x_pct=None, game_y_pct=None, game_w_pct=None, game_h_pct=None, seam_color="#ffd60a",
    audio_boost=True, hook_title="", watermark="", watermark_pos="br", watermark_opacity=75,
    auto_zoom=False, bgm_path=None, bgm_vol=0.14, job_id=None,
    progress_bar=False, progress_bar_color="#ffd60a", logo_path=None, logo_pos="tr",
    hook_sfx=False, jump_cut=False,
):
    length = max(0.5, end - start)
    cut_saved = 0.0
    if jump_cut and not IS_RENDER and has_audio and length >= 5.0:
        src, start, length, words, cut_saved = apply_jump_cuts(
            src, job_dir, os.path.splitext(name)[0], start, length, words, has_audio, job_id=job_id
        )
    q = QUALITY_PRESETS.get(quality_key, QUALITY_PRESETS["high"])
    max_words = int(clamp(int(style.get("max_words", 4)), 1, 8))
    fx = clamp(float(crop_x if crop_x is not None else 50), 0.0, 100.0) / 100.0

    # Compute split seam Y in PlayResY=1920 coordinates ONLY for horizontal split modes!
    seam_y_1920 = None
    has_h_seam = framing == "split" and split_style in ("pro_fill", "full_cam", "corner", "lr")
    if has_h_seam:
        cf = clamp(float(cam_ratio or 40), 28.0, 55.0) / 100.0
        seam_y_1920 = int(1920 * (cf if cam_layout == "top" else (1.0 - cf)))

    chunks = chunk_words(words, max_words=max_words)
    ass_name = f"captions_{os.path.splitext(name)[0]}.ass"
    ass_path = os.path.join(job_dir, ass_name)
    hk_clean = (hook_title or style.get("hook_title") or "").strip()
    wm_clean = (watermark or style.get("watermark") or "").strip()
    has_subs = bool(chunks) or bool(hk_clean) or bool(wm_clean)
    if has_subs:
        eff_style = dict(style)
        # Auto-anchor captions cleanly on the divider seam ONLY for horizontal split modes!
        if has_h_seam and (eff_style.get("pos") or "seam") in ("bottom", "seam"):
            eff_style["pos"] = "seam"
        elif framing == "split" and not has_h_seam and (eff_style.get("pos") or "bottom") == "seam":
            eff_style["pos"] = "bottom"
        with open(ass_path, "w", encoding="utf-8-sig") as f:
            f.write(build_ass(
                chunks, eff_style, length, script=script, hook_title=hk_clean,
                watermark=wm_clean, watermark_pos=watermark_pos, watermark_opacity=watermark_opacity,
                seam_y=seam_y_1920,
            ))

    # On Render Free Tier (0.1 vCPU / 512MB RAM), optimize speed & RAM heavily
    if IS_RENDER and quality_key in ("balanced", "fast"):
        out_w, out_h, scale_flag = 720, 1280, "fast_bilinear"
    elif IS_RENDER:
        out_w, out_h, scale_flag = 1080, 1920, "bilinear"
    else:
        out_w, out_h, scale_flag = 1080, 1920, "lanczos"

    use_logo = bool(logo_path and os.path.isfile(logo_path))
    use_bgm = bool(bgm_path and os.path.isfile(bgm_path))
    sfx_path = ensure_hook_sfx() if hook_sfx else None
    use_sfx = bool(sfx_path and os.path.isfile(sfx_path))

    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostats",
        "-progress", "pipe:1",
        "-ss", f"{start:.3f}",
        "-i", src,
    ]
    in_idx = 1
    logo_idx = bgm_idx = sfx_idx = None
    if use_logo:
        cmd += ["-i", logo_path]
        logo_idx = in_idx
        in_idx += 1
    if use_bgm:
        cmd += ["-stream_loop", "-1", "-i", bgm_path]
        bgm_idx = in_idx
        in_idx += 1
    if use_sfx:
        cmd += ["-i", sfx_path]
        sfx_idx = in_idx
        in_idx += 1
    cmd += ["-t", f"{length:.3f}"]

    zoom_filter = ""
    if auto_zoom and not IS_RENDER and framing != "split":
        # Smooth subtle punch-in (1.00x -> 1.08x) applied BEFORE captions so text stays rock-solid
        zoom_filter = (
            f"scale=w='trunc(({out_w}*(1+0.08*pow(sin(t*0.7),2)))/2)*2':h=-2"
            f":eval=frame:flags=fast_bilinear,crop={out_w}:{out_h}"
        )

    sub_filter = f"subtitles=filename={ass_name}"
    if os.path.isdir(FONTS_DIR):
        rel_fonts = os.path.relpath(FONTS_DIR, job_dir).replace("\\", "/")
        sub_filter += f":fontsdir={rel_fonts}"

    v_tail = ",".join(p for p in (zoom_filter, sub_filter if has_subs else "") if p)

    # Extra graph overlays (logo PNG + animated retention progress bar)
    pbar_col = (progress_bar_color or "#ffd60a").strip()
    if not HEX_RE.match(pbar_col):
        pbar_col = "#ffd60a"

    def _finish_v_graph(base_fc):
        cur_label = "vbase"
        out_fc = base_fc + (f",{v_tail}[{cur_label}]" if v_tail else f"[{cur_label}]")
        if use_logo and logo_idx is not None:
            lpos_map = {
                "tl": "36:60",
                "tr": "W-w-36:60",
                "bl": "36:H-h-90",
                "br": "W-w-36:H-h-90",
            }
            lxy = lpos_map.get((logo_pos or "tr").strip().lower(), "W-w-36:60")
            lw = max(84, int(out_w * 0.13))
            out_fc += f";[{logo_idx}:v:0]scale={lw}:-2[lg];[{cur_label}][lg]overlay={lxy}[vlg]"
            cur_label = "vlg"
        if progress_bar:
            bh = 10 if out_w >= 1000 else 8
            out_fc += (
                f";color=c={pbar_col}:s={out_w}x{bh}:d={length:.3f}[pb]"
                f";[{cur_label}][pb]overlay=x='min(0,-w+w*t/{length:.3f})':y=H-{bh}:shortest=1[vout]"
            )
            cur_label = "vout"
        if cur_label != "vout":
            out_fc += f";[{cur_label}]null[vout]"
        return out_fc

    v_fc = ""
    if framing == "blur":
        blur_rad = "16:3" if IS_RENDER else "25:5"
        v_fc = _finish_v_graph(
            f"[0:v:0]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
            f"crop={out_w}:{out_h},boxblur={blur_rad},eq=brightness=-0.12[bg2];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags={scale_flag}[fg2];"
            f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    elif framing == "split":
        # PRO Viral 2-Part Split layouts (1080x1920 or 720x1280):
        #   - "pro_fill" : Edge-to-edge SHARP Game (NO ugly blur bars, webcam cut out!) + exact free-drag CAM + glowing seam!
        #   - "full_cam" : Full wide Game card over dark moody blur BG with crisp border + exact CAM!
        #   - "corner"   : Same tight Game zoom + exact CAM (legacy alias)
        #   - "lr"       : Left 50% / Right 50% stacked Top + Bottom (clean podcast/reaction clip!)
        cam_frac = clamp(float(cam_ratio or 40), 28.0, 55.0) / 100.0
        cam_h = int((out_h * cam_frac) // 2) * 2
        game_h = out_h - cam_h

        # FREE 4-DOF webcam box (exact % of original source frame — drag anywhere!)
        cw = clamp(float(cam_w_pct if cam_w_pct is not None else 28), 14.0, 60.0) / 100.0
        ch = clamp(float(cam_h_pct if cam_h_pct is not None else 40), 18.0, 75.0) / 100.0
        is_left = cam_pos in ("bl", "tl")
        is_bottom = cam_pos in ("bl", "br")
        x_off = clamp(float(cam_x_off if cam_x_off is not None else 10), 0.0, 86.0) / 100.0
        if cam_y_off is None:
            y_off = (1.0 - ch) if is_bottom else 0.0
        else:
            y_off = clamp(float(cam_y_off), 0.0, max(0.0, 1.0 - ch))

        # Exact webcam top-left coordinate (supports free drag X & Y!)
        if cam_y_off is not None:
            cx_f = clamp(x_off, 0.0, max(0.0, 1.0 - cw))
        elif is_left:
            cx_f = clamp(x_off, 0.0, max(0.0, 1.0 - cw))
        else:
            cx_f = clamp(1.0 - cw - x_off, 0.0, max(0.0, 1.0 - cw))

        cx = f"'trunc(iw*{cx_f:.3f}/2)*2'"
        cy = f"'trunc(ih*{y_off:.3f}/2)*2'"

        # Pure Game crop: if user dragged/resized custom GREEN GAME box, use EXACT box coordinates!
        if game_w_pct is not None and game_h_pct is not None:
            gx_f = clamp(float(game_x_pct or 0), 0.0, 88.0) / 100.0
            gy_f = clamp(float(game_y_pct or 0), 0.0, 85.0) / 100.0
            gw_f = clamp(float(game_w_pct), 12.0, max(12.0, 100.0 - gx_f * 100.0)) / 100.0
            gh_f = clamp(float(game_h_pct), 15.0, max(15.0, 100.0 - gy_f * 100.0)) / 100.0
            pure_game_crop = (
                f"crop='trunc(iw*{gw_f:.3f}/2)*2':'trunc(ih*{gh_f:.3f}/2)*2':"
                f"'trunc(iw*{gx_f:.3f}/2)*2':'trunc(ih*{gy_f:.3f}/2)*2'"
            )
        else:
            if game_cut_pct is not None:
                gcut = clamp(float(game_cut_pct), 0.0, 62.0) / 100.0
            else:
                # Auto-exclude right past the webcam edge (+2% safety margin so face never peeks in!)
                if cx_f + cw / 2.0 <= 0.5:
                    gcut = clamp(cx_f + cw + 0.02, 0.16, 0.62)
                else:
                    gcut = clamp((1.0 - cx_f) + 0.02, 0.16, 0.62)

            game_keep_frac = max(0.35, 1.0 - gcut)
            game_x_expr = f"'trunc(iw*{gcut:.3f}/2)*2'" if (cx_f + cw / 2.0 <= 0.5) else "0"
            pure_game_crop = f"crop='trunc(iw*{game_keep_frac:.3f}/2)*2':ih:{game_x_expr}:0"

        # Subtle studio pop (crisp contrast & saturation — makes gameplay & facecam pop!)
        studio_pop = "" if IS_RENDER else ",eq=contrast=1.05:saturation=1.10"
        blur_rad = "18:4" if IS_RENDER else "30:6"

        # Glowing sleek divider seam (soft black shadow + crisp bright accent line!)
        s_col = (seam_color or "#ffd60a").strip()
        if not HEX_RE.match(s_col):
            s_col = "#ffd60a"

        def _seam_boxes(sy):
            return (
                f"drawbox=x=0:y={max(0, sy - 6)}:w={out_w}:h=12:color=black@0.85:t=fill,"
                f"drawbox=x=0:y={max(0, sy - 2)}:w={out_w}:h=4:color={s_col}@0.95:t=fill,setsar=1"
            )

        if split_style == "game_only":
            # Gameplay ONLY: pure game area cropped to completely exclude the webcam, filled 9:16 edge-to-edge!
            fc = (
                f"[0:v:0]{pure_game_crop},"
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{out_h}:(iw-ow)*{fx:.3f}:(ih-oh)/2{studio_pop},setsar=1"
            )
        elif split_style == "side_by_side":
            # Vertical Column Split: CAM left column + PURE GAME right column!
            cam_w_col = int((out_w * clamp(float(cam_ratio or 40), 28.0, 52.0) / 100.0) // 2) * 2
            game_w_col = out_w - cam_w_col
            fc = (
                f"[0:v:0]split=2[g][c];"
                f"[c]crop='trunc(iw*{cw:.3f}/2)*2':'trunc(ih*{ch:.3f}/2)*2':{cx}:{cy},"
                f"scale={cam_w_col}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={cam_w_col}:{out_h}:(iw-ow)/2:(ih-oh)/2{studio_pop}[c2];"
                f"[g]{pure_game_crop},"
                f"scale={game_w_col}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={game_w_col}:{out_h}:(iw-ow)*{fx:.3f}:(ih-oh)/2{studio_pop}[g2];"
                f"[c2][g2]hstack=inputs=2,"
                f"drawbox=x={max(0, cam_w_col - 5)}:y=0:w=10:h={out_h}:color=black@0.85:t=fill,"
                f"drawbox=x={max(0, cam_w_col - 2)}:y=0:w=4:h={out_h}:color={s_col}@0.95:t=fill,setsar=1"
            )
        elif split_style in ("pip_tl", "pip_tr", "pip_bl", "pip_br"):
            # Floating framed Facecam card over full edge-to-edge pure gameplay!
            pw = int((out_w * 0.34) // 2) * 2
            ph = int((pw * 0.92) // 2) * 2
            pad = 32
            pos_map = {
                "pip_tl": f"{pad}:{pad + 60}",
                "pip_tr": f"W-w-{pad}:{pad + 60}",
                "pip_bl": f"{pad}:H-h-{pad + 220}",
                "pip_br": f"W-w-{pad}:H-h-{pad + 220}",
            }
            pxy = pos_map[split_style]
            fc = (
                f"[0:v:0]split=2[g][c];"
                f"[g]{pure_game_crop},"
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{out_h}:(iw-ow)*{fx:.3f}:(ih-oh)/2{studio_pop}[g2];"
                f"[c]crop='trunc(iw*{cw:.3f}/2)*2':'trunc(ih*{ch:.3f}/2)*2':{cx}:{cy},"
                f"scale={pw}:{ph}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={pw}:{ph}:(iw-ow)/2:(ih-oh)/2{studio_pop},"
                f"drawbox=x=0:y=0:w=iw:h=ih:color={s_col}@0.95:t=6[c2];"
                f"[g2][c2]overlay={pxy},setsar=1"
            )
        elif split_style == "pip_circle":
            # Round Circle Facecam with crisp glowing ring floating above gameplay!
            d = int((out_w * 0.35) // 2) * 2
            r_in = d / 2.0 - 6.0
            r_out = d / 2.0 - 1.0
            # Extract accent RGB for circular glowing ring
            h_hex = s_col.lstrip("#")
            rr, gg, bb = int(h_hex[0:2], 16), int(h_hex[2:4], 16), int(h_hex[4:6], 16)
            fc = (
                f"[0:v:0]split=2[g][c];"
                f"[g]{pure_game_crop},"
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{out_h}:(iw-ow)*{fx:.3f}:(ih-oh)/2{studio_pop}[g2];"
                f"[c]crop='trunc(iw*{cw:.3f}/2)*2':'trunc(ih*{ch:.3f}/2)*2':{cx}:{cy},"
                f"scale={d}:{d}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={d}:{d}:(iw-ow)/2:(ih-oh)/2{studio_pop},format=rgba,"
                f"geq=r='if(between(hypot(X-W/2,Y-H/2),{r_in:.1f},{r_out:.1f}),{rr},r(X,Y))':"
                f"g='if(between(hypot(X-W/2,Y-H/2),{r_in:.1f},{r_out:.1f}),{gg},g(X,Y))':"
                f"b='if(between(hypot(X-W/2,Y-H/2),{r_in:.1f},{r_out:.1f}),{bb},b(X,Y))':"
                f"a='if(lte(hypot(X-W/2,Y-H/2),{r_out:.1f}),255,0)'[c2];"
                f"[g2][c2]overlay=36:96,setsar=1"
            )
        elif split_style == "lr":
            left_h, right_h = (cam_h, game_h) if cam_layout == "top" else (game_h, cam_h)
            left_f = (
                f"[g]crop='trunc(iw/2/2)*2':ih:0:0,"
                f"scale={out_w}:{left_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{left_h}:(iw-ow)/2:(ih-oh)/2{studio_pop}[pL];"
            )
            right_f = (
                f"[c]crop='trunc(iw/2/2)*2':ih:'trunc(iw/2/2)*2':0,"
                f"scale={out_w}:{right_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{right_h}:(iw-ow)/2:(ih-oh)/2{studio_pop}[pR];"
            )
            stack_in = "[pL][pR]" if cam_layout == "top" else "[pR][pL]"
            seam_y = left_h if cam_layout == "top" else right_h
            fc = f"[0:v:0]split=2[g][c];{left_f}{right_f}{stack_in}vstack=inputs=2,{_seam_boxes(seam_y)}"
        elif split_style == "full_cam":
            # Full wide Game card with crisp 3px frame over dark moody blur BG + exact free-drag CAM!
            cam_part = (
                f"[c]crop='trunc(iw*{cw:.3f}/2)*2':'trunc(ih*{ch:.3f}/2)*2':{cx}:{cy},"
                f"scale={out_w}:{cam_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{cam_h}:(iw-ow)/2:(ih-oh)/2{studio_pop}[c2];"
            )
            full_part = (
                f"[g]{pure_game_crop},split=2[gbg][gfg];"
                f"[gbg]scale={out_w}:{game_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{game_h},boxblur={blur_rad},eq=brightness=-0.28:saturation=0.8[gbg2];"
                f"[gfg]scale={out_w}:{game_h}:force_original_aspect_ratio=decrease:flags={scale_flag}{studio_pop},"
                f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.35:t=3[gfg2];"
                f"[gbg2][gfg2]overlay=(W-w)/2:(H-h)/2[g2];"
            )
            stack_in = "[c2][g2]" if cam_layout == "top" else "[g2][c2]"
            seam_y = cam_h if cam_layout == "top" else game_h
            fc = f"[0:v:0]split=2[g][c];{full_part}{cam_part}{stack_in}vstack=inputs=2,{_seam_boxes(seam_y)}"
        else:
            # PRO EDGE-TO-EDGE ("pro_fill" / "corner"): ZERO blurry empty bars, ZERO duplicate cam, crisp studio pop!
            stack_in = "[c2][g2]" if cam_layout == "top" else "[g2][c2]"
            seam_y = cam_h if cam_layout == "top" else game_h
            fc = (
                f"[0:v:0]split=2[g][c];"
                f"[g]{pure_game_crop},"
                f"scale={out_w}:{game_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{game_h}:(iw-ow)*{fx:.3f}:(ih-oh)/2{studio_pop}[g2];"
                f"[c]crop='trunc(iw*{cw:.3f}/2)*2':'trunc(ih*{ch:.3f}/2)*2':{cx}:{cy},"
                f"scale={out_w}:{cam_h}:force_original_aspect_ratio=increase:flags={scale_flag},"
                f"crop={out_w}:{cam_h}:(iw-ow)/2:(ih-oh)/2{studio_pop}[c2];"
                f"{stack_in}vstack=inputs=2,{_seam_boxes(seam_y)}"
            )
        v_fc = _finish_v_graph(fc)
    else:
        v_fc = _finish_v_graph(
            f"[0:v:0]crop='min(iw,trunc(ih*9/16/2)*2)':'min(ih,trunc(iw*16/9/2)*2)':"
            f"'(iw-ow)*{fx:.3f}':(ih-oh)/2,"
            f"scale={out_w}:{out_h}:flags={scale_flag},setsar=1"
        )

    a_br = "128k" if IS_RENDER else q["audio_br"]
    a_fc = ""
    a_map = None
    a_streams = []
    if has_audio:
        af_parts = ["aresample=async=1:first_pts=0"]
        if audio_boost and not IS_RENDER:
            af_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        if length >= 1.2:
            af_parts.append("afade=t=in:st=0:d=0.22")
            af_parts.append(f"afade=t=out:st={max(0.1, length - 0.28):.2f}:d=0.25")
        a_fc += f"[0:a:0]{','.join(af_parts)}[va];"
        a_streams.append("[va]")
    if use_bgm and bgm_idx is not None:
        bv = clamp(float(bgm_vol if bgm_vol is not None else 0.14), 0.02, 0.8)
        a_fc += (
            f"[{bgm_idx}:a:0]volume={bv:.2f},aresample=48000,afade=t=in:st=0:d=0.35,"
            f"afade=t=out:st={max(0.1, length - 0.6):.2f}:d=0.55[ba];"
        )
        a_streams.append("[ba]")
    if use_sfx and sfx_idx is not None:
        a_fc += f"[{sfx_idx}:a:0]volume=0.45,aresample=48000,apad=whole_dur={length:.3f}[sa];"
        a_streams.append("[sa]")

    if len(a_streams) > 1:
        a_fc += f"{''.join(a_streams)}amix=inputs={len(a_streams)}:duration=first:dropout_transition=2:normalize=0[aout]"
        a_map = "[aout]"
    elif len(a_streams) == 1:
        a_fc = a_fc.rstrip(";")
        a_map = a_streams[0]
    else:
        a_fc = ""

    fc_all = ";".join(p for p in (v_fc, a_fc) if p)
    cmd += ["-filter_complex", fc_all, "-map", "[vout]"]
    if a_map:
        cmd += ["-map", a_map, "-c:a", "aac", "-b:a", a_br, "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]

    preset = q["preset"]
    crf = q["crf"]
    enc_threads = []
    if IS_RENDER:
        # Lowest RAM + fastest encoding on Render Free Tier (0.1 vCPU / 512MB RAM)
        preset = "ultrafast"
        crf = str(max(int(crf), 23))
        enc_threads = [
            "-threads", "1",
            "-filter_threads", "1",
            "-filter_complex_threads", "1",
            "-x264-params", "rc-lookahead=0:ref=1:bframes=0",
        ]
        v_enc_args = ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p", *enc_threads]
    else:
        hw = detect_hw_encoder()
        if hw == "h264_nvenc":
            v_enc_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", crf, "-pix_fmt", "yuv420p"]
        elif hw == "h264_qsv":
            v_enc_args = ["-c:v", "h264_qsv", "-global_quality", crf, "-preset", "veryfast", "-pix_fmt", "yuv420p"]
        elif hw == "h264_amf":
            v_enc_args = ["-c:v", "h264_amf", "-quality", "speed", "-qp_i", crf, "-qp_p", crf, "-pix_fmt", "yuv420p"]
        else:
            v_enc_args = ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p"]

    cmd += [
        *v_enc_args,
        "-shortest",
        "-movflags", "+faststart",
        name,
    ]

    t0 = time.time()
    last_emit = 0.0
    proc = subprocess.Popen(
        cmd, cwd=job_dir,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    register_proc(job_id, proc)
    try:
        for line in proc.stdout:
            if job_id and is_cancelled(job_id):
                proc.kill()
                raise RuntimeError("Job cancel kar diya gaya.")
            if time.time() - t0 > 300:
                proc.kill()
                raise RuntimeError("Clip render timeout (5 min se zyada laga) — chhoti clip duration ya Fast quality try karo.")
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                val = line.split("=", 1)[1].strip()
                if val.isdigit():
                    sec_done = int(val) / 1_000_000.0
                    pct = int(clamp((sec_done / length) * 100, 0, 99))
                    now = time.time()
                    if on_progress and (now - last_emit >= 0.8 or pct >= 99):
                        last_emit = now
                        on_progress(pct, int(now - t0))
        stderr_out = proc.stderr.read()
        ret = proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        unregister_proc(job_id, proc)

    if job_id and is_cancelled(job_id):
        raise RuntimeError("Job cancel kar diya gaya.")

    if ret != 0:
        tail = (stderr_out or "").strip().splitlines()[-3:]
        raise RuntimeError("Video render error: " + (" | ".join(tail) or "ffmpeg failed"))

    out_path = os.path.join(job_dir, name)
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Clip {name} sahi se save nahi ho paya.")
    return f"{out_w}×{out_h}"


def find_upload_file(upload_id):
    if not upload_id or not JOB_ID_RE.match(upload_id):
        return None
    up_dir = os.path.join(OUT_DIR, f"up_{upload_id}")
    if not os.path.isdir(up_dir):
        return None
    for p in glob.glob(os.path.join(up_dir, "source.*")):
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def run_job(job_id, cfg):
    job_dir = os.path.join(OUT_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    upload_dir = None
    locked = False
    try:
        locked = acquire_pipe_lock(job_id)
        if not locked or is_cancelled(job_id):
            update_job(job_id, status="cancelled", progress=0, message="Job cancel kar diya gaya.")
            return
        if True:
            prune_old_jobs()
            if is_cancelled(job_id):
                update_job(job_id, status="cancelled", progress=0, message="Job cancel kar diya gaya.")
                return

            src = None
            duration = 0.0
            media = None
            meta_plan = None
            per_clip_sources = {}  # i -> (section_src, section_offset, section_media)

            if cfg.get("upload_id"):
                src = find_upload_file(cfg["upload_id"])
                if not src:
                    raise RuntimeError("Uploaded video file nahi mili. Dobara upload karo.")
                upload_dir = os.path.dirname(src)
                media = probe_media(src)
                duration = media["duration"]
                if duration <= 0:
                    raise RuntimeError("Uploaded video valid nahi hai ya duration nahi mili.")
                update_job(job_id, status="cutting", progress=36, message="⚡ Uploaded video ready hai — clips bana rahe hain!")
            else:
                url = cfg["url"]
                cached = get_cached_video(url, cfg["quality"])
                # Fast path for YouTube when not cached yet:
                #   - custom mode: download ONLY requested start/end sections!
                #   - best mode:   download tiny audio track -> find best parts -> download ONLY those sections!
                if (not cached) and is_youtube_url(url) and cfg["mode"] in ("custom", "best") and not to_direct_media_url(url):
                    try:
                        if cfg["mode"] == "best":
                            aud_path, aud_dur = download_audio_only(url, job_dir, job_id)
                            if aud_path and aud_dur > 0:
                                update_job(
                                    job_id, status="analyzing", progress=20,
                                    message="🔥 Audio scan se BEST viral moments dhoond rahe hain...",
                                )
                                found = find_best_highlights(
                                    aud_path, aud_dur,
                                    count=cfg["count"], clip_len=cfg["clip_len"],
                                    skip=cfg["skip"], has_audio=True, low_ram=True,
                                )
                                try:
                                    os.remove(aud_path)
                                except OSError:
                                    pass
                                if found:
                                    meta_plan = found
                                    duration = aud_dur
                        else:
                            meta_plan = [{"start": r["start"], "end": r["end"], "score": None, "reason": "Custom"} for r in cfg["ranges"]]

                        if meta_plan:
                            for idx_p, m in enumerate(meta_plan, 1):
                                if is_cancelled(job_id):
                                    raise RuntimeError("Job cancel kar diya gaya.")
                                update_job(
                                    job_id, status="downloading",
                                    progress=22 + int((idx_p - 1) * 14 / len(meta_plan)),
                                    message=f"⚡ Sirf Clip {idx_p}/{len(meta_plan)} ka video download ho raha hai...",
                                )
                                sec_path, sec_off, sec_media = download_video_section(
                                    url, job_dir, f"sec_{idx_p}", m["start"], m["end"], cfg["quality"], job_id
                                )
                                per_clip_sources[idx_p] = (sec_path, sec_off, sec_media)
                            # Mark fast section mode succeeded!
                            media = {"has_audio": any(v[2].get("has_audio") for v in per_clip_sources.values())}
                    except Exception:  # noqa: BLE001
                        if is_cancelled(job_id):
                            raise
                        # Clean partial section files & fall back seamlessly to full cached download
                        for p in glob.glob(os.path.join(job_dir, "sec_*")):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
                        per_clip_sources = {}
                        meta_plan = None

                if not per_clip_sources:
                    update_job(job_id, status="downloading", progress=3, message="Video download shuru ho raha hai...")
                    src, duration, media = download_video(url, job_dir, cfg["quality"], job_id)

            if is_cancelled(job_id):
                raise RuntimeError("Job cancel kar diya gaya.")

            if meta_plan is None:
                if cfg["mode"] == "custom":
                    raw_plan = sanitize_custom_ranges(cfg["ranges"], duration)
                    if not raw_plan:
                        raise RuntimeError(
                            f"Selected time range video length ({fmt_time(duration)}) ke bahar hai."
                        )
                    meta_plan = [{"start": s, "end": e, "score": None, "reason": "Custom"} for s, e in raw_plan]
                elif cfg["mode"] == "best":
                    update_job(
                        job_id,
                        status="analyzing",
                        progress=36,
                        message="🔥 Video ke BEST moments dhoond rahe hain (audio peaks + scene action)...",
                    )
                    found = find_best_highlights(
                        src,
                        duration,
                        count=cfg["count"],
                        clip_len=cfg["clip_len"],
                        skip=cfg["skip"],
                        has_audio=bool(media.get("has_audio")),
                        low_ram=IS_RENDER,
                    )
                    if not found:
                        raise RuntimeError(f"Video ({fmt_time(duration)}) bahut chhoti hai highlights ke liye.")
                    meta_plan = found
                else:
                    raw_plan = plan_auto_clips(duration, cfg["count"], cfg["clip_len"], cfg["skip"])
                    if not raw_plan:
                        raise RuntimeError(
                            f"Video ({fmt_time(duration)}) is skip time ({fmt_time(cfg['skip'])}) ke liye chhoti hai."
                        )
                    meta_plan = [{"start": s, "end": e, "score": None, "reason": "Auto"} for s, e in raw_plan]

            plan = [(m["start"], m["end"]) for m in meta_plan]
            total_clips = len(plan)
            slots = [
                {
                    "index": i,
                    "start": fmt_time(m["start"]),
                    "end": fmt_time(m["end"]),
                    "duration": f"{int(round(m['end'] - m['start']))}s",
                    "score": m.get("score"),
                    "reason": m.get("reason") or "",
                    "status": "queued",
                }
                for i, m in enumerate(meta_plan, 1)
            ]
            msg_ready = (
                f"🔥 {total_clips} BEST highlights mil gaye! Clips render ho rahi hain..."
                if cfg["mode"] == "best"
                else f"{total_clips} clips render hone ke liye ready!"
            )
            update_job(job_id, slots=slots, progress=38, message=msg_ready)

            captions_on = bool(cfg.get("captions_on", True))
            script = cfg.get("script", "hinglish")
            has_audio = bool(media.get("has_audio"))

            for i, (s, e) in enumerate(plan, 1):
                if is_cancelled(job_id):
                    raise RuntimeError("Job cancel kar diya gaya.")

                base_pct = 38 + int(((i - 1) / total_clips) * 60)
                length = e - s
                words = []

                if i in per_clip_sources:
                    clip_src, clip_off, clip_media = per_clip_sources[i]
                    local_s = max(0.0, s - clip_off)
                    local_e = local_s + length
                    clip_has_audio = bool(clip_media.get("has_audio"))
                else:
                    clip_src, local_s, local_e, clip_has_audio = src, s, e, has_audio

                if captions_on and clip_has_audio:
                    update_slot(job_id, i, status="transcribing")
                    update_job(
                        job_id,
                        status="transcribing",
                        progress=base_pct,
                        message=f"Clip {i}/{total_clips} ({fmt_time(s)} → {fmt_time(e)}) ki Hinglish captions ban rahi hain...",
                    )
                    wav_path = os.path.join(job_dir, f"audio_{i}.wav")
                    try:
                        extract_clip_audio(clip_src, wav_path, local_s, length, job_id=job_id)
                        words = transcribe_clip_wav(wav_path, cfg.get("language"), script, cfg.get("model"), job_id)
                    finally:
                        try:
                            if os.path.exists(wav_path):
                                os.remove(wav_path)
                        except OSError:
                            pass
                        if IS_RENDER:
                            release_model()  # Free Whisper RAM before ffmpeg starts!

                if is_cancelled(job_id):
                    raise RuntimeError("Job cancel kar diya gaya.")

                update_slot(job_id, i, status="rendering", detail="0%")
                update_job(
                    job_id,
                    status="cutting",
                    progress=base_pct + int(15 / total_clips),
                    message=f"Clip {i}/{total_clips} render ho raha hai... 0%",
                )
                name = f"clip_{i}.mp4"

                def _on_clip_prog(cpct, elapsed_s, _i=i, _base=base_pct):
                    overall = _base + int((15 + cpct * 0.45) / total_clips)
                    update_slot(job_id, _i, status="rendering", detail=f"{cpct}% ({elapsed_s}s)")
                    update_job(
                        job_id,
                        status="cutting",
                        progress=min(99, overall),
                        message=f"Clip {_i}/{total_clips} render ho raha hai... {cpct}% ({elapsed_s}s)",
                    )

                bgm_path = find_bgm_file(cfg.get("bgm_id"))
                logo_path = find_logo_file(cfg.get("logo_id"))
                base_hook = (cfg.get("hook_title") or "").strip()
                eff_hook = (f"PART {i} · {base_hook}" if base_hook else f"PART {i}") if cfg.get("auto_parts") else base_hook
                res_label = make_clip(
                    clip_src, job_dir, name, local_s, local_e, words,
                    cfg["style"], cfg["quality"], cfg["framing"], clip_has_audio, script,
                    on_progress=_on_clip_prog,
                    crop_x=cfg.get("crop_x", 50),
                    cam_pos=cfg.get("cam_pos", "bl"),
                    cam_layout=cfg.get("cam_layout", "bottom"),
                    cam_ratio=cfg.get("cam_ratio", 38),
                    split_style=cfg.get("split_style", "pro_fill"),
                    cam_w_pct=cfg.get("cam_w_pct", 28),
                    cam_h_pct=cfg.get("cam_h_pct", 40),
                    cam_x_off=cfg.get("cam_x_off", 10),
                    cam_y_off=cfg.get("cam_y_off"),
                    game_cut_pct=cfg.get("game_cut_pct"),
                    game_x_pct=cfg.get("game_x_pct"),
                    game_y_pct=cfg.get("game_y_pct"),
                    game_w_pct=cfg.get("game_w_pct"),
                    game_h_pct=cfg.get("game_h_pct"),
                    seam_color=cfg.get("seam_color", "#ffd60a"),
                    audio_boost=bool(cfg.get("audio_boost", True)),
                    hook_title=eff_hook,
                    watermark=cfg.get("watermark", ""),
                    watermark_pos=cfg.get("watermark_pos", "br"),
                    watermark_opacity=cfg.get("watermark_opacity", 75),
                    auto_zoom=bool(cfg.get("auto_zoom", False)),
                    bgm_path=bgm_path,
                    bgm_vol=cfg.get("bgm_vol", 0.14),
                    job_id=job_id,
                    progress_bar=bool(cfg.get("progress_bar", False)),
                    progress_bar_color=cfg.get("progress_bar_color", "#ffd60a"),
                    logo_path=logo_path,
                    logo_pos=cfg.get("logo_pos", "tr"),
                    hook_sfx=bool(cfg.get("hook_sfx", False)),
                    jump_cut=bool(cfg.get("jump_cut", False)),
                )

                out_path = os.path.join(job_dir, name)
                thumb_name = f"thumb_{i}.jpg"
                thumb_path = os.path.join(job_dir, thumb_name)
                has_thumb = extract_thumbnail(out_path, thumb_path, length)
                joined_text = " ".join(w["text"] for w in words).strip()
                gen_title, gen_tags = generate_clip_meta(
                    joined_text,
                    hook_title=eff_hook,
                    reason=meta_plan[i - 1].get("reason") or "",
                )

                # Save per-clip metadata so user can edit captions / trim / re-style / export SRT!
                meta_file = os.path.join(job_dir, f"meta_{i}.json")
                try:
                    with open(meta_file, "w", encoding="utf-8") as mf:
                        json.dump({
                            "index": i,
                            "name": name,
                            "start": s,
                            "end": e,
                            "local_s": local_s,
                            "local_e": local_e,
                            "clip_has_audio": clip_has_audio,
                            "words": words,
                            "style": cfg["style"],
                            "quality": cfg["quality"],
                            "framing": cfg["framing"],
                            "script": script,
                            "crop_x": cfg.get("crop_x", 50),
                            "cam_pos": cfg.get("cam_pos", "bl"),
                            "cam_layout": cfg.get("cam_layout", "bottom"),
                            "cam_ratio": cfg.get("cam_ratio", 38),
                            "split_style": cfg.get("split_style", "pro_fill"),
                            "cam_w_pct": cfg.get("cam_w_pct", 28),
                            "cam_h_pct": cfg.get("cam_h_pct", 40),
                            "cam_x_off": cfg.get("cam_x_off", 10),
                            "cam_y_off": cfg.get("cam_y_off"),
                            "game_cut_pct": cfg.get("game_cut_pct"),
                            "game_x_pct": cfg.get("game_x_pct"),
                            "game_y_pct": cfg.get("game_y_pct"),
                            "game_w_pct": cfg.get("game_w_pct"),
                            "game_h_pct": cfg.get("game_h_pct"),
                            "seam_color": cfg.get("seam_color", "#ffd60a"),
                            "audio_boost": bool(cfg.get("audio_boost", True)),
                            "hook_title": eff_hook,
                            "watermark": cfg.get("watermark", ""),
                            "watermark_pos": cfg.get("watermark_pos", "br"),
                            "watermark_opacity": cfg.get("watermark_opacity", 75),
                            "auto_zoom": bool(cfg.get("auto_zoom", False)),
                            "progress_bar": bool(cfg.get("progress_bar", False)),
                            "progress_bar_color": cfg.get("progress_bar_color", "#ffd60a"),
                            "logo_id": cfg.get("logo_id") or "",
                            "logo_pos": cfg.get("logo_pos", "tr"),
                            "hook_sfx": bool(cfg.get("hook_sfx", False)),
                            "jump_cut": bool(cfg.get("jump_cut", False)),
                            "bgm_id": cfg.get("bgm_id") or "",
                            "bgm_vol": cfg.get("bgm_vol", 0.14),
                            "url": cfg.get("url") or "",
                            "upload_id": cfg.get("upload_id") or "",
                            "src_duration": float(duration or 0),
                            "title": gen_title,
                            "hashtags": gen_tags,
                            "reason": meta_plan[i - 1].get("reason") or "",
                        }, mf, ensure_ascii=False)
                except OSError:
                    pass

                out_meta = probe_media(out_path)
                size_mb = round(os.path.getsize(out_path) / (1024 * 1024), 1)
                if IS_RENDER:
                    gc.collect()
                clip_obj = {
                    "index": i,
                    "name": name,
                    "start": fmt_time(s),
                    "end": fmt_time(e),
                    "start_sec": round(float(s), 1),
                    "end_sec": round(float(e), 1),
                    "duration": f"{int(round(length))}s",
                    "size_mb": size_mb,
                    "resolution": res_label,
                    "has_audio": bool(out_meta.get("has_audio")),
                    "score": meta_plan[i - 1].get("score"),
                    "reason": meta_plan[i - 1].get("reason") or "",
                    "text": joined_text,
                    "title": gen_title,
                    "hashtags": gen_tags,
                    "thumb_url": f"/outputs/{job_id}/{thumb_name}" if has_thumb else "",
                    "srt_url": f"/api/jobs/{job_id}/srt/{i}" if words else "",
                    "can_edit": not IS_RENDER and bool(cfg.get("upload_id") or get_cached_video(cfg.get("url") or "", cfg["quality"])),
                    "url": f"/outputs/{job_id}/{name}",
                }

                # Push clip IMMEDIATELY so UI renders & plays it live while next clip builds!
                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["clips"].append(clip_obj)
                        for slot in JOBS[job_id].get("slots", []):
                            if slot["index"] == i:
                                slot["status"] = "done"
                                break
                        JOBS[job_id]["progress"] = 38 + int((i / total_clips) * 60)

            update_job(
                job_id,
                status="done",
                progress=100,
                message=f"Sab {total_clips} HD clips audio + captions ke saath ready hain!",
            )
    except Exception as ex:  # noqa: BLE001
        if is_cancelled(job_id):
            update_job(job_id, status="cancelled", progress=0, message="Job cancel kar diya gaya.")
        else:
            update_job(job_id, status="error", progress=0, message=str(ex) or "Kuch galat ho gaya.")
    finally:
        if locked:
            try:
                PIPE_LOCK.release()
            except RuntimeError:
                pass
        cleanup_temp(job_dir, keep_clips=True)
        # On Render (ephemeral/512MB) delete uploads immediately; on local PC keep so user can re-edit in 0s!
        if IS_RENDER and upload_dir and os.path.isdir(upload_dir):
            shutil.rmtree(upload_dir, ignore_errors=True)


# ---------------------------------------------------------------- routes

@app.route("/")
def index():
    resp = app.send_static_file("index.html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/healthz")
def healthz():
    engine = "groq" if (os.environ.get("GROQ_API_KEY") or "").strip() else "local"
    return jsonify(ok=True, model=default_model_name(), cloud_free=IS_RENDER, whisper_engine=engine, encoder=detect_hw_encoder())


@app.route("/api/info")
def video_info():
    url = (request.args.get("url") or "").strip()
    if not valid_url(url):
        return jsonify(error="Sahi video link daalo"), 400
    if to_direct_media_url(url):
        return jsonify(
            title="Direct Video / Cloud Link",
            uploader="Direct Link (Cloud Ready ✓)",
            duration=0,
            duration_str="Auto-detect",
            thumbnail="",
            max_height=0,
            is_live=False,
        )
    if not is_youtube_url(url):
        return jsonify(error="Info preview sirf YouTube links ke liye hai — direct MP4/Drive/Dropbox link par seedha 'Clips Banao' dabao!"), 400
    opts = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
    }
    js_rt = detect_js_runtimes()
    if js_rt:
        opts["js_runtimes"] = js_rt
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalize_yt_url(url), download=False)
        duration = float(info.get("duration") or 0)
        heights = [f.get("height") for f in (info.get("formats") or []) if f.get("height")]
        max_h = max(heights) if heights else 0
        return jsonify(
            title=info.get("title") or "YouTube Video",
            uploader=info.get("uploader") or "",
            duration=duration,
            duration_str=fmt_time(duration) if duration else "Unknown",
            thumbnail=info.get("thumbnail") or "",
            max_height=max_h,
            is_live=bool(info.get("is_live")),
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify(error=friendly_yt_error(exc)), 400


@app.route("/api/upload", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify(error="Koi video file select nahi hui"), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify(error="Koi video file select nahi hui"), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in UPLOAD_EXTS:
        return jsonify(error="Sirf video files supported hain (.mp4, .mov, .mkv, .webm)"), 400

    upload_id = uuid.uuid4().hex[:12]
    up_dir = os.path.join(OUT_DIR, f"up_{upload_id}")
    os.makedirs(up_dir, exist_ok=True)
    save_path = os.path.join(up_dir, f"source{ext}")
    try:
        f.save(save_path)
        media = probe_media(save_path)
        if media["duration"] <= 0 or media["width"] <= 0:
            shutil.rmtree(up_dir, ignore_errors=True)
            return jsonify(error="Ye video file corrupt hai ya read nahi ho payi"), 400
        return jsonify(
            upload_id=upload_id,
            filename=os.path.basename(f.filename),
            duration=media["duration"],
            duration_str=fmt_time(media["duration"]),
            width=media["width"],
            height=media["height"],
            has_audio=media["has_audio"],
        )
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(up_dir, ignore_errors=True)
        return jsonify(error=f"Upload error: {exc}"), 500


@app.route("/api/analyze", methods=["POST"])
def analyze_upload():
    """Analyzes an already-uploaded video and returns the top N best highlight timestamps."""
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    src = find_upload_file(upload_id)
    if not src:
        return jsonify(error="Pehle video upload karo"), 400
    try:
        count = clamp(int(data.get("count", 3)), 1, 20)
        clip_len = clamp(int(parse_time_sec(data.get("clip_len", 30)) or 30), 5, 300)
        skip = clamp(float(parse_time_sec(data.get("skip", 0)) or 0), 0.0, 14400.0)
    except (TypeError, ValueError):
        return jsonify(error="Invalid analyze settings"), 400

    media = probe_media(src)
    if media["duration"] <= 0:
        return jsonify(error="Video duration read nahi ho payi"), 400

    highlights = find_best_highlights(
        src,
        media["duration"],
        count=count,
        clip_len=clip_len,
        skip=skip,
        has_audio=bool(media.get("has_audio")),
        low_ram=IS_RENDER,
    )
    out = [
        {
            "start": h["start"],
            "end": h["end"],
            "start_str": fmt_time(h["start"]),
            "end_str": fmt_time(h["end"]),
            "duration": int(round(h["end"] - h["start"])),
            "score": h["score"],
            "reason": h["reason"],
        }
        for h in highlights
    ]
    return jsonify(highlights=out, duration=media["duration"])


@app.route("/api/jobs", methods=["POST"])
def create_job():
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    url = (data.get("url") or "").strip()
    if upload_id:
        if not find_upload_file(upload_id):
            return jsonify(error="Uploaded video expire ho gayi. Dobara upload karo."), 400
    elif not valid_url(url):
        return jsonify(error="Sahi video link daalo (YouTube, Google Drive, Dropbox, direct MP4) ya file upload karo"), 400

    mode = (data.get("mode") or "best").strip().lower()
    if mode not in ("best", "custom", "auto"):
        mode = "best"

    quality = (data.get("quality") or "high").strip().lower()
    if quality not in QUALITY_PRESETS:
        quality = "high"

    framing = (data.get("framing") or "crop").strip().lower()
    if framing not in ("crop", "blur", "split"):
        framing = "crop"

    try:
        crop_x = clamp(float(data.get("crop_x", 50)), 0.0, 100.0)
    except (TypeError, ValueError):
        crop_x = 50.0

    cam_pos = (data.get("cam_pos") or "bl").strip().lower()
    if cam_pos not in ("bl", "br", "tl", "tr", "bc"):
        cam_pos = "bl"

    cam_layout = (data.get("cam_layout") or "top").strip().lower()
    if cam_layout not in ("bottom", "top"):
        cam_layout = "top"

    split_style = (data.get("split_style") or "pro_fill").strip().lower()
    if split_style not in ("pro_fill", "lr", "full_cam", "corner", "game_only", "side_by_side", "pip_tl", "pip_tr", "pip_bl", "pip_br", "pip_circle"):
        split_style = "pro_fill"

    try:
        cam_ratio = int(clamp(float(data.get("cam_ratio", 38)), 28.0, 55.0))
    except (TypeError, ValueError):
        cam_ratio = 38

    try:
        cam_w_pct = int(clamp(float(data.get("cam_w_pct", 28)), 14.0, 60.0))
    except (TypeError, ValueError):
        cam_w_pct = 28

    try:
        cam_h_pct = int(clamp(float(data.get("cam_h_pct", 40)), 18.0, 75.0))
    except (TypeError, ValueError):
        cam_h_pct = 40

    try:
        cam_x_off = int(clamp(float(data.get("cam_x_off", 10)), 0.0, 86.0))
    except (TypeError, ValueError):
        cam_x_off = 10

    raw_cy = data.get("cam_y_off")
    cam_y_off = int(clamp(float(raw_cy), 0.0, 82.0)) if raw_cy is not None and str(raw_cy).strip() != "" else None
    raw_gc = data.get("game_cut_pct")
    game_cut_pct = int(clamp(float(raw_gc), 0.0, 62.0)) if raw_gc is not None and str(raw_gc).strip() != "" else None

    def _opt_pct(key, lo, hi):
        v = data.get(key)
        if v is None or str(v).strip() == "":
            return None
        try:
            return int(clamp(float(v), lo, hi))
        except (TypeError, ValueError):
            return None

    game_x_pct = _opt_pct("game_x_pct", 0.0, 88.0)
    game_y_pct = _opt_pct("game_y_pct", 0.0, 85.0)
    game_w_pct = _opt_pct("game_w_pct", 12.0, 100.0)
    game_h_pct = _opt_pct("game_h_pct", 15.0, 100.0)
    seam_color = (data.get("seam_color") or "#ffd60a").strip()
    if not HEX_RE.match(seam_color):
        seam_color = "#ffd60a"

    script = (data.get("script") or "hinglish").strip().lower()
    if script not in ("hinglish", "hindi", "english"):
        script = "hinglish"

    model_name = (data.get("model") or default_model_name()).strip().lower()
    if IS_RENDER and model_name not in ("tiny", "base"):
        model_name = "tiny"
    if model_name not in ALLOWED_MODELS:
        model_name = default_model_name()

    style = data.get("style") or {}
    style["bg"] = "none"  # strictly NO background behind captions

    cfg = {
        "url": url,
        "upload_id": upload_id or None,
        "mode": mode,
        "quality": quality,
        "framing": framing,
        "crop_x": crop_x,
        "cam_pos": cam_pos,
        "cam_layout": cam_layout,
        "cam_ratio": cam_ratio,
        "split_style": split_style,
        "cam_w_pct": cam_w_pct,
        "cam_h_pct": cam_h_pct,
        "cam_x_off": cam_x_off,
        "cam_y_off": cam_y_off,
        "game_cut_pct": game_cut_pct,
        "game_x_pct": game_x_pct,
        "game_y_pct": game_y_pct,
        "game_w_pct": game_w_pct,
        "game_h_pct": game_h_pct,
        "seam_color": seam_color,
        "audio_boost": bool(data.get("audio_boost", True)),
        "hook_title": (data.get("hook_title") or "").strip()[:80],
        "watermark": (data.get("watermark") or "").strip()[:40],
        "watermark_pos": (data.get("watermark_pos") or "br").strip().lower(),
        "watermark_opacity": int(clamp(float(data.get("watermark_opacity", 75) or 75), 15, 100)),
        "auto_zoom": bool(data.get("auto_zoom", False)),
        "progress_bar": bool(data.get("progress_bar", False)),
        "progress_bar_color": (data.get("progress_bar_color") or "#ffd60a").strip(),
        "logo_id": (data.get("logo_id") or "").strip(),
        "logo_pos": (data.get("logo_pos") or "tr").strip().lower(),
        "hook_sfx": bool(data.get("hook_sfx", False)),
        "auto_parts": bool(data.get("auto_parts", False)),
        "jump_cut": bool(data.get("jump_cut", False)),
        "bgm_id": (data.get("bgm_id") or "").strip(),
        "bgm_vol": clamp(float(data.get("bgm_vol", 14) or 14) / 100.0, 0.02, 0.8),
        "script": script,
        "model": model_name,
        "language": (data.get("language") or "").strip() or None,
        "captions_on": bool(data.get("captions_on", True)),
        "style": style,
    }

    if mode == "custom":
        raw_ranges = data.get("ranges") or []
        if not isinstance(raw_ranges, list) or not raw_ranges:
            return jsonify(error="Kam se kam ek Start/End time range daalo"), 400
        parsed = []
        for idx, r in enumerate(raw_ranges[:20], 1):
            s = parse_time_sec((r or {}).get("start"))
            e = parse_time_sec((r or {}).get("end"))
            dur = parse_time_sec((r or {}).get("duration"))
            if s is None:
                return jsonify(error=f"Clip {idx} ka start time sahi format mein daalo (jaise 0:30 ya 30)"), 400
            if e is None and dur is not None:
                e = s + dur
            if e is None:
                return jsonify(error=f"Clip {idx} ka end time ya duration daalo"), 400
            if e <= s:
                return jsonify(error=f"Clip {idx} ka end time start time se bada hona chahiye"), 400
            if e - s < 2:
                return jsonify(error=f"Clip {idx} kam se kam 2 second ka hona chahiye"), 400
            if e - s > 300:
                return jsonify(error=f"Clip {idx} maximum 5 minute (300s) ka ho sakta hai"), 400
            parsed.append({"start": s, "end": e})
        cfg["ranges"] = parsed
    else:
        try:
            clip_len = clamp(int(parse_time_sec(data.get("clip_len", 30)) or 30), 5, 300)
            count = clamp(int(data.get("count", 3)), 1, 20)
            skip = clamp(float(parse_time_sec(data.get("skip", 0)) or 0), 0.0, 14400.0)
        except (TypeError, ValueError):
            return jsonify(error="Auto clip settings mein galat value hai"), 400
        cfg["clip_len"] = clip_len
        cfg["count"] = count
        cfg["skip"] = skip

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 1,
            "message": "Queue mein hai...",
            "clips": [],
            "slots": [],
            "cancel_requested": False,
            "created_at": time.time(),
        }
    threading.Thread(target=run_job, args=(job_id, cfg), daemon=True).start()
    return jsonify(id=job_id)


@app.route("/api/jobs/<job_id>")
def job_status(job_id):
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="Invalid job ID"), 400
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify(error="Job nahi mila"), 404
        return jsonify({k: v for k, v in job.items() if k not in ("cancel_requested", "created_at")})


@app.route("/api/find_facecam", methods=["POST"])
def find_facecam():
    """Auto-detects streamer webcam corner/box using pure ffmpeg + numpy (skin-tone + temporal stability)."""
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    url = (data.get("url") or "").strip()
    quality = (data.get("quality") or "high").strip().lower()
    src = find_upload_file(upload_id) if upload_id else get_cached_video(url, quality)
    if not src:
        return jsonify(error="Facecam find karne ke liye pehle video upload karo!"), 400
    media = probe_media(src)
    dur = float(media.get("duration") or 0)
    if dur <= 0:
        return jsonify(error="Video duration read nahi hui"), 400

    W, H = 160, 90
    frames = []
    for frac in (0.15, 0.40, 0.65):
        sec = clamp(dur * frac, 0.3, max(0.4, dur - 0.5))
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{sec:.2f}", "-i", src,
            "-frames:v", "1", "-vf", f"scale={W}:{H}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
        if res.returncode == 0 and len(res.stdout) == W * H * 3:
            frames.append(np.frombuffer(res.stdout, dtype=np.uint8).reshape((H, W, 3)).astype(np.float32))
    if not frames:
        return jsonify(error="Video frame extract nahi ho paya"), 500

    # Average skin-tone mask + low-motion (static webcam wall/chair) map
    skin_acc = np.zeros((H, W), dtype=np.float32)
    for fr in frames:
        r, g, b = fr[:, :, 0], fr[:, :, 1], fr[:, :, 2]
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        # Warm skin-tone detector (works well on Indian & global skin tones under stream lighting!)
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
        mask = (r > 70) & (g > 35) & (b > 20) & ((mx - mn) > 12) & (cb >= 75) & (cb <= 129) & (cr >= 131) & (cr <= 176)
        skin_acc += mask.astype(np.float32)
    skin_map = skin_acc / len(frames)

    if len(frames) >= 2:
        motion = np.mean([np.mean(np.abs(frames[i] - frames[i - 1]), axis=2) for i in range(1, len(frames))], axis=0)
        stability = 1.0 - np.clip(motion / 60.0, 0.0, 1.0)
    else:
        stability = np.full((H, W), 0.5, dtype=np.float32)

    # 5 candidate webcam regions: (id, x0, y0, x1, y1) in fractional coords
    candidates = [
        ("bl", 0.02, 0.55, 0.40, 1.00),
        ("br", 0.60, 0.55, 0.98, 1.00),
        ("tl", 0.02, 0.00, 0.40, 0.45),
        ("tr", 0.60, 0.00, 0.98, 0.45),
        ("bc", 0.30, 0.55, 0.70, 1.00),
    ]
    best = None
    for cid, fx0, fy0, fx1, fy1 in candidates:
        x0, x1 = int(fx0 * W), int(fx1 * W)
        y0, y1 = int(fy0 * H), int(fy1 * H)
        s_roi = skin_map[y0:y1, x0:x1]
        st_roi = stability[y0:y1, x0:x1]
        score = float(np.mean(s_roi) * 2.4 + np.mean(st_roi) * 0.45)
        if best is None or score > best[0]:
            # Tighten around strongest skin centroid inside the winning region
            ys, xs = np.where(s_roi > 0.3)
            if xs.size >= 12:
                cx_rel = float(np.median(xs))
                cx_abs = (x0 + cx_rel) / W
                w_pct = int(clamp(round(max(24.0, (np.percentile(xs, 92) - np.percentile(xs, 8)) / W * 100.0 + 12.0)), 22, 42))
                x_pct = int(clamp(round(cx_abs * 100.0 - w_pct / 2.0), 0, 100 - w_pct))
                h_pct = int(clamp(round((y1 - y0) / H * 100.0), 34, 48))
                y_pct = int(clamp(round(fy0 * 100.0), 0, 100 - h_pct))
            else:
                w_pct, h_pct = 28, 40
                x_pct = int(clamp(round(fx0 * 100.0 + (4 if cid == "bl" else 6)), 0, 100 - w_pct))
                y_pct = int(clamp(round(fy0 * 100.0), 0, 100 - h_pct))
            best = (score, cid, x_pct, y_pct, w_pct, h_pct)

    score, cid, x_pct, y_pct, w_pct, h_pct = best
    return jsonify(
        found=True,
        cam_pos=cid,
        cam_x_off=x_pct,
        cam_y_off=y_pct,
        cam_w_pct=w_pct,
        cam_h_pct=h_pct,
        confidence=int(clamp(round(score * 100), 35, 98)),
    )


@app.route("/api/snapshot", methods=["POST"])
def grab_snapshot():
    """Returns a single JPEG frame from uploaded/cached video so user can preview exact crop boxes."""
    import base64
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    url = (data.get("url") or "").strip()
    quality = (data.get("quality") or "high").strip().lower()
    src = find_upload_file(upload_id) if upload_id else get_cached_video(url, quality)
    if not src:
        return jsonify(error="Real frame preview ke liye pehle video upload karo (ya ek baar clip banao)"), 400
    media = probe_media(src)
    dur = media["duration"]
    if dur <= 0:
        return jsonify(error="Video duration read nahi hui"), 400
    ts = data.get("at")
    if ts is None or str(ts).strip() == "":
        sec = min(max(1.0, dur * 0.15), max(0.5, dur - 1.0))
    else:
        parsed = parse_time_sec(ts)
        sec = clamp(parsed if parsed is not None else 2.0, 0.0, max(0.1, dur - 0.5))

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{sec:.2f}",
        "-i", src,
        "-frames:v", "1",
        "-vf", "scale=640:-2",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
    if res.returncode != 0 or not res.stdout:
        return jsonify(error="Frame extract nahi ho paya"), 500
    b64 = base64.b64encode(res.stdout).decode("ascii")
    return jsonify(image=f"data:image/jpeg;base64,{b64}", width=media["width"], height=media["height"], at=round(sec, 1), duration=round(dur, 1))


@app.route("/api/logo", methods=["POST"])
def upload_logo():
    """Uploads an optional transparent PNG/WebP channel logo to burn in a corner."""
    if "file" not in request.files:
        return jsonify(error="Koi logo file select nahi hui"), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify(error="Koi logo file select nahi hui"), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in LOGO_EXTS:
        return jsonify(error="Sirf image files supported hain (.png, .webp, .jpg)"), 400
    logo_id = uuid.uuid4().hex[:12]
    ldir = os.path.join(OUT_DIR, f"logo_{logo_id}")
    os.makedirs(ldir, exist_ok=True)
    save_path = os.path.join(ldir, f"logo{ext}")
    try:
        f.save(save_path)
        if os.path.getsize(save_path) == 0:
            shutil.rmtree(ldir, ignore_errors=True)
            return jsonify(error="Logo file khaali hai"), 400
        return jsonify(logo_id=logo_id, filename=os.path.basename(f.filename))
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(ldir, ignore_errors=True)
        return jsonify(error=f"Logo upload error: {exc}"), 500


@app.route("/api/waveform", methods=["POST"])
def get_waveform():
    """Returns ~80 normalized audio loudness bars so user can click hype peaks directly."""
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    url = (data.get("url") or "").strip()
    quality = (data.get("quality") or "high").strip().lower()
    src = find_upload_file(upload_id) if upload_id else get_cached_video(url, quality)
    if not src:
        return jsonify(error="Peak graph ke liye pehle video upload karo!"), 400
    media = probe_media(src)
    dur = float(media.get("duration") or 0)
    if dur <= 0 or not media.get("has_audio"):
        return jsonify(error="Video me audio stream nahi mili"), 400
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", src,
        "-vn", "-ac", "1", "-ar", "4000", "-f", "s16le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
    if res.returncode != 0 or not res.stdout:
        return jsonify(error="Audio waveform scan nahi ho paya"), 500
    arr = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
    n_bins = 80
    if arr.size < n_bins:
        return jsonify(error="Audio bahut chhoti hai"), 400
    chunk_sz = arr.size // n_bins
    trimmed = arr[:chunk_sz * n_bins].reshape(n_bins, chunk_sz)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    mx = float(np.max(rms)) or 1.0
    bars = [int(clamp(round((float(v) / mx) * 100), 4, 100)) for v in rms]
    return jsonify(bars=bars, duration=round(dur, 1))


@app.route("/api/preview9x16", methods=["POST"])
def preview_9x16():
    """Renders 1 exact 9:16 JPEG snapshot with current split + watermark + logo + progress bar + font/captions."""
    import base64
    import tempfile
    data = request.get_json(force=True, silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    url = (data.get("url") or "").strip()
    quality = (data.get("quality") or "high").strip().lower()
    src = find_upload_file(upload_id) if upload_id else get_cached_video(url, quality)
    if not src:
        return jsonify(error="9:16 exact preview ke liye pehle video upload karo!"), 400
    media = probe_media(src)
    dur = float(media.get("duration") or 0)
    if dur <= 0:
        return jsonify(error="Video duration read nahi hui"), 400
    req_at = parse_time_sec(data.get("at")) if data.get("at") is not None else None
    sec = clamp(req_at if req_at is not None else min(max(1.0, dur * 0.15), max(0.5, dur - 1.0)), 0.0, max(0.1, dur - 1.2))
    style = data.get("style") or {}
    style["bg"] = "none"
    script = (data.get("script") or "hinglish").strip().lower()
    sample_words = (
        [{"start": 0.0, "end": 0.4, "text": "bhai"}, {"start": 0.4, "end": 0.9, "text": "ye"}, {"start": 0.9, "end": 1.6, "text": "aag"}, {"start": 1.6, "end": 2.2, "text": "hai!"}]
        if script != "english"
        else [{"start": 0.0, "end": 0.4, "text": "Wait"}, {"start": 0.4, "end": 0.9, "text": "for"}, {"start": 0.9, "end": 1.6, "text": "this"}, {"start": 1.6, "end": 2.2, "text": "moment!"}]
    )
    tmp_dir = tempfile.mkdtemp(prefix="prev916_")
    try:
        logo_path = find_logo_file((data.get("logo_id") or "").strip())
        hk = (data.get("hook_title") or "").strip()
        if data.get("auto_parts"):
            hk = f"PART 1 · {hk}" if hk else "PART 1"
        make_clip(
            src, tmp_dir, "prev.mp4", sec, sec + 1.1, sample_words,
            style, "fast", (data.get("framing") or "split"), False, script,
            crop_x=data.get("crop_x", 50), cam_pos=data.get("cam_pos", "bl"),
            cam_layout=data.get("cam_layout", "bottom"), cam_ratio=data.get("cam_ratio", 38),
            split_style=data.get("split_style", "pro_fill"), cam_w_pct=data.get("cam_w_pct", 28),
            cam_h_pct=data.get("cam_h_pct", 40), cam_x_off=data.get("cam_x_off", 10),
            cam_y_off=data.get("cam_y_off"), game_cut_pct=data.get("game_cut_pct"),
            game_x_pct=data.get("game_x_pct"), game_y_pct=data.get("game_y_pct"),
            game_w_pct=data.get("game_w_pct"), game_h_pct=data.get("game_h_pct"),
            seam_color=data.get("seam_color", "#ffd60a"),
            audio_boost=False, hook_title=hk,
            watermark=(data.get("watermark") or "").strip()[:40],
            watermark_pos=data.get("watermark_pos", "br"),
            watermark_opacity=data.get("watermark_opacity", 75),
            auto_zoom=False, bgm_path=None,
            progress_bar=bool(data.get("progress_bar", False)),
            progress_bar_color=data.get("progress_bar_color", "#ffd60a"),
            logo_path=logo_path, logo_pos=data.get("logo_pos", "tr"),
            hook_sfx=False, jump_cut=False,
        )
        res = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", "0.55", "-i", os.path.join(tmp_dir, "prev.mp4"),
             "-frames:v", "1", "-vf", "scale=540:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "pipe:1"],
            capture_output=True, timeout=15, check=False,
        )
        if res.returncode != 0 or not res.stdout:
            return jsonify(error="Preview render nahi ho paya"), 500
        b64 = base64.b64encode(res.stdout).decode("ascii")
        return jsonify(image=f"data:image/jpeg;base64,{b64}", at=round(sec, 1))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.route("/api/bgm", methods=["POST"])
def upload_bgm():
    """Uploads an optional background music track (MP3/M4A/WAV) to mix low under voice."""
    if "file" not in request.files:
        return jsonify(error="Koi audio file select nahi hui"), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify(error="Koi audio file select nahi hui"), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in BGM_EXTS:
        return jsonify(error="Sirf audio files supported hain (.mp3, .m4a, .wav, .ogg, .aac)"), 400
    bgm_id = uuid.uuid4().hex[:12]
    bdir = os.path.join(OUT_DIR, f"bgm_{bgm_id}")
    os.makedirs(bdir, exist_ok=True)
    save_path = os.path.join(bdir, f"track{ext}")
    try:
        f.save(save_path)
        if os.path.getsize(save_path) == 0:
            shutil.rmtree(bdir, ignore_errors=True)
            return jsonify(error="Audio file khaali hai"), 400
        return jsonify(bgm_id=bgm_id, filename=os.path.basename(f.filename))
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(bdir, ignore_errors=True)
        return jsonify(error=f"BGM upload error: {exc}"), 500


@app.route("/api/jobs/<job_id>/srt/<int:idx>")
def download_clip_srt(job_id, idx):
    """Exports clean .srt subtitle file for one clip."""
    from flask import Response
    if not JOB_ID_RE.match(job_id) or idx < 1 or idx > 20:
        return jsonify(error="Invalid request"), 400
    meta_file = os.path.join(OUT_DIR, job_id, f"meta_{idx}.json")
    if not os.path.isfile(meta_file):
        return jsonify(error="Subtitle metadata nahi mili"), 404
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    max_w = int((meta.get("style") or {}).get("max_words", 4))
    srt_text = build_srt(meta.get("words") or [], max_words=max_w)
    if not srt_text:
        return jsonify(error="Is clip me captions nahi hain"), 404
    return Response(
        srt_text,
        mimetype="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="clip_{idx}.srt"'},
    )


@app.route("/api/jobs/<job_id>/rerender/<int:idx>", methods=["POST"])
def rerender_clip(job_id, idx):
    """Quickly re-renders one clip with edited captions and/or adjusted start/end trim (~4s!)."""
    if not JOB_ID_RE.match(job_id) or idx < 1 or idx > 20:
        return jsonify(error="Invalid request"), 400
    job_dir = os.path.join(OUT_DIR, job_id)
    meta_file = os.path.join(job_dir, f"meta_{idx}.json")
    if not os.path.isfile(meta_file):
        return jsonify(error="Clip metadata nahi mili (purani clip ya cloud restart)"), 404
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    data = request.get_json(force=True, silent=True) or {}
    new_text = (data.get("text") or "").strip()

    src = find_upload_file(meta.get("upload_id")) if meta.get("upload_id") else get_cached_video(meta.get("url") or "", meta.get("quality") or "high")
    if not src:
        return jsonify(error="Source video cache mein nahi hai. Nayi job banao."), 400

    src_media = probe_media(src)
    src_dur = float(src_media.get("duration") or meta.get("src_duration") or 0)
    old_ls = float(meta.get("local_s", meta["start"]))
    old_le = float(meta.get("local_e", meta["end"]))
    old_s = float(meta["start"])
    offset = old_s - old_ls

    req_s = parse_time_sec(data.get("start_sec")) if data.get("start_sec") is not None else None
    req_e = parse_time_sec(data.get("end_sec")) if data.get("end_sec") is not None else None
    new_s = old_s if req_s is None else float(req_s)
    new_e = float(meta["end"]) if req_e is None else float(req_e)
    new_ls = max(0.0, new_s - offset)
    new_le = new_e - offset
    if src_dur > 2.0:
        new_ls = clamp(new_ls, 0.0, src_dur - 2.0)
        new_le = clamp(new_le, new_ls + 2.0, src_dur)
    else:
        new_le = max(new_ls + 2.0, new_le)
    new_s = new_ls + offset
    new_e = new_le + offset
    new_len = max(2.0, new_le - new_ls)

    old_words = meta.get("words") or []
    if new_text:
        t_start = old_words[0]["start"] if old_words else 0.1
        t_end = min(new_len - 0.1, old_words[-1]["end"]) if old_words else max(1.0, new_len - 0.2)
        if t_end <= t_start:
            t_start, t_end = 0.1, max(1.0, new_len - 0.2)
        toks = [t for t in new_text.split() if t.strip()]
        step = max(0.08, (t_end - t_start) / max(1, len(toks)))
        new_words = [
            {"start": round(t_start + k * step, 3), "end": round(min(new_len, t_start + (k + 1) * step), 3), "text": tok}
            for k, tok in enumerate(toks)
        ]
    else:
        # Keep existing words shifted by trim delta if text wasn't changed
        delta = new_ls - old_ls
        new_words = [
            {"start": round(max(0.0, w["start"] - delta), 3), "end": round(min(new_len, w["end"] - delta), 3), "text": w["text"]}
            for w in old_words if (w["end"] - delta) > 0.05 and (w["start"] - delta) < new_len
        ]

    wm_text = data.get("watermark") if data.get("watermark") is not None else meta.get("watermark", "")
    new_style = meta["style"]
    if isinstance(data.get("style"), dict):
        new_style = dict(data["style"])
        new_style["bg"] = "none"
    new_hook = meta.get("hook_title", "") if data.get("hook_title") is None else str(data.get("hook_title") or "").strip()[:80]
    new_zoom = bool(meta.get("auto_zoom", False)) if data.get("auto_zoom") is None else bool(data.get("auto_zoom"))
    new_pbar = bool(meta.get("progress_bar", False)) if data.get("progress_bar") is None else bool(data.get("progress_bar"))
    new_sfx = bool(meta.get("hook_sfx", False)) if data.get("hook_sfx") is None else bool(data.get("hook_sfx"))
    new_jc = bool(meta.get("jump_cut", False)) if data.get("jump_cut") is None else bool(data.get("jump_cut"))
    new_logo_id = meta.get("logo_id", "") if data.get("logo_id") is None else str(data.get("logo_id") or "").strip()
    bgm_path = find_bgm_file(meta.get("bgm_id"))
    logo_path = find_logo_file(new_logo_id)
    with PIPE_LOCK:
        make_clip(
            src, job_dir, meta["name"], new_ls, new_le, new_words,
            new_style, meta["quality"], meta["framing"], bool(meta.get("clip_has_audio")), meta["script"],
            crop_x=meta.get("crop_x", 50), cam_pos=meta.get("cam_pos", "bl"),
            cam_layout=meta.get("cam_layout", "bottom"), cam_ratio=meta.get("cam_ratio", 38),
            split_style=meta.get("split_style", "pro_fill"), cam_w_pct=meta.get("cam_w_pct", 28),
            cam_h_pct=meta.get("cam_h_pct", 40), cam_x_off=meta.get("cam_x_off", 10),
            cam_y_off=meta.get("cam_y_off"), game_cut_pct=meta.get("game_cut_pct"),
            game_x_pct=meta.get("game_x_pct"), game_y_pct=meta.get("game_y_pct"),
            game_w_pct=meta.get("game_w_pct"), game_h_pct=meta.get("game_h_pct"),
            seam_color=meta.get("seam_color", "#ffd60a"),
            audio_boost=bool(meta.get("audio_boost", True)),
            hook_title=new_hook,
            watermark=str(wm_text or "").strip()[:40],
            watermark_pos=meta.get("watermark_pos", "br"),
            watermark_opacity=meta.get("watermark_opacity", 75),
            auto_zoom=new_zoom,
            bgm_path=bgm_path,
            bgm_vol=meta.get("bgm_vol", 0.14),
            progress_bar=new_pbar,
            progress_bar_color=meta.get("progress_bar_color", "#ffd60a"),
            logo_path=logo_path,
            logo_pos=meta.get("logo_pos", "tr"),
            hook_sfx=new_sfx,
            jump_cut=new_jc,
        )

    joined_text = " ".join(w["text"] for w in new_words).strip()
    gen_title, gen_tags = generate_clip_meta(joined_text, hook_title=new_hook, reason=meta.get("reason", ""))
    out_path = os.path.join(job_dir, meta["name"])
    thumb_name = f"thumb_{idx}.jpg"
    has_thumb = extract_thumbnail(out_path, os.path.join(job_dir, thumb_name), new_len)

    meta["words"] = new_words
    meta["style"] = new_style
    meta["hook_title"] = new_hook
    meta["auto_zoom"] = new_zoom
    meta["progress_bar"] = new_pbar
    meta["hook_sfx"] = new_sfx
    meta["jump_cut"] = new_jc
    meta["logo_id"] = new_logo_id
    meta["start"] = new_s
    meta["end"] = new_e
    meta["local_s"] = new_ls
    meta["local_e"] = new_le
    meta["watermark"] = str(wm_text or "").strip()[:40]
    meta["title"] = gen_title
    meta["hashtags"] = gen_tags
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    bust = int(time.time())
    return jsonify(
        ok=True,
        url=f"/outputs/{job_id}/{meta['name']}?v={bust}",
        thumb_url=(f"/outputs/{job_id}/{thumb_name}?v={bust}" if has_thumb else ""),
        srt_url=(f"/api/jobs/{job_id}/srt/{idx}" if new_words else ""),
        text=joined_text,
        title=gen_title,
        hashtags=gen_tags,
        start=fmt_time(new_s),
        end=fmt_time(new_e),
        start_sec=round(new_s, 1),
        end_sec=round(new_e, 1),
        size_mb=round(os.path.getsize(out_path) / (1024 * 1024), 1),
    )


@app.route("/api/jobs/<job_id>/zip")
def download_job_zip(job_id):
    """Bundles all clip_*.mp4 in a job folder into a single 1-click ZIP download (disk-backed, low RAM)."""
    import tempfile
    from flask import send_file
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="Invalid job ID"), 400
    job_dir = os.path.join(OUT_DIR, job_id)
    if not os.path.isdir(job_dir):
        return jsonify(error="Job folder nahi mila"), 404
    clips = sorted(n for n in os.listdir(job_dir) if CLIP_NAME_RE.match(n))
    if not clips:
        return jsonify(error="Koi clip nahi mili"), 404
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp_path = tmp.name
    tmp.close()
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in clips:
            zf.write(os.path.join(job_dir, name), arcname=name)
    resp = send_file(tmp_path, mimetype="application/zip", as_attachment=True, download_name=f"yt_clips_{job_id[:6]}.zip")
    resp.call_on_close(lambda: os.path.exists(tmp_path) and os.remove(tmp_path))
    return resp


@app.route("/api/jobs/<job_id>", methods=["DELETE"])
def delete_job(job_id):
    """Deletes one job's clips + its uploaded/downloaded source videos immediately."""
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="Invalid job ID"), 400
    if job_id in _active_job_ids():
        return jsonify(error="Job abhi chal raha hai — pehle Cancel dabao"), 409
    freed = _delete_job_and_source(job_id, remove_source=True)
    return jsonify(ok=True, freed_mb=round(freed / (1024 * 1024), 1))


@app.route("/api/cleanup", methods=["POST"])
def cleanup_current():
    """Deletes current job's clips + optional uploaded/cached downloaded video right after user downloads."""
    data = request.get_json(force=True, silent=True) or {}
    freed = 0
    jid = (data.get("job_id") or "").strip()
    if jid and JOB_ID_RE.match(jid) and jid not in _active_job_ids():
        freed += _delete_job_and_source(jid, remove_source=True)
    uid = (data.get("upload_id") or "").strip()
    if uid and JOB_ID_RE.match(uid):
        ud = os.path.join(OUT_DIR, f"up_{uid}")
        if os.path.isdir(ud):
            freed += _dir_size(ud)
            shutil.rmtree(ud, ignore_errors=True)
    url = (data.get("url") or "").strip()
    if url:
        for qk in QUALITY_PRESETS:
            try:
                cp = os.path.join(CACHE_DIR, f"{cache_key(url, qk)}.mp4")
                if os.path.isfile(cp):
                    freed += os.path.getsize(cp)
                    os.remove(cp)
            except Exception:  # noqa: BLE001
                pass
    return jsonify(ok=True, freed_mb=round(freed / (1024 * 1024), 1))


@app.route("/api/cleanup_all", methods=["POST"])
def cleanup_all_storage():
    """Wipes ALL finished clips, downloaded _cache videos, uploads, BGM, and logos immediately."""
    active = _active_job_ids()
    freed = 0
    if os.path.isdir(OUT_DIR):
        for name in os.listdir(OUT_DIR):
            if name in active or name == "_sfx_hook.wav":
                continue
            full = os.path.join(OUT_DIR, name)
            try:
                if name == "_cache" and os.path.isdir(full):
                    for fn in os.listdir(full):
                        fp = os.path.join(full, fn)
                        if os.path.isfile(fp):
                            freed += os.path.getsize(fp)
                            os.remove(fp)
                elif os.path.isdir(full) and (JOB_ID_RE.match(name) or name.startswith(("up_", "bgm_", "logo_"))):
                    freed += _dir_size(full)
                    shutil.rmtree(full, ignore_errors=True)
            except OSError:
                pass
    with JOBS_LOCK:
        for jid in list(JOBS.keys()):
            if jid not in active:
                JOBS.pop(jid, None)
    return jsonify(ok=True, freed_mb=round(freed / (1024 * 1024), 1))


@app.route("/api/history")
def clip_history():
    """Returns up to 8 most recent finished job folders + total storage MB used (auto-deletes >24h)."""
    prune_old_jobs()
    items = []
    if not os.path.isdir(OUT_DIR):
        return jsonify(jobs=[], storage_mb=0.0, auto_delete_hours=24)
    total_bytes = _dir_size(CACHE_DIR)
    for name in os.listdir(OUT_DIR):
        if name.startswith(("up_", "bgm_", "logo_")):
            total_bytes += _dir_size(os.path.join(OUT_DIR, name))
            continue
        if not JOB_ID_RE.match(name):
            continue
        jdir = os.path.join(OUT_DIR, name)
        if not os.path.isdir(jdir):
            continue
        total_bytes += _dir_size(jdir)
        clips = sorted(n for n in os.listdir(jdir) if CLIP_NAME_RE.match(n))
        if not clips:
            continue
        mt = os.path.getmtime(jdir)
        items.append((mt, {
            "id": name,
            "created": time.strftime("%d %b, %I:%M %p", time.localtime(mt)),
            "count": len(clips),
            "size_mb": round(_dir_size(jdir) / (1024 * 1024), 1),
            "zip_url": f"/api/jobs/{name}/zip",
            "clips": [
                {
                    "name": cn,
                    "size_mb": round(os.path.getsize(os.path.join(jdir, cn)) / (1024 * 1024), 1),
                    "url": f"/outputs/{name}/{cn}",
                }
                for cn in clips
            ],
        }))
    items.sort(key=lambda x: x[0], reverse=True)
    return jsonify(jobs=[x[1] for x in items[:8]], storage_mb=round(total_bytes / (1024 * 1024), 1), auto_delete_hours=24)


@app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def cancel_job(job_id):
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="Invalid job ID"), 400
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify(error="Job nahi mila"), 404
        job["cancel_requested"] = True
        job["status"] = "cancelled"
        job["progress"] = 0
        job["message"] = "Process poora cancel ho gaya."
        for slot in job.get("slots", []):
            if slot.get("status") not in ("done",):
                slot["status"] = "cancelled"
    # Immediately kill active ffmpeg / Whisper child processes so lock frees in milliseconds!
    kill_job_procs(job_id)
    return jsonify(ok=True)


def run_download_only(job_id, url, quality_key, fmt_type="mp4"):
    """Downloads a full YouTube video as MP4 or audio as MP3 for direct browser download."""
    job_dir = os.path.join(OUT_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    norm_url = normalize_yt_url(url)
    locked = False
    try:
        locked = acquire_pipe_lock(job_id)
        if not locked or is_cancelled(job_id):
            update_job(job_id, status="cancelled", progress=0, message="Process poora cancel ho gaya.")
            return
        if True:
            prune_old_jobs()
            update_job(job_id, status="downloading", progress=5, message="Download start ho raha hai...")

            def hook(d):
                if is_cancelled(job_id):
                    raise RuntimeError("Download cancel kar diya gaya.")
                st = d.get("status")
                if st == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    got = d.get("downloaded_bytes") or 0
                    if total > 0:
                        pct = int(clamp((got / total) * 100, 0, 100))
                        update_job(
                            job_id,
                            status="downloading",
                            progress=5 + int(pct * 0.85),
                            message=f"Downloading... {pct}%",
                        )
                elif st == "finished":
                    update_job(job_id, status="downloading", progress=92, message="File prepare ho rahi hai...")

            if fmt_type == "mp3":
                opts = {
                    "format": "ba/b",
                    "outtmpl": os.path.join(job_dir, "media.%(ext)s"),
                    "noplaylist": True,
                    "quiet": True,
                    "no_warnings": True,
                    "noprogress": True,
                    "retries": 5,
                    "socket_timeout": 30,
                    "progress_hooks": [hook],
                    "postprocessors": [{
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }],
                }
                final_ext = ".mp3"
            else:
                h_map = {"1080": 1080, "720": 720, "480": 480}
                h = h_map.get(str(quality_key), 720)
                opts = {
                    "format": f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b",
                    "merge_output_format": "mp4",
                    "outtmpl": os.path.join(job_dir, "media.%(ext)s"),
                    "noplaylist": True,
                    "quiet": True,
                    "no_warnings": True,
                    "noprogress": True,
                    "retries": 5,
                    "socket_timeout": 30,
                    "progress_hooks": [hook],
                }
                final_ext = ".mp4"

            js_rt = detect_js_runtimes()
            if js_rt:
                opts["js_runtimes"] = js_rt

            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(norm_url, download=True)

            files = [
                p for p in glob.glob(os.path.join(job_dir, f"media*{final_ext}"))
                if os.path.isfile(p) and os.path.getsize(p) > 0
            ]
            if not files:
                files = [
                    p for p in glob.glob(os.path.join(job_dir, "media.*"))
                    if os.path.isfile(p) and not p.endswith((".part", ".ytdl", ".temp")) and os.path.getsize(p) > 0
                ]
            if not files:
                raise RuntimeError("Download file save nahi ho payi.")

            src_file = max(files, key=os.path.getsize)
            actual_ext = os.path.splitext(src_file)[1] or final_ext
            target_name = f"clip_0{actual_ext}"
            target_path = os.path.join(job_dir, target_name)
            if src_file != target_path:
                os.replace(src_file, target_path)

            title = re.sub(r'[\\/*?:"<>|]+', "", (info.get("title") or "video")).strip()[:60] or "video"
            size_mb = round(os.path.getsize(target_path) / (1024 * 1024), 1)
            update_job(
                job_id,
                status="done",
                progress=100,
                message=f"Ready! {title}{actual_ext} ({size_mb} MB)",
                download_file={
                    "name": f"{title}{actual_ext}",
                    "size_mb": size_mb,
                    "url": f"/dl/{job_id}/{target_name}",
                },
            )
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(job_dir, ignore_errors=True)
        if is_cancelled(job_id):
            update_job(job_id, status="cancelled", progress=0, message="Process poora cancel ho gaya.")
        else:
            update_job(job_id, status="error", progress=0, message=friendly_yt_error(exc))
    finally:
        if locked:
            try:
                PIPE_LOCK.release()
            except RuntimeError:
                pass


@app.route("/api/download", methods=["POST"])
def start_download_only():
    data = request.get_json(force=True, silent=True) or {}
    url = (data.get("url") or "").strip()
    if not valid_url(url):
        return jsonify(error="Sahi YouTube link daalo"), 400
    fmt_type = (data.get("format") or "mp4").strip().lower()
    if fmt_type not in ("mp4", "mp3"):
        fmt_type = "mp4"
    quality = str(data.get("quality") or "720")

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 1,
            "message": "Queue mein hai...",
            "clips": [],
            "slots": [],
            "download_file": None,
            "cancel_requested": False,
            "created_at": time.time(),
        }
    threading.Thread(target=run_download_only, args=(job_id, url, quality, fmt_type), daemon=True).start()
    return jsonify(id=job_id)


@app.route("/dl/<job_id>/<name>")
def serve_download_file(job_id, name):
    if not JOB_ID_RE.match(job_id) or not re.match(r"^clip_0\.(mp4|mp3|mkv|webm)$", name):
        return jsonify(error="Invalid file request"), 400
    dl_name = (request.args.get("name") or name).replace('"', "").replace("\r", "").replace("\n", "")
    return send_from_directory(os.path.join(OUT_DIR, job_id), name, as_attachment=True, download_name=dl_name)


@app.route("/outputs/<job_id>/<name>")
def get_output(job_id, name):
    if not JOB_ID_RE.match(job_id) or not CLIP_NAME_RE.match(name):
        return jsonify(error="Invalid file request"), 400
    return send_from_directory(os.path.join(OUT_DIR, job_id), name, as_attachment=False)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if (os.environ.get("PORT") or os.environ.get("RENDER")) else "127.0.0.1"
    app.run(host=host, port=port, debug=False, threaded=True)
