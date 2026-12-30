"""
Lightweight Best-Part / Highlight Detector for YT Clipper.

Zero heavy ML models, < 15 MB RAM even on 1-hour videos (safe for Render 512MB Free Tier!).
Combines:
  1. Per-second audio RMS energy (loud reactions, laughs, punchlines, hype)
  2. Audio dynamic contrast & hook energy (non-flat speaking / exciting peaks)
  3. Lightweight visual scene-change density (rapid cuts, action, transitions)

Returns non-overlapping top N highlight windows:
  [{"start": 42.0, "end": 72.0, "score": 94, "reason": "High Energy Peak"}, ...]
"""
import math
import re
import subprocess

import numpy as np

PTS_RE = re.compile(r"pts_time:([0-9.]+)")


def _extract_audio_energy(src, duration, has_audio):
    """
    Streams 8kHz mono s16le audio from ffmpeg 1 second at a time.
    Returns (rms_per_sec, peak_per_sec) numpy arrays of length ~ceil(duration).
    """
    n_sec = max(1, int(math.ceil(duration)))
    if not has_audio:
        return np.zeros(n_sec, dtype=np.float32), np.zeros(n_sec, dtype=np.float32)

    sr = 8000
    chunk_bytes = sr * 2  # 1 second of 16-bit mono PCM
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", src,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "pipe:1",
    ]
    rms_list = []
    peak_list = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while len(rms_list) < n_sec + 5:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            # Trim incomplete sample byte if any
            if len(raw) % 2 == 1:
                raw = raw[:-1]
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples)))
            peak = float(np.percentile(np.abs(samples), 95))
            rms_list.append(rms)
            peak_list.append(peak)
    finally:
        try:
            proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            pass

    if not rms_list:
        return np.zeros(n_sec, dtype=np.float32), np.zeros(n_sec, dtype=np.float32)

    rms_arr = np.array(rms_list, dtype=np.float32)
    peak_arr = np.array(peak_list, dtype=np.float32)
    # Pad/trim to exact n_sec
    if len(rms_arr) < n_sec:
        rms_arr = np.pad(rms_arr, (0, n_sec - len(rms_arr)))
        peak_arr = np.pad(peak_arr, (0, n_sec - len(peak_arr)))
    return rms_arr[:n_sec], peak_arr[:n_sec]


def _extract_scene_cuts(src, duration, low_ram=False):
    """
    Counts visual scene changes per second at tiny 128px width (fast & low RAM).
    Skipped gracefully on very long videos in low_ram mode.
    """
    n_sec = max(1, int(math.ceil(duration)))
    cuts = np.zeros(n_sec, dtype=np.float32)
    if low_ram and duration > 900:  # >15 min on 512MB Render -> audio-only keeps it blazing fast
        return cuts

    fps = "1" if low_ram else "2"
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", src,
        "-an",
        "-vf", f"fps={fps},scale=128:-2,select='gt(scene,0.28)',metadata=print:file=-",
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        for m in PTS_RE.finditer(res.stdout or ""):
            sec = int(float(m.group(1)))
            if 0 <= sec < n_sec:
                cuts[sec] += 1.0
    except Exception:  # noqa: BLE001
        pass
    return cuts


def _normalize(arr):
    if arr.size == 0:
        return arr
    hi = float(np.percentile(arr, 98))
    lo = float(np.percentile(arr, 5))
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def find_best_highlights(src, duration, count=3, clip_len=30, skip=0.0, has_audio=True, low_ram=False):
    """
    Analyzes a video and returns the top `count` non-overlapping best clip windows.
    Each item: {"start": float, "end": float, "score": int (60..99), "reason": str}.
    """
    duration = float(duration or 0)
    clip_len = max(5.0, float(clip_len))
    count = max(1, int(count))
    skip = max(0.0, float(skip))

    if duration <= 2:
        return []
    if skip >= duration - 2:
        skip = 0.0
    if duration - skip <= clip_len:
        return [{
            "start": round(skip, 2),
            "end": round(duration, 2),
            "score": 90,
            "reason": "Full Highlight",
        }]

    rms, peak = _extract_audio_energy(src, duration, has_audio)
    cuts = _extract_scene_cuts(src, duration, low_ram=low_ram)

    has_audio_signal = float(rms.max()) > 1e-4
    has_scene_signal = float(cuts.max()) > 0.0

    rms_n = _normalize(rms)
    peak_n = _normalize(peak)
    cuts_n = _normalize(cuts)

    # Combined per-second excitement score
    if has_audio_signal and has_scene_signal:
        sec_score = 0.50 * rms_n + 0.25 * peak_n + 0.25 * cuts_n
    elif has_audio_signal:
        sec_score = 0.65 * rms_n + 0.35 * peak_n
    elif has_scene_signal:
        sec_score = cuts_n
    else:
        # Silent static fallback -> evenly spaced windows
        usable = duration - skip
        max_c = max(1, min(count, int(usable // clip_len)))
        gap = (usable - clip_len * max_c) / (max_c - 1) if max_c > 1 else 0
        return [
            {
                "start": round(skip + i * (clip_len + gap), 2),
                "end": round(min(duration, skip + i * (clip_len + gap) + clip_len), 2),
                "score": max(65, 85 - i * 4),
                "reason": "Auto Pick",
            }
            for i in range(max_c)
        ]

    n_sec = len(sec_score)
    win = max(5, min(int(round(clip_len)), n_sec))
    start_min = min(max(0, int(skip)), max(0, n_sec - win))
    candidates = []

    for s in range(start_min, n_sec - win + 1):
        e = s + win
        seg = sec_score[s:e]
        mean_e = float(np.mean(seg))
        top_e = float(np.percentile(seg, 90))
        hook_e = float(np.mean(seg[:min(5, len(seg))]))
        cut_e = float(np.mean(cuts_n[s:e])) if has_scene_signal else 0.0
        # Slight penalty for very first 3 seconds (usually silence/logo) unless hook is huge
        intro_pen = 0.08 if s < 3 and start_min == 0 and hook_e < 0.7 else 0.0
        total = (0.45 * mean_e + 0.30 * top_e + 0.15 * hook_e + 0.10 * cut_e) - intro_pen

        # Pick descriptive reason label
        if cut_e >= 0.45 and mean_e >= 0.45:
            reason = "Action & Dialogue"
        elif hook_e >= 0.65:
            reason = "Strong Hook"
        elif top_e >= 0.75:
            reason = "High Energy Peak"
        elif cut_e >= 0.45:
            reason = "Fast Action Cuts"
        else:
            reason = "Top Moment"

        candidates.append((total, s, e, reason))

    # Sort best first & greedily select non-overlapping windows
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    min_pad = min(4, int(win * 0.15))

    for total, s, e, reason in candidates:
        if any(not (e + min_pad <= ps or s >= pe + min_pad) for _, ps, pe, _ in selected):
            continue
        selected.append((total, s, e, reason))
        if len(selected) >= count:
            break

    # Scale scores cleanly to 68..99 relative to top highlight
    if not selected:
        return []
    top_val = max(x[0] for x in selected)
    low_val = min(x[0] for x in selected)
    span = max(0.05, top_val - low_val)

    # Sort chronologically so Clip 1, Clip 2, Clip 3 follow video order!
    results = []
    for total, s, e, reason in sorted(selected, key=lambda x: x[1]):
        rel = (total - low_val) / span if len(selected) > 1 else 1.0
        score = int(round(78 + rel * 20))
        results.append({
            "start": round(float(s), 2),
            "end": round(float(min(duration, e)), 2),
            "score": max(68, min(98, score)),
            "reason": reason,
        })
    return results
