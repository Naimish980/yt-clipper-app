"""
Isolated subprocess Whisper worker for low-RAM cloud servers (Render 512MB Free Tier).

Why? On Linux/glibc, CTranslate2 keeps ~200MB of allocated memory arenas even after
del model; gc.collect(). Running transcription in a short-lived child process guarantees
the OS reclaims 100% of Whisper's RAM the instant this process exits — BEFORE ffmpeg runs!

Usage: python transcribe_worker.py <wav_path> <model_name> <language_or_empty> <script>
Outputs JSON list of {"start": float, "end": float, "text": str} to stdout.
"""
import json
import os
import sys
import wave

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from faster_whisper import WhisperModel
from hinglish import to_hinglish


def main():
    if len(sys.argv) < 5:
        print("[]")
        return
    wav_path, model_name, language, script = sys.argv[1:5]
    language = language or None

    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        print("[]")
        return
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size < 1600:
        print("[]")
        return

    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1)
    task = "translate" if script == "english" else "transcribe"
    segments, _info = model.transcribe(
        audio,
        language=language,
        task=task,
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=False,
    )

    words = []
    for seg in segments:
        for w in seg.words or []:
            txt = (w.word or "").strip()
            if not txt:
                continue
            if script == "hinglish":
                txt = to_hinglish(txt)
            if txt:
                words.append({"start": float(w.start), "end": float(w.end), "text": txt})

    sys.stdout.write(json.dumps(words, ensure_ascii=False))


if __name__ == "__main__":
    main()
