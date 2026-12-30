FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HOME=/app/.cache/huggingface \
    WHISPER_MODEL=tiny \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

# Official Deno binary (default JS runtime required by yt-dlp for YouTube extraction)
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

# ffmpeg (with libass) + standard Linux fonts (Liberation, Roboto, DejaVu, Noto/Devanagari)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fontconfig \
    fonts-dejavu-core \
    fonts-liberation2 \
    fonts-roboto \
    fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-bake Whisper tiny model (~75MB) at build time -> ZERO runtime download RAM spike!
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8')"

# Copy bundled viral Shorts fonts & register them in fontconfig
COPY fonts ./fonts
RUN mkdir -p /usr/share/fonts/truetype/ytclipper \
    && cp fonts/*.ttf /usr/share/fonts/truetype/ytclipper/ \
    && fc-cache -fv

COPY app.py hinglish.py highlights.py transcribe_worker.py ./
COPY static ./static

RUN mkdir -p outputs

EXPOSE 10000

# Single worker + threads keeps in-memory JOBS dict consistent across requests
CMD ["sh", "-c", "gunicorn --workers 1 --threads 4 --timeout 600 --bind 0.0.0.0:${PORT:-10000} app:app"]
