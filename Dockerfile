FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    WHISPER_MODEL=tiny

# Official Deno binary (default JS runtime required by yt-dlp for YouTube extraction)
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

# ffmpeg (with libass) + DejaVu/Noto fonts so captions render cleanly on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fontconfig \
    fonts-dejavu-core \
    fonts-noto-core \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -fv

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py hinglish.py ./
COPY static ./static

RUN mkdir -p outputs

EXPOSE 10000

# Single worker + threads keeps in-memory JOBS dict consistent across requests
CMD ["sh", "-c", "gunicorn --workers 1 --threads 8 --timeout 600 --bind 0.0.0.0:${PORT:-10000} app:app"]
