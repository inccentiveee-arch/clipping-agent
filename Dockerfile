FROM python:3.12-slim

# ffmpeg (Debian's build includes libass for burned-in captions); color emoji for headlines
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-noto-color-emoji \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV CLIPPER_HOME=/app \
    HF_HOME=/app/data/hf-cache \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY clipper ./clipper
RUN pip install --no-cache-dir .

COPY assets ./assets
COPY config/config.example.yaml ./config/config.example.yaml

VOLUME ["/app/data", "/app/config"]
CMD ["clipper", "serve"]
