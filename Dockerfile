# Imagen del banco de pruebas LEGIA v3.
#   docker compose build bench
# La GPU AMD (RX 590) NO se usa desde Docker: llama-server (Vulkan) corre en Windows y el banco le habla por HTTP.
FROM python:3.11-slim

# TORCH_INDEX: indice de wheels de PyTorch. CPU por defecto; vacio = wheel por defecto de PyPI (con CUDA).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# WITH_GPU=1 instala bitsandbytes (cuantizacion 4/8 bit, solo CUDA)
ARG WITH_GPU=0
# WITH_COMET=1 instala unbabel-comet (puede forzar versiones de torch/numpy; ver README)
ARG WITH_COMET=0
# Version de llama.cpp de la que se toma convert_hf_to_gguf.py (usa la misma que el llama-server que descargues)
ARG LLAMA_CPP_REF=master

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    HOME=/tmp/home \
    BENCH_ROOT=/app \
    BENCH_IMAGE=legia-bench

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /cache/huggingface /tmp/home /app \
    && chmod -R 777 /cache /tmp/home

WORKDIR /app

# Si existe requirements.lock (generado con `make freeze`) se usa como constraints para fijar versiones.
COPY requirements.txt requirements.lock* ./
RUN set -e; \
    CONSTRAINT=""; \
    if [ -f requirements.lock ]; then CONSTRAINT="-c requirements.lock"; fi; \
    if [ -n "$TORCH_INDEX" ]; then \
        pip install $CONSTRAINT --extra-index-url "$TORCH_INDEX" -r requirements.txt; \
    else \
        pip install $CONSTRAINT -r requirements.txt; \
    fi; \
    if [ "$WITH_GPU" = "1" ]; then pip install $CONSTRAINT bitsandbytes; fi; \
    if [ "$WITH_COMET" = "1" ]; then pip install $CONSTRAINT unbabel-comet; fi; \
    pip install $CONSTRAINT pytest

RUN git clone --depth 1 --branch "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
    && git -C /opt/llama.cpp rev-parse HEAD > /opt/llama.cpp.commit

COPY bench ./bench
COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts

ENTRYPOINT ["python", "-m", "bench"]
CMD ["--help"]
