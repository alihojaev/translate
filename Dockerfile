FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_PREFER_BINARY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        git \
        wget \
        ca-certificates \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy requirements and install
COPY requirements.txt /workspace/requirements.txt
RUN python3 -m pip install --upgrade pip setuptools wheel \
    && python3 -m pip install --no-cache-dir -r /workspace/requirements.txt

# Hugging Face cache directory and optional auth token for gated models
ARG HF_TOKEN=""
ENV HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}
ENV HF_HOME=/workspace/huggingface
RUN mkdir -p ${HF_HOME}

# Pre-download tokenizer and model weights into cache (non-fatal if fails)
RUN python3 - <<'PY' || true
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

model_id = "facebook/nllb-200-3.3B"
cache_dir = os.environ.get("HF_HOME")

try:
    AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    AutoModelForSeq2SeqLM.from_pretrained(model_id, cache_dir=cache_dir)
    print("NLLB-200 3.3B predownload completed.")
except Exception as e:
    print(f"WARNING: predownload skipped: {e}")
PY

# Copy application files
COPY app.py /workspace/app.py
COPY start.sh /workspace/start.sh
COPY rp_handler.py /workspace/rp_handler.py
RUN chmod +x /workspace/start.sh

EXPOSE 7862

CMD ["/workspace/start.sh"]


