# syntax=docker/dockerfile:1.7
FROM ubuntu:24.04

# A hiányzó láncszem: GPU-láthatóság a konténer-runtime-nak
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# HF-cache a megosztott köteten (újrahasznosítjuk, ami már letöltve)
ENV HF_HOME=/data/shared/models/huggingface
ENV HF_HUB_CACHE=/data/shared/models/huggingface/hub

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    git git-lfs curl wget ca-certificates \
    build-essential cmake pkg-config \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN git lfs install

RUN python3.12 -m venv "${VIRTUAL_ENV}"
RUN pip install --upgrade pip setuptools wheel

# PyTorch — a bizonyított Thor-recept (cu130, sm_110)
RUN pip install numpy torch torchvision --index-url https://download.pytorch.org/whl/cu130

# LeRobot + SmolVLA deps. Utána visszaállítjuk a jó torchot,
# ha a lerobot véletlen lecserélné egy rossz buildre.
RUN pip install "lerobot[core_scripts,training,feetech]"
RUN pip install transformers num2words peft
RUN pip install --force-reinstall --no-deps torch torchvision \
    --index-url https://download.pytorch.org/whl/cu130

WORKDIR /workspace

# Build-idejű sanity (csak import, GPU nélkül)
RUN python -c "import torch; print('torch', torch.__version__)" \
 && python -c "import lerobot; print('lerobot OK')"
