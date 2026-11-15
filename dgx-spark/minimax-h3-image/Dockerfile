# nvcr.io/nvidia/pytorch is the only source of ARM64 + CUDA-13 PyTorch for
# GB10 (sm_121a) - CUDA 12.x toolchains cannot emit sm_121a. Same pin as
# qwen-image-2.1; bump deliberately.
FROM nvcr.io/nvidia/pytorch:25.11-py3

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# MiniMax-H3-Image support (MiniMaxH3ImageConditioning, the `minimax` CLIP type,
# the H3 DiT/VAE and NVFP4 handling through comfy-kitchen) landed in ComfyUI
# v0.44.0 (2026-11-10). v0.45.0 is the release the NVFP4 DiT's model card was
# tested with (comfy-kitchen 0.2.41). Override with --build-arg COMFYUI_REF=...
ARG COMFYUI_REF=v0.45.0
RUN git clone --depth 1 --branch "${COMFYUI_REF}" https://github.com/comfyanonymous/ComfyUI /opt/ComfyUI

# Install ComfyUI's requirements WITHOUT torch/torchvision/torchaudio: the NVCR
# build is the only one with sm_121a kernels, and pip would otherwise replace it
# with a generic wheel. comfy-kitchen (NVFP4 block-scaled FP4 matmul) ships
# aarch64 wheels.
RUN grep -v -i -E '^(torch|torchvision|torchaudio)([<>=~! ].*)?$' /opt/ComfyUI/requirements.txt > /tmp/comfy-requirements.txt \
    && pip install --no-cache-dir -r /tmp/comfy-requirements.txt \
        "fastapi==0.115.*" \
        "uvicorn[standard]==0.32.*" \
        "python-multipart==0.0.12" \
        "huggingface_hub>=0.20" \
        "aiohttp" \
        "pillow"

# Fail the build instead of every request: the NVCR torch must still be the one
# in use, and this ComfyUI must know the H3 image node and comfy-kitchen.
RUN python3 -c "import torch, torchvision, comfy_kitchen; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    && grep -q 'MiniMaxH3ImageConditioning' /opt/ComfyUI/comfy_extras/nodes_minimax_h3.py

WORKDIR /app
COPY server.py /app/server.py

# Override at runtime:
#   DIT_REPO / DIT_FILE                (NVFP4 DiT; default BennyDaBall/MiniMax-H3-Image-ComfyUI-NVFP4)
#   TEXT_ENCODER_FILE                  (text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors;
#                                       ..._int8_convrot.safetensors is the 27 GB alternative)
#   HF_TOKEN=hf_...                    (optional; none of the repos are gated)
#   DEFAULT_SIZE=2048x2048, MIN_GENERATION_AREA=4194304, MAX_PIXELS=20000000
#   COMFY_EXTRA_ARGS=--use-ck-attention
#   ADMISSION_MB_PER_MP=1200, ADMISSION_BASE_MB=3000, ADMISSION_WAIT_SECONDS=60  (size-aware admission, estimates)
ENV IMAGE_MODEL_ID=MiniMaxAI/MiniMax-H3-Image \
    COMFY_EXTRA_ARGS=--use-ck-attention \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PORT=8000

EXPOSE 8000

# Long start-period: first run downloads ~30 GB of weights (12.5 GB DiT, 15.7 GB
# text encoder, 1.2 GB VAE) before ComfyUI starts and the server answers.
HEALTHCHECK --interval=30s --timeout=5s --start-period=2400s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["python3", "server.py"]
