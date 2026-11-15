"""MiniMax-H3-Image generation/editing server (NVFP4, ComfyUI backend).

OpenAI-shaped /v1/images/generations and /v1/images/edits endpoints in front of
a headless ComfyUI that runs the MiniMax-H3-Image DiT (33.1B, single-stream)
with pre-quantized NVFP4 weights. Same endpoint shape, `seed`/`size`/`n`
parameter names and /health + /v1/models reporting as
deploy/dgx-spark/qwen-image-2.1/, same default host port (8002), so clients
written for the FLUX.2-klein / Qwen-Image services work unchanged.

Why ComfyUI instead of diffusers (unlike qwen-image-2.1): MiniMax publishes the
DiT only in BF16 (66 GB) and no NVFP4 checkpoint loads in diffusers. The NVFP4
files that exist are ComfyUI single-file checkpoints (comfy-kitchen block-scaled
FP4 layout, fused qkv/fc1/fc2). ComfyUI v0.44+ runs them natively on Blackwell.
This process therefore does no inference itself: it downloads the weights,
supervises ComfyUI as a child process, turns each request into an API-format
graph, submits it to ComfyUI's HTTP API and returns the PNG.

Model notes (model card, MiniMaxAI/MiniMax-H3-Image):
  - one checkpoint does text-to-image and editing (up to 16 reference images,
    <Picture n> in the prompt, upload order = n; image_1 is the picture edited)
  - distilled to 6 steps, no CFG: steps/guidance are fixed (euler, simple,
    cfg 1, negative = zeroed positive). Other values are not supported
  - native resolution is ~16 MP (4-20 MP works); below ~4 MP quality drops, so
    smaller requests are generated at MIN_GENERATION_AREA and resized down
  - width/height must be multiples of 32 (16x VAE, 2x2 patch)
  - the prompt expander (MiniMax-H3-Image-PE) is not part of this deploy: send
    a detailed English description of the whole image
"""

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import aiohttp
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

LOG = logging.getLogger("minimax-h3-image-server")

IMAGE_MODEL_ID = os.environ.get("IMAGE_MODEL_ID", "MiniMaxAI/MiniMax-H3-Image")
HF_TOKEN = os.environ.get("HF_TOKEN") or None

# Weights. The DiT is a community NVFP4 quantization (W4A4, GPTQ-derived solver,
# calibrated on t2i + edit at 4 and 16 MP, 6-step schedule in the file header);
# the text encoder (Qwen3-VL-32B NVFP4-AWQ) and VAE are Comfy-Org's.
# DIT_FILE is the path inside DIT_REPO. LSDJesus/MiniMax-H3-Image-fp8-nvfp4 +
# minimax_h3_image_pruned_nvfp4.safetensors is an alternative NVFP4 file.
DIT_REPO = os.environ.get("DIT_REPO", "BennyDaBall/MiniMax-H3-Image-ComfyUI-NVFP4")
DIT_FILE = os.environ.get("DIT_FILE", "diffusion_models/MiniMax-H3-Image-ComfyUI-NVFP4.safetensors")
TEXT_ENCODER_REPO = os.environ.get("TEXT_ENCODER_REPO", "Comfy-Org/MiniMax-H3-Image")
# NVFP4-AWQ is 15.7 GB; text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
# (27.1 GB) is the drop-in alternative.
TEXT_ENCODER_FILE = os.environ.get("TEXT_ENCODER_FILE", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
VAE_REPO = os.environ.get("VAE_REPO", "Comfy-Org/MiniMax-H3-Image")
VAE_FILE = os.environ.get("VAE_FILE", "vae/minimax_h3_image_vae_fp16.safetensors")
# Verify the DiT against the repo's SHA256SUMS once after download (a marker
# file next to the weights skips it on later starts). Only DIT_REPOs that ship
# a SHA256SUMS are checked.
VERIFY_SHA256 = os.environ.get("VERIFY_SHA256", "1").lower() not in ("0", "false", "no")

# ComfyUI child process. COMFY_DIR is the checkout baked into the image.
COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/opt/ComfyUI"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/root/.cache/huggingface/comfy-models"))
WORK_DIR = Path(os.environ.get("COMFY_WORK_DIR", "/tmp/comfy"))
# README (model card of the NVFP4 DiT) tested with --use-ck-attention; --fast
# and friends are deliberately not on by default ("potentially quality
# deteriorating").
COMFY_EXTRA_ARGS = os.environ.get("COMFY_EXTRA_ARGS", "--use-ck-attention")
COMFY_START_TIMEOUT = float(os.environ.get("COMFY_START_TIMEOUT", "600"))
# One request's ComfyUI run, queue wait excluded (16 MP is minutes on a Spark).
GENERATION_TIMEOUT = float(os.environ.get("GENERATION_TIMEOUT", "1800"))
# After each request ask ComfyUI to drop its cached node outputs/intermediates
# (not the models), so a 16 MP run's high-water mark does not persist on the
# unified-memory pool shared with sglang/vLLM.
FREE_AFTER_REQUEST = os.environ.get("FREE_AFTER_REQUEST", "1").lower() not in ("0", "false", "no")

# Sampling is fixed by the checkpoint (6-step PDD schedule in its header).
NUM_INFERENCE_STEPS = 6
SAMPLER = "euler"
SCHEDULER = "simple"

# 4096x4096 (16 MP) is where the model is best; 2048x2048 (4 MP) is the lower
# end of the recommended 4-20 MP range and ~4x cheaper, so it is the default.
DEFAULT_SIZE = os.environ.get("DEFAULT_SIZE", "2048x2048")
MAX_SIZE = int(os.environ.get("MAX_SIZE", "8192"))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", str(20_000_000)))
# Requests below this area are generated at it (same aspect, multiples of 32)
# and resized down to the exact size asked for - same as the official servers'
# `min_generation_area` (default 4194304).
MIN_GENERATION_AREA = int(os.environ.get("MIN_GENERATION_AREA", "4194304"))
# Edits without an explicit size render at image_1's aspect ratio at this area
# (the official ComfyUI edit workflow upscales the input to 4 MP first).
EDIT_TARGET_PIXELS = int(os.environ.get("EDIT_TARGET_PIXELS", "4194304"))
# Uploads are scaled by the model's own reference scaling anyway; this only
# keeps an oversized phone photo from being decoded and shipped around.
MAX_EDIT_LONG_EDGE = int(os.environ.get("MAX_EDIT_LONG_EDGE", "4096"))
# Model card: up to 16 reference images. Each one adds KV/reference-latent cost.
MAX_EDIT_IMAGES = int(os.environ.get("MAX_EDIT_IMAGES", "8"))

# Admission control. Same idea as qwen-image-2.1 (one unified pool shared with
# other tenants; wait for room, then 503 naming the largest size that fits),
# but ComfyUI owns the GPU allocator here, so the estimate is plain
#   ADMISSION_BASE_MB + (output_MP + n_refs x REF_MP) x ADMISSION_MB_PER_MP
# against the host's MemAvailable (CUDA's own free figure overstates it on this
# box, see qwen-image-2.1/README). Resident weights (~30 GB) are already
# subtracted from MemAvailable. THESE NUMBERS ARE ESTIMATES, NOT MEASUREMENTS:
# calibrate them from ComfyUI's "Requested to load"/peak logs and /health.
ADMISSION_MB_PER_MP = float(os.environ.get("ADMISSION_MB_PER_MP", "1200"))
ADMISSION_BASE_MB = float(os.environ.get("ADMISSION_BASE_MB", "3000"))
ADMISSION_REF_MP = float(os.environ.get("ADMISSION_REF_MP", "1.0"))
ADMISSION_WAIT_SECONDS = float(os.environ.get("ADMISSION_WAIT_SECONDS", "60"))
ADMISSION_POLL_SECONDS = float(os.environ.get("ADMISSION_POLL_SECONDS", "5"))
MIN_SUGGESTED_PIXELS = 1024 * 1024

_comfy: Optional[subprocess.Popen] = None
_http: Optional[aiohttp.ClientSession] = None
_lock = None  # type: ignore[var-annotated]
_ready = False
_load_error: Optional[str] = None
_files: dict = {}


def _round_up_32(x: float) -> int:
    return max(32, math.ceil(x / 32) * 32)


def _round_32(x: float) -> int:
    return max(32, round(x / 32) * 32)


def _parse_size(size: Optional[str]) -> tuple[int, int]:
    raw = size or DEFAULT_SIZE
    try:
        w_str, h_str = raw.lower().split("x")
        width, height = int(w_str), int(h_str)
    except (ValueError, AttributeError):
        raise HTTPException(status_code=400, detail=f"invalid size: {size!r}, expected e.g. '2048x2048'")
    if width <= 0 or height <= 0 or width > MAX_SIZE or height > MAX_SIZE:
        raise HTTPException(status_code=400, detail=f"size out of range: {raw!r} (max edge {MAX_SIZE})")
    if width * height > MAX_PIXELS:
        raise HTTPException(
            status_code=400,
            detail=f"size {width}x{height} = {width * height / 1e6:.1f} MP exceeds the {MAX_PIXELS / 1e6:.1f} MP cap",
        )
    return width, height


def _generation_size(width: int, height: int) -> tuple[int, int]:
    """Canvas actually sampled for a requested size: multiples of 32, at least
    MIN_GENERATION_AREA. Equal to the request when that already qualifies."""
    gen_w, gen_h = _round_up_32(width), _round_up_32(height)
    if gen_w * gen_h < MIN_GENERATION_AREA:
        scale = math.sqrt(MIN_GENERATION_AREA / (width * height))
        gen_w, gen_h = _round_up_32(width * scale), _round_up_32(height * scale)
    return gen_w, gen_h


def _reject_unsupported(payload: dict) -> None:
    """The checkpoint is distilled to 6 steps without CFG; the official servers
    answer 400 for other values. `steps` is only logged: clients written for
    the FLUX/Qwen servers send it routinely and the model cannot honour it."""
    if payload.get("negative_prompt"):
        raise HTTPException(status_code=400, detail="negative_prompt is not supported (distilled, no CFG)")
    guidance = payload.get("guidance_scale")
    if guidance not in (None, "", 1, 1.0, "1", "1.0"):
        raise HTTPException(status_code=400, detail="guidance_scale must be omitted or 1 (distilled, no CFG)")
    steps = payload.get("steps") or payload.get("num_inference_steps")
    if steps and int(steps) != NUM_INFERENCE_STEPS:
        LOG.info(f"Ignoring steps={steps}: the checkpoint is fixed at {NUM_INFERENCE_STEPS} steps")


# --- memory admission -------------------------------------------------------

def _host_available_mb() -> Optional[float]:
    """MemAvailable from /proc/meminfo (the host's; containers see it too)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _request_need_mb(output_pixels: int, n_refs: int) -> float:
    """Free pool memory a request needs to start. Images of one request run
    one after another, so n does not multiply it."""
    megapixels = output_pixels / 1e6 + n_refs * ADMISSION_REF_MP
    return ADMISSION_BASE_MB + megapixels * ADMISSION_MB_PER_MP


def _largest_fitting_size(free_mb: float, n_refs: int, aspect: float) -> Optional[tuple[int, int]]:
    pixels = ((free_mb - ADMISSION_BASE_MB) / ADMISSION_MB_PER_MP - n_refs * ADMISSION_REF_MP) * 1e6
    pixels = min(pixels, MAX_PIXELS)
    if pixels < MIN_SUGGESTED_PIXELS:
        return None
    height = math.sqrt(pixels / aspect)
    width = min(height * aspect, MAX_SIZE)
    height = min(height, MAX_SIZE)
    return max(32, int(width) // 32 * 32), max(32, int(height) // 32 * 32)


async def _await_memory_headroom(output_pixels: int, n_refs: int, aspect: float, deadline: float) -> None:
    """Wait until the shared pool has room for this request, or 503 at the
    deadline. Runs under _lock, so requests behind it queue in order."""
    need_mb = _request_need_mb(output_pixels, n_refs)
    waited_from = time.monotonic()
    while True:
        free_mb = _host_available_mb()
        if free_mb is None or free_mb >= need_mb:
            return
        if time.monotonic() >= deadline:
            break
        if time.monotonic() - waited_from < ADMISSION_POLL_SECONDS:
            LOG.info(
                f"Waiting for memory: {free_mb:.0f} MB available, need {need_mb:.0f} MB "
                f"({output_pixels / 1e6:.2f} MP output, {n_refs} reference image(s)); "
                f"up to {max(0.0, deadline - time.monotonic()):.0f}s"
            )
        await asyncio.sleep(ADMISSION_POLL_SECONDS)

    fit = _largest_fitting_size(free_mb, n_refs, aspect)
    hint = (
        f"The largest size that fits right now is about {fit[0]}x{fit[1]} - retry with that size."
        if fit
        else "Not even 1024x1024 fits right now - retry later."
    )
    LOG.warning(f"Refusing request after {time.monotonic() - waited_from:.0f}s: {free_mb:.0f} MB available, need {need_mb:.0f} MB; suggested {fit}")
    raise HTTPException(
        status_code=503,
        detail=(
            f"insufficient memory: {free_mb:.0f} MB available, {need_mb:.0f} MB required for this request "
            f"(waited {time.monotonic() - waited_from:.0f}s; another tenant on this shared box is using the pool). "
            f"{hint}"
        ),
    )


# --- weights ----------------------------------------------------------------

def _fetch(repo: str, filename: str, kind: str) -> Path:
    """Download one file and expose it as MODELS_DIR/<kind>/<basename>, where
    ComfyUI's extra_model_paths.yaml looks. Resumable; a finished download is
    a no-op."""
    from huggingface_hub import hf_hub_download

    staging = MODELS_DIR / "_hf" / repo.replace("/", "--")
    path = Path(hf_hub_download(repo, filename, local_dir=staging, token=HF_TOKEN))
    link = MODELS_DIR / kind / path.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(path)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_dit(path: Path) -> None:
    """Check the DiT against the repo's SHA256SUMS (third-party weights, 12.5 GB
    through a resumable download). No SHA256SUMS in the repo = nothing to check."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    marker = path.with_name(path.name + ".sha256-ok")
    if marker.exists():
        return
    try:
        sums = Path(hf_hub_download(DIT_REPO, "SHA256SUMS", token=HF_TOKEN)).read_text()
    except EntryNotFoundError:
        LOG.info(f"{DIT_REPO} has no SHA256SUMS; skipping DiT verification")
        return
    expected = next(
        (line.split()[0] for line in sums.splitlines() if line.split() and line.split()[-1].endswith(DIT_FILE)),
        None,
    )
    if expected is None:
        LOG.info(f"SHA256SUMS in {DIT_REPO} does not list {DIT_FILE}; skipping DiT verification")
        return
    LOG.info(f"Verifying sha256 of {path.name} ...")
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"sha256 mismatch for {path.name}: expected {expected}, got {actual} - delete it and restart")
    marker.write_text(actual + "\n")
    LOG.info("DiT sha256 OK")


def _download_weights() -> dict:
    LOG.info(f"Fetching weights: DiT {DIT_REPO}/{DIT_FILE}, text encoder {TEXT_ENCODER_REPO}/{TEXT_ENCODER_FILE}, VAE {VAE_REPO}/{VAE_FILE}")
    dit = _fetch(DIT_REPO, DIT_FILE, "diffusion_models")
    text_encoder = _fetch(TEXT_ENCODER_REPO, TEXT_ENCODER_FILE, "text_encoders")
    vae = _fetch(VAE_REPO, VAE_FILE, "vae")
    if VERIFY_SHA256:
        _verify_dit(dit)
    return {"unet": dit.name, "clip": text_encoder.name, "vae": vae.name}


# --- ComfyUI ----------------------------------------------------------------

def _write_extra_model_paths() -> Path:
    config = WORK_DIR / "extra_model_paths.yaml"
    config.write_text(
        "minimax:\n"
        f"  base_path: {MODELS_DIR}\n"
        "  diffusion_models: diffusion_models\n"
        "  text_encoders: text_encoders\n"
        "  vae: vae\n"
    )
    return config


def _start_comfy() -> subprocess.Popen:
    for sub in ("input", "output", "temp", "user"):
        (WORK_DIR / sub).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "main.py",
        "--listen", "127.0.0.1",
        "--port", str(COMFY_PORT),
        "--disable-auto-launch",
        "--input-directory", str(WORK_DIR / "input"),
        "--output-directory", str(WORK_DIR / "output"),
        "--temp-directory", str(WORK_DIR / "temp"),
        "--user-directory", str(WORK_DIR / "user"),
        "--extra-model-paths-config", str(_write_extra_model_paths()),
        *COMFY_EXTRA_ARGS.split(),
    ]
    LOG.info(f"Starting ComfyUI: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd=COMFY_DIR)


async def _wait_for_comfy() -> None:
    deadline = time.monotonic() + COMFY_START_TIMEOUT
    while True:
        if _comfy.poll() is not None:
            raise RuntimeError(f"ComfyUI exited during startup (code {_comfy.returncode})")
        try:
            async with _http.get(f"{COMFY_URL}/system_stats") as r:
                if r.status == 200:
                    return
        except aiohttp.ClientError:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError(f"ComfyUI did not answer within {COMFY_START_TIMEOUT:.0f}s")
        await asyncio.sleep(1)


async def _check_comfy_support(names: dict) -> None:
    """Fail startup (-> /health 503 with the reason) when this ComfyUI predates
    MiniMax-H3-Image support (v0.44.0) or cannot see the weight files, instead
    of failing every request with a graph validation error."""
    async with _http.get(f"{COMFY_URL}/object_info/MiniMaxH3ImageConditioning") as r:
        info = await r.json() if r.status == 200 else {}
    if "MiniMaxH3ImageConditioning" not in info:
        raise RuntimeError("this ComfyUI has no MiniMaxH3ImageConditioning node - needs v0.44.0 or newer (COMFYUI_REF build arg)")
    for node, field, key in (("UNETLoader", "unet_name", "unet"), ("CLIPLoader", "clip_name", "clip"), ("VAELoader", "vae_name", "vae")):
        async with _http.get(f"{COMFY_URL}/object_info/{node}") as r:
            options = (await r.json())[node]["input"]["required"][field][0]
        if names[key] not in options:
            raise RuntimeError(f"ComfyUI does not list {names[key]!r} for {node}.{field}: {options}")


async def _load() -> None:
    global _comfy, _http, _lock, _ready, _load_error, _files
    try:
        LOG.info(f"Loading {IMAGE_MODEL_ID} (NVFP4 DiT via ComfyUI, steps={NUM_INFERENCE_STEPS})")
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        _files = await asyncio.get_running_loop().run_in_executor(None, _download_weights)
        _http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
        _comfy = _start_comfy()
        await _wait_for_comfy()
        await _check_comfy_support(_files)
        _lock = asyncio.Lock()
        _ready = True
        LOG.info("ComfyUI ready; models load on the first request")
    except Exception as exc:
        LOG.exception(f"Startup failed: {exc}")
        _load_error = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _load()
    yield
    if _http is not None:
        await _http.close()
    if _comfy is not None and _comfy.poll() is None:
        _comfy.terminate()
        try:
            _comfy.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _comfy.kill()


app = FastAPI(title="minimax-h3-image-server", lifespan=lifespan)


def _check_ready() -> None:
    if not _ready or _lock is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {_load_error or 'loading'}")
    if _comfy is not None and _comfy.poll() is not None:
        raise HTTPException(status_code=503, detail=f"ComfyUI exited (code {_comfy.returncode}); restart the container")


# --- graph ------------------------------------------------------------------

def _build_graph(prompt: str, width: int, height: int, seed: int, image_files: list[str]) -> dict:
    """API-format graph equivalent to the official "MiniMax H3 Image" template
    (prompt expander off): loaders -> MiniMaxH3ImageConditioning (prompt, size,
    <Picture n> references) -> KSampler (euler/simple, 6 steps, cfg 1, zeroed
    negative) -> VAEDecode -> SaveImage. `images.image_N` is the node's
    autogrow input; image_1 is the picture being edited."""
    conditioning = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
    }
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": _files["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": _files["clip"], "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": _files["vae"]}},
        "5": {"class_type": "MiniMaxH3ImageConditioning", "inputs": conditioning},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["5", 1],
                "seed": seed,
                "steps": NUM_INFERENCE_STEPS,
                "cfg": 1.0,
                "sampler_name": SAMPLER,
                "scheduler": SCHEDULER,
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "minimax-h3"}},
    }
    for i, name in enumerate(image_files, start=1):
        graph[f"load{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        conditioning[f"images.image_{i}"] = [f"load{i}", 0]
    return graph


async def _run_graph(graph: dict) -> bytes:
    """Submit one graph, wait for it, return the PNG bytes."""
    # ComfyUI assigns the prompt_id; a client-supplied one must be a canonical
    # lowercase hyphenated UUID (uuid4().hex is rejected with invalid_prompt_id).
    async with _http.post(f"{COMFY_URL}/prompt", json={"prompt": graph, "client_id": str(uuid.uuid4())}) as r:
        body = await r.json()
        if r.status != 200:
            raise RuntimeError(f"ComfyUI rejected the graph: {json.dumps(body)[:1000]}")
    prompt_id = body["prompt_id"]
    deadline = time.monotonic() + GENERATION_TIMEOUT
    while True:
        if _comfy.poll() is not None:
            raise RuntimeError(f"ComfyUI exited mid-request (code {_comfy.returncode}) - likely OOM-killed")
        async with _http.get(f"{COMFY_URL}/history/{prompt_id}") as r:
            history = (await r.json()).get(prompt_id)
        if history and history.get("status", {}).get("completed") is not None:
            status = history["status"]
            if status.get("status_str") == "error" or not status.get("completed"):
                errors = [m[1] for m in status.get("messages", []) if m and m[0] == "execution_error"]
                raise RuntimeError(f"ComfyUI execution failed: {json.dumps(errors)[:1000] if errors else status}")
            for node in history.get("outputs", {}).values():
                for image in node.get("images", []):
                    async with _http.get(f"{COMFY_URL}/view", params={
                        "filename": image["filename"], "subfolder": image.get("subfolder", ""), "type": image.get("type", "output"),
                    }) as v:
                        data = await v.read()
                    try:
                        os.remove(WORK_DIR / "output" / image.get("subfolder", "") / image["filename"])
                    except OSError:
                        pass
                    return data
            raise RuntimeError("ComfyUI finished without an image")
        if time.monotonic() > deadline:
            async with _http.post(f"{COMFY_URL}/interrupt") as _:
                pass
            raise RuntimeError(f"generation exceeded {GENERATION_TIMEOUT:.0f}s and was interrupted")
        await asyncio.sleep(0.5)


async def _free_memory() -> None:
    if not FREE_AFTER_REQUEST:
        return
    try:
        async with _http.post(f"{COMFY_URL}/free", json={"unload_models": False, "free_memory": True}) as _:
            pass
    except aiohttp.ClientError as exc:
        LOG.warning(f"/free failed: {exc}")


def _finish_image(png: bytes, width: int, height: int) -> str:
    """Resize back to the exact requested size when a smaller-than-minimum
    request was generated larger, and return base64 PNG."""
    import base64

    from PIL import Image

    image = Image.open(io.BytesIO(png))
    image.load()
    if image.size != (width, height):
        image = image.resize((width, height), Image.LANCZOS)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _generate_images(prompt: str, out_size: tuple[int, int], n: int, seed: Optional[int], images: list, label: str) -> list[str]:
    """Run n sequential generations under the lock; `images` are PIL RGB
    references (image_1 first)."""
    width, height = out_size
    gen_w, gen_h = _generation_size(width, height)
    base_seed = int(seed) if seed is not None else int.from_bytes(os.urandom(4), "big")
    deadline = time.monotonic() + ADMISSION_WAIT_SECONDS

    async with _lock:
        await _await_memory_headroom(gen_w * gen_h, len(images), width / height, deadline)
        start = time.monotonic()
        LOG.info(f"{label}: prompt={prompt[:120]!r} size={width}x{height} (sampled {gen_w}x{gen_h}) n={n} refs={len(images)} seed={base_seed}")
        names: list[str] = []
        try:
            for i, pil in enumerate(images, start=1):
                name = f"ref-{uuid.uuid4().hex}-{i}.png"
                pil.save(WORK_DIR / "input" / name, format="PNG")
                names.append(name)
            out = []
            for i in range(n):
                graph = _build_graph(prompt, gen_w, gen_h, (base_seed + i) % (2**32), names)
                png = await _run_graph(graph)
                out.append(await asyncio.get_running_loop().run_in_executor(None, _finish_image, png, width, height))
        finally:
            for name in names:
                try:
                    os.remove(WORK_DIR / "input" / name)
                except OSError:
                    pass
            await _free_memory()
        LOG.info(f"{label}: {len(out)} image(s) in {time.monotonic() - start:.1f}s")
    return out


# --- endpoints --------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    _check_ready()
    free_mb = _host_available_mb()
    return {
        "status": "ok",
        "model": IMAGE_MODEL_ID,
        "quant_mode": "nvfp4",
        "dit": f"{DIT_REPO}/{DIT_FILE}",
        "text_encoder": f"{TEXT_ENCODER_REPO}/{TEXT_ENCODER_FILE}",
        "steps": NUM_INFERENCE_STEPS,
        "fixed_schedule": True,
        "guidance": "none",
        "default_size": DEFAULT_SIZE,
        "min_generation_area": MIN_GENERATION_AREA,
        "host_available_mb": round(free_mb) if free_mb is not None else None,
        "admission": {
            "mb_per_mp": ADMISSION_MB_PER_MP,
            "base_mb": ADMISSION_BASE_MB,
            "wait_seconds": ADMISSION_WAIT_SECONDS,
            "need_mb_2048x2048": round(_request_need_mb(2048 * 2048, 0)),
            "need_mb_4096x4096": round(_request_need_mb(4096 * 4096, 0)),
            "need_mb_edit_4mp_1ref": round(_request_need_mb(EDIT_TARGET_PIXELS, 1)),
            "calibrated": False,
        },
    }


@app.get("/v1/models")
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": IMAGE_MODEL_ID, "object": "model", "created": 0, "owned_by": "minimax", "quant_mode": "nvfp4"}],
    }


@app.post("/v1/images/generations")
async def generate(payload: dict) -> JSONResponse:
    """OpenAI-shaped image generation.

    Body: {"prompt": str, "size": "WxH", "n": int, "response_format": "b64_json",
           "seed": int}  (`steps` is accepted and ignored: fixed at 6;
           negative_prompt / guidance_scale != 1 are rejected like the
           official servers do)
    """
    _check_ready()
    prompt = payload.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise HTTPException(status_code=400, detail="prompt is required")
    if payload.get("response_format", "b64_json") != "b64_json":
        raise HTTPException(status_code=400, detail=f"unsupported response_format: {payload.get('response_format')}")
    _reject_unsupported(payload)
    size = _parse_size(payload.get("size"))
    n = int(payload.get("n", 1) or 1)
    if n < 1 or n > 4:
        raise HTTPException(status_code=400, detail="n must be between 1 and 4")

    try:
        data = await _generate_images(prompt, size, n, payload.get("seed"), [], "Generating")
    except HTTPException:
        raise
    except Exception as exc:
        LOG.exception(f"Generation failed: {exc}")
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"created": int(time.time()), "data": [{"b64_json": b} for b in data]})


@app.post("/v1/images/edits")
async def edit(
    image: list[UploadFile] = File(...),
    prompt: str = Form(...),
    size: Optional[str] = Form(None),
    n: Optional[int] = Form(1),
    response_format: Optional[str] = Form("b64_json"),
    steps: Optional[int] = Form(None),
    seed: Optional[int] = Form(None),
    negative_prompt: Optional[str] = Form(None),
    guidance_scale: Optional[float] = Form(None),
) -> JSONResponse:
    """OpenAI-shaped image editing (multipart). One or more reference images as
    repeated `image` form fields; upload order defines <Picture 1>, <Picture 2>
    ... in the prompt and image 1 is the picture being edited. Without `size`
    the output follows image 1's aspect ratio at ~EDIT_TARGET_PIXELS."""
    _check_ready()
    if response_format != "b64_json":
        raise HTTPException(status_code=400, detail=f"unsupported response_format: {response_format}")
    _reject_unsupported({"steps": steps, "negative_prompt": negative_prompt, "guidance_scale": guidance_scale})
    if not image:
        raise HTTPException(status_code=400, detail="at least one image is required")
    if len(image) > MAX_EDIT_IMAGES:
        raise HTTPException(status_code=400, detail=f"too many images: {len(image)} (max {MAX_EDIT_IMAGES})")
    n_val = int(n or 1)
    if n_val < 1 or n_val > 4:
        raise HTTPException(status_code=400, detail="n must be between 1 and 4")

    from PIL import Image

    pils = []
    for upload in image:
        try:
            pil = Image.open(io.BytesIO(await upload.read())).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"could not decode input image: {exc}")
        long_edge = max(pil.size)
        if long_edge > MAX_EDIT_LONG_EDGE:
            scale = MAX_EDIT_LONG_EDGE / long_edge
            LOG.info(f"Downscaling oversized edit input {pil.width}x{pil.height}")
            pil = pil.resize((max(32, round(pil.width * scale)), max(32, round(pil.height * scale))), Image.LANCZOS)
        pils.append(pil)

    if size:
        out_size = _parse_size(size)
    else:
        aspect = pils[0].width / pils[0].height
        height = math.sqrt(EDIT_TARGET_PIXELS / aspect)
        out_size = (_round_32(height * aspect), _round_32(height))

    try:
        data = await _generate_images(prompt, out_size, n_val, seed, pils, "Editing")
    except HTTPException:
        raise
    except Exception as exc:
        LOG.exception(f"Edit failed: {exc}")
        return JSONResponse({"error": str(exc)}, status_code=500)
    return JSONResponse({"created": int(time.time()), "data": [{"b64_json": b} for b in data]})


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
