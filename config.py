"""
Configuration for the MCP Photoshop server.
"""

import logging
import os

# Load .env file if it exists (must be before reading env vars)
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(_env_path):
        load_dotenv(_env_path)
except ImportError:
    pass  # python-dotenv not installed, use system env vars

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING")
logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.WARNING))

# ComfyUI API settings
COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
COMFYUI_INPUT_DIR = os.getenv("COMFYUI_INPUT_DIR", None)  # Auto-detected if None
COMFYUI_OUTPUT_DIR = os.getenv("COMFYUI_OUTPUT_DIR", None)  # Auto-detected if None

# ComfyUI auto-start/kill settings
# Option 1: Set COMFYUI_START_CMD to a .bat path
# Option 2: Set COMFYUI_PYTHON and COMFYUI_MAIN to call python directly (recommended)
COMFYUI_START_CMD = os.getenv("COMFYUI_START_CMD", "")  # Path to ComfyUI start .bat (optional if COMFYUI_PYTHON + COMFYUI_MAIN set)
COMFYUI_PYTHON = os.getenv("COMFYUI_PYTHON", "")  # Path to ComfyUI's embedded python.exe
COMFYUI_MAIN = os.getenv("COMFYUI_MAIN", "")  # Path to ComfyUI/main.py
COMFYUI_ARGS = os.getenv("COMFYUI_ARGS", "--windows-standalone-build")  # Extra args for ComfyUI startup
COMFYUI_AUTO_KILL = os.getenv("COMFYUI_AUTO_KILL", "0") == "1"  # Kill after generation (0=use VRAM pressure management, 1=kill)
COMFYUI_START_TIMEOUT = int(os.getenv("COMFYUI_START_TIMEOUT", "180"))  # Seconds to wait for ComfyUI to start
COMFYUI_IDLE_TIMEOUT = int(os.getenv("COMFYUI_IDLE_TIMEOUT", "60"))  # Seconds of inactivity before auto-killing (when AUTO_KILL=1)

# WebSocket settings
WEBSOCKET_TIMEOUT = int(os.getenv("WEBSOCKET_TIMEOUT", "600"))  # seconds to wait for workflow completion
POLLING_INTERVAL = 1.0  # seconds between history polls (fallback)

# Session settings
MAX_UNDO_STEPS = int(os.getenv("MAX_UNDO_STEPS", "20"))
MAX_UNDO_MEMORY_MB = int(os.getenv("MAX_UNDO_MEMORY_MB", "1024"))  # per document; older steps are compressed beyond this
DEFAULT_CANVAS_WIDTH = 1024
DEFAULT_CANVAS_HEIGHT = 1024
DEFAULT_BG_COLOR = (255, 255, 255)

# Default generation size; sampling defaults live in editing.model_profiles.
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024

# Model names (match installed models)
MODEL_KREA2 = "krea2_turbo_fp8_scaled.safetensors"
MODEL_KREA2_TEXT_ENCODER = "qwen3vl_4b_fp8_scaled.safetensors"
MODEL_KREA2_VAE = "qwen_image_vae.safetensors"
MODEL_KREA2_STYLE_LORA = "krea2_style_reference.safetensors"

# ANIMA model (anime-style generation)
MODEL_ANIMA = "anima-aesthetic-v1.1.safetensors"
MODEL_ANIMA_TEXT_ENCODER = "qwen_3_06b_base.safetensors"
MODEL_ANIMA_VAE = "qwen_image_vae.safetensors"

# Upscale models
MODEL_UPSCALE_FACE = "4xFaceUpDAT.pth"
MODEL_UPSCALE_ANIME = "RealESRGAN_x4plus_anime_6B.pth"
MODEL_UPSCALE_GENERAL = "RealESRGAN_x4plus.pth"

# Server settings
SERVER_NAME = "mcp-photoshop-server"
# Master prompt files (krea2prompt.txt, anima_prompt.txt, the two Qwen 2.1 masters,
# minimax_h3_pseudo_image_master.txt) read by get_prompt_guidance.
# MASTER_PROMPT_DIR (set in .env or the environment) is used when it points to an
# existing directory; otherwise the repository-local masters/ folder is the fallback.
# It holds blank example templates of the five expected filenames, so a fresh clone
# shows which files to fill in. Missing files raise a clear ValueError from
# get_prompt_guidance.
def resolve_master_prompt_dir():
    env_dir = os.getenv("MASTER_PROMPT_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "masters")


MASTER_PROMPT_DIR = resolve_master_prompt_dir()

# VRAM pressure management: kill ComfyUI entirely if free VRAM drops below this
# threshold, otherwise just call free_memory(). Default 8192 MB (8 GB) for a
# 32 GB GPU shared with vLLM. Set via VRAM_PRESSURE_THRESHOLD_MB env var.
VRAM_PRESSURE_THRESHOLD_MB = int(os.getenv("VRAM_PRESSURE_THRESHOLD_MB", "8192"))

# GPU handoff (gpu_handoff.py): pause the GPU container serving the local LLM while a
# generation tool runs, then restart it before the tool returns. Off unless LLM_HANDOFF=1.
LLM_HANDOFF = os.getenv("LLM_HANDOFF", "0") == "1"
LLM_HANDOFF_PORT = int(os.getenv("LLM_HANDOFF_PORT", "11434"))  # host port the LLM container publishes
LLM_HANDOFF_BUSY_WAIT = int(os.getenv("LLM_HANDOFF_BUSY_WAIT", "120"))  # seconds to wait for other LLM requests
LLM_HANDOFF_LOCK_WAIT = int(os.getenv("LLM_HANDOFF_LOCK_WAIT", "1800"))  # seconds to wait for another MCP session
LLM_HANDOFF_READY_TIMEOUT = int(os.getenv("LLM_HANDOFF_READY_TIMEOUT", "420"))  # seconds for the LLM to load again
LLM_HANDOFF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".handoff")  # lock, state, watchdog log
