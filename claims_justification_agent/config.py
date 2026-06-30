import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
SAMPLE_CLAIMS = str(DATASET_DIR / "sample_claims.csv")
CLAIMS = str(DATASET_DIR / "claims.csv")
USER_HISTORY = str(DATASET_DIR / "user_history.csv")
EVIDENCE_REQUIREMENTS = str(DATASET_DIR / "evidence_requirements.csv")
OUTPUT_CSV = str(ROOT / "output.csv")

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.environ.get(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
)
# TEXT_MODEL = os.environ.get("TEXT_MODEL", "nvidia/nemotron-4-340b-instruct")
TEXT_MODEL = os.environ.get("TEXT_MODEL", "meta/llama-3.3-70b-instruct")
VISION_MODEL = os.environ.get("VISION_MODEL", "meta/llama-3.2-11b-vision-instruct")
# Structured-output-compatible alternative: "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"

MAX_IMAGE_SIZE = 1024
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
TEXT_TEMPERATURE = 0.0
VISION_TEMPERATURE = 0.0
VLM_DELAY = float(os.environ.get("VLM_DELAY", "1.0"))  # seconds between VLM calls to avoid rate limits

CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "").lower() in ("true", "1", "yes")
CACHE_DIR = os.environ.get("CACHE_DIR", str(ROOT / ".cache"))
DEBUG_MODE = os.environ.get("DEBUG_MODE", "").lower() in ("true", "1", "yes")
