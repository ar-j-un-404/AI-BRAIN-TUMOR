import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPLANATION_AI_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = EXPLANATION_AI_ROOT / "knowledge_base"
REPORTS_DIR = EXPLANATION_AI_ROOT / "reports" / "generated"

# Local LLM configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:8b"
)

OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

# Generation settings
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 1200

# Safety
ALLOW_EXTERNAL_LLM = (
    os.getenv("ALLOW_EXTERNAL_LLM", "false").lower() == "true"
)

# Create only our own output directories.
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)