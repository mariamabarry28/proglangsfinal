"""Settings, read from environment variables so nothing secret is in the repo."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Check the current Flash model ID in the Vertex AI docs before the demo.
MODEL = os.environ.get("PPL_MODEL", "gemini-2.5-flash")
PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
USE_VERTEX = os.environ.get("PPL_USE_VERTEX", "") == "1"
TEMPERATURE = float(os.environ.get("PPL_TEMPERATURE", "0.1"))

_default_grammar = ROOT / "grammar.lark"
if not _default_grammar.exists() and (ROOT / "grammar.ppl").exists():
    _default_grammar = ROOT / "grammar.ppl"
GRAMMAR_PATH = Path(os.environ.get("PPL_GRAMMAR", _default_grammar))
CACHE_DIR = Path(os.environ.get("PPL_CACHE_DIR", ROOT / "cache"))
TOKEN_LOG = Path(os.environ.get("PPL_TOKEN_LOG", ROOT / "logs" / "tokens.jsonl"))

MAX_RETRIES = 3              # spec: repair loop capped at 3
MAX_STEP_RETRY = 3           # a step may not declare retry above this
PIPELINE_TOKEN_BUDGET = int(os.environ.get("PPL_TOKEN_BUDGET", "4000"))
