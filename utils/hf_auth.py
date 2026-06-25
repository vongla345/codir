import logging
import os
import re
from typing import Dict, Optional

from utils.checkpoint import _ensure_dotenv_loaded

logger = logging.getLogger(__name__)

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Common env var names for Hugging Face hub auth (in priority order).
_HF_TOKEN_ENV_KEYS = (
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "hf_token",
)


def _resolve_token_string(raw: str) -> str:
    """Expand ${VAR} placeholders using os.environ."""
    token = (raw or "").strip()

    def repl(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1), match.group(0))

    return _ENV_PLACEHOLDER_RE.sub(repl, token).strip()


def _pick_env_token() -> str:
    for key in _HF_TOKEN_ENV_KEYS:
        value = (os.environ.get(key) or "").strip()
        if value and not value.startswith("${"):
            return value
    return ""


def configure_hf_token(cfg: Optional[Dict] = None) -> None:
    """Configure Hugging Face hub auth before downloading gated models (UNI, CONCH).

    Priority:
    1. ``hf.token`` from config (supports ``${hf_token}`` resolved via .env)
    2. Existing ``HF_TOKEN`` / ``HUGGINGFACE_HUB_TOKEN`` / ``hf_token`` env vars

    Always loads the project ``.env`` first (same as ``load_yaml_config``).
    """
    _ensure_dotenv_loaded()

    token = ""
    source = ""

    if cfg:
        hf_cfg = cfg.get("hf") or {}
        raw = (hf_cfg.get("token") or "").strip()
        if raw:
            token = _resolve_token_string(raw)
            if token and not token.startswith("${"):
                source = "config"

    if not token or token.startswith("${"):
        token = _pick_env_token()
        if token:
            source = "environment"

    if token and not token.startswith("${"):
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = token
        masked = f"{token[:5]}…{token[-2:]}" if len(token) > 8 else "set"
        logger.info("HF token loaded from %s (%s).", source or "env", masked)
        return

    logger.warning(
        "No HF token configured (yaml/env). Gated model downloads (e.g. MahmoodLab/uni) may fail. "
        "Set hf.token: \"${hf_token}\" in config and hf_token=... in .env, or export HF_TOKEN."
    )
