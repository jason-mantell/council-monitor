"""Load and validate config.toml (plus .env / environment variable overrides)."""

import os
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .llm import GEMINI_OPENAI_URL


DEFAULT_CONFIG: dict[str, Any] = {
    "source": {
        "base_url": "https://maroondah.infocouncil.biz/",
        "cache_dir": "~/.council-monitor/cache",
        "db_path": "~/.council-monitor/state.db",
        "digest_dir": "~/Documents/Council Digests",
    },
    "storage": {
        "backend": "auto",                     # "auto" (mongodb if MONGODB_URI set, else sqlite) | "mongodb" | "sqlite"
        "mongodb_db": "council_monitor",
    },
    "llm": {
        "provider": "openai_compat",           # "openai_compat" | "claude_cli"
        "base_url": GEMINI_OPENAI_URL,
        "api_key_env": "GEMINI_API_KEY",
        "item_model": "gemini-3.5-flash-lite",
        "digest_model": "gemini-3.5-flash-lite",
        "fallback_models": ["gemini-3.1-flash-lite", "gemini-3.6-flash"],
        "single_pass": True,                   # score + summarise items together in batches
        "batch_max_chars": 48000,
        "batch_max_items": 12,
        "min_interval_seconds": 3.0,           # polite pacing for free-tier RPM limits
        "max_retries": 3,
        "timeout_seconds": 45.0,
        "temperature": 0.2,
    },
    "analysis": {
        "item_model": "claude-haiku-4-5",      # fallback when llm.provider = "claude_cli"
        "digest_model": "claude-sonnet-4-6",   # fallback when llm.provider = "claude_cli"
        "max_tokens_per_item": 4000,
        "interest_threshold": 0.3,
        "track_minutes": True,
    },
    "parser": {
        "engine": "liteparse",                 # "liteparse" | "pdfplumber"
    },
    "classifier": {
        "backend": "keywords",                 # used only when llm.single_pass = false or --backend is passed
        "claude_model": "claude-haiku-4-5",
        "ollama_url": "http://localhost:11434/v1/chat/completions",
        "ollama_model": "llama3.2",
        "ollama_timeout": 120.0,
        "fallback_to_keywords": True,
    },
    "notifications": {
        "enabled": True,
        "provider": "gmail",                   # "gmail" | "none"
    },
    "interests": {
        "focus_area": "local residents",
        "keywords": [
            "planning permit",
            "development application",
            "rezoning",
            "heritage overlay",
            "rates",
            "budget",
            "infrastructure",
            "road works",
            "parks",
            "trees",
        ],
        "topics": [
            "planning and environment",
            "infrastructure and assets",
            "community services",
            "finance",
        ],
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Allow private interest preferences to be injected via env vars / GitHub Secrets."""
    interests = config.setdefault("interests", {})

    kw_env = os.environ.get("INTEREST_KEYWORDS", "").strip()
    if kw_env:
        parsed = [k.strip() for k in kw_env.split(",") if k.strip()]
        if parsed:
            interests["keywords"] = parsed

    topics_env = os.environ.get("INTEREST_TOPICS", "").strip()
    if topics_env:
        parsed = [t.strip() for t in topics_env.split(",") if t.strip()]
        if parsed:
            interests["topics"] = parsed

    focus_env = os.environ.get("INTEREST_FOCUS", "").strip()
    if focus_env:
        interests["focus_area"] = focus_env

    return config


def load_config(path: Path) -> dict[str, Any]:
    # Load local .env if present (never overrides already-exported env vars / GitHub Secrets)
    load_dotenv(dotenv_path=path.parent / ".env", override=False)
    load_dotenv(override=False)

    config = _deep_merge({}, DEFAULT_CONFIG)
    if path.exists():
        with open(path, "rb") as f:
            user = tomllib.load(f)
        config = _deep_merge(config, user)
    return _apply_env_overrides(config)


def resolve_paths(config: dict[str, Any]) -> dict[str, Any]:
    """Expand ~ in path values."""
    src = config["source"]
    src["cache_dir"] = str(Path(src["cache_dir"]).expanduser())
    src["db_path"] = str(Path(src["db_path"]).expanduser())
    src["digest_dir"] = str(Path(src["digest_dir"]).expanduser())
    return config
