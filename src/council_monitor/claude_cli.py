"""Shared subprocess wrapper for invoking the claude CLI."""

import glob
import logging
import shutil
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

INTER_CALL_DELAY = 1.0  # seconds between Claude calls to avoid rate limiting

_last_call: float = 0.0
_claude_path: str | None = None


def _find_claude() -> str:
    global _claude_path
    if _claude_path:
        return _claude_path

    path = shutil.which("claude")
    if path:
        _claude_path = path
        return path

    # macOS: Claude Code desktop app bundles the CLI under Application Support
    candidates = sorted(
        glob.glob(str(Path.home() / "Library/Application Support/Claude/claude-code-vm/*/claude")),
        reverse=True,
    )
    if candidates:
        _claude_path = candidates[0]
        return _claude_path

    raise RuntimeError(
        "claude CLI not found in PATH or ~/Library/Application Support/Claude/. "
        "Install Claude Code and log in with your Claude Pro account."
    )


def call_claude(system: str, user: str, model: str, timeout: float = 180.0) -> str:
    """Invoke the claude CLI in print mode and return the response text."""
    global _last_call
    elapsed = time.monotonic() - _last_call
    if elapsed < INTER_CALL_DELAY:
        time.sleep(INTER_CALL_DELAY - elapsed)

    claude = _find_claude()
    result = subprocess.run(
        [claude, "--print", "--system-prompt", system, "--model", model, user],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    _last_call = time.monotonic()

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "(no output)"
        raise RuntimeError(f"claude CLI exited with code {result.returncode}: {detail}")
    return result.stdout.strip()
