"""Shared Hugging Face download logging policy for TTS Audio Suite."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Dict, Iterator


HF_DOWNLOAD_LOGGERS = ("httpx", "httpcore", "huggingface_hub")


def print_model_download_banner(
    model_name: str,
    repo_id: str,
    target_dir: str,
    *,
    title: str = "Model Download",
    description: str | None = None,
    details: tuple[tuple[str, str], ...] = (),
) -> None:
    """Print a model-level banner for any Hugging Face download strategy."""
    separator = "=" * 60
    lines = ["", separator, f"📦 {title}", separator, f"Model: {model_name}"]
    if description:
        lines.append(f"Description: {description}")
    lines.extend((f"Repository: {repo_id}", f"Target: {target_dir}"))
    lines.extend(f"{label}: {value}" for label, value in details)
    lines.extend((separator, ""))
    print("\n".join(lines), flush=True)


def configure_hf_download_logging() -> None:
    """Suppress per-request Hub chatter while preserving actual errors."""
    for name in HF_DOWNLOAD_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


@contextmanager
def quiet_hf_download_logs() -> Iterator[None]:
    """Apply the shared policy temporarily for standalone downloader use."""
    original_levels: Dict[str, int] = {
        name: logging.getLogger(name).level for name in HF_DOWNLOAD_LOGGERS
    }
    try:
        configure_hf_download_logging()
        yield
    finally:
        for name, level in original_levels.items():
            logging.getLogger(name).setLevel(level)
