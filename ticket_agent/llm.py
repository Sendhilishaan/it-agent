"""Thin factory for Anthropic chat models so model ids stay config-driven.

Note: current Claude models (Sonnet 5, Opus 4.8) reject non-default ``temperature``
with a 400, so we don't send it — behavior is steered via prompts instead.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from .config import CONFIG


@lru_cache(maxsize=None)
def get_model(model_id: str | None = None) -> ChatAnthropic:
    """Return a cached chat model, defaulting to the configured agent model."""
    CONFIG.require_api_key()
    return ChatAnthropic(model=model_id or CONFIG.agent_model, max_tokens=2048)
