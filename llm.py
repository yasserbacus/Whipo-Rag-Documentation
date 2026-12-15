"""Claude client shared by the agent and the image transcription skill."""

from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

import config

_claude = anthropic.Anthropic()


def ask_claude(messages: list[dict], effort: str, **options: Any) -> BetaMessage:
    # If Claude declines on policy grounds, the API retries on a fallback model.
    return _claude.beta.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=config.MAX_OUTPUT_TOKENS,
        messages=messages,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        **options,
    )
