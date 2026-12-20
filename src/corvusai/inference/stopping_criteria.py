"""Shared precedence for EOS, context and token-budget termination."""

from corvusai.inference.generation_state import StopReason
from corvusai.tokenization.vocabulary import EOS_ID


def stop_reason(
    *,
    last_token: int | None,
    prompt_tokens: int,
    generated_tokens: int,
    context_length: int,
    max_new_tokens: int,
) -> StopReason | None:
    if last_token == EOS_ID:
        return "eos"
    if prompt_tokens + generated_tokens >= context_length:
        return "context_limit"
    if generated_tokens >= max_new_tokens:
        return "max_new_tokens"
    return None
