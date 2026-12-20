"""Autoregressive token generation using the full reference forward path."""

from collections.abc import Iterator

import torch

from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.generation_state import StopReason
from corvusai.inference.sampling import select_token
from corvusai.inference.stopping_criteria import stop_reason
from corvusai.models.components.kv_cache import KVCache
from corvusai.models.transformer.causal_transformer import CausalTransformer


def generate_tokens(
    model: CausalTransformer,
    prompt_ids: list[int],
    config: InferenceConfig,
) -> Iterator[tuple[int | None, StopReason | None]]:
    """Yield token IDs and one terminal event, never holding inference mode across a yield."""
    context = model.config.max_sequence_length
    if (
        not prompt_ids
        or len(prompt_ids) > context
        or any(
            type(token) is not int or not 0 < token < model.config.vocab_size
            for token in prompt_ids
        )
        or any(module.training for module in model.modules())
    ):
        raise InferenceError("Invalid prompt token sequence or model is not in evaluation mode")
    tokens = list(prompt_ids)
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    cache = (
        KVCache(model.config, min(context, len(tokens) + config.max_new_tokens))
        if config.use_kv_cache
        else None
    )
    last_token = None
    while True:
        reason = stop_reason(
            last_token=last_token,
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(tokens) - len(prompt_ids),
            context_length=context,
            max_new_tokens=config.max_new_tokens,
        )
        if reason is not None:
            yield None, reason
            return
        if any(module.training for module in model.modules()):
            raise InferenceError("Model changed to training mode during generation")
        with torch.inference_mode():
            if cache is None:
                logits = model(torch.tensor([tokens], dtype=torch.long, device="cpu"))[0, -1]
            else:
                chunk = torch.tensor([tokens[cache.length :]], dtype=torch.long, device="cpu")
                logits = model.forward_cached(chunk, cache)[0, -1]
            last_token = select_token(logits, config, rng)
        tokens.append(last_token)
        yield last_token, None
