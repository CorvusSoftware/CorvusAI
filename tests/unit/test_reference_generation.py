from dataclasses import replace

import pytest
import torch

from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.generator import generate_tokens
from corvusai.inference.inference_engine import InferenceEngine
from corvusai.inference.sampling import greedy_token
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer


def model_fixture() -> CausalTransformer:
    return CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            max_sequence_length=8,
            attention_dropout=0.1,
        )
    ).eval()


def test_greedy_masks_special_tokens_ties_and_nonfinite() -> None:
    scores = torch.tensor([100.0, 100.0, 3.0, 100.0, 3.0, 1.0])
    assert greedy_token(scores) == 2
    scores[4] = 4
    assert greedy_token(scores) == 4
    scores[4] = torch.nan
    with pytest.raises(InferenceError):
        greedy_token(scores)


def test_reference_generation_uses_real_model_and_does_not_mutate() -> None:
    model = model_fixture()
    config = InferenceConfig(max_new_tokens=3, use_kv_cache=False)
    initial = [p.detach().clone() for p in model.parameters()]
    rng = torch.get_rng_state().clone()
    engine = InferenceEngine(model, BPETokenizer(), config)
    count, stream = engine._tokens("a")
    assert count == 2
    events = list(stream)
    assert events == list(engine._tokens("a")[1])
    assert events[0][0] == greedy_token(model(torch.tensor([[1, 101]]))[0, -1])
    assert events[-1][0] is None
    assert torch.equal(torch.get_rng_state(), rng)
    for before, after in zip(initial, model.parameters(), strict=True):
        assert torch.equal(before, after)
        assert after.grad is None
    assert not torch.is_inference_mode_enabled()
    assert model.training is False
    assert list(generate_tokens(model, [1] * 8, config)) == [(None, "context_limit")]
    with pytest.raises(InferenceError):
        list(generate_tokens(model, [1] * 9, replace(config, max_new_tokens=1)))


def test_cached_generation_matches_reference_and_uses_incremental_chunks(monkeypatch) -> None:
    model = model_fixture()
    config = InferenceConfig(max_new_tokens=5, use_kv_cache=False)
    prompt = [1, 101]
    expected = list(generate_tokens(model, prompt, config))
    chunks = []
    forward = model.forward_cached

    def track(ids, cache):
        chunks.append(ids.shape[1])
        return forward(ids, cache)

    monkeypatch.setattr(model, "forward_cached", track)
    actual = list(generate_tokens(model, prompt, replace(config, use_kv_cache=True)))
    assert actual == expected
    assert chunks[0] == len(prompt)
    assert all(length == 1 for length in chunks[1:])
    assert len(chunks) == len([event for event in actual if event[0] is not None])
