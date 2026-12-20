import pytest
import torch

from corvusai.core.errors import InferenceError, TokenizerError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.inference_engine import InferenceEngine
from corvusai.inference.streaming import stream_tokens
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.vocabulary import BYTE_OFFSET, EOS_ID, Vocabulary


def test_split_unicode_and_terminal_flush() -> None:
    text = "é€🙂"
    events = [(value + BYTE_OFFSET, None) for value in text.encode()]
    chunks = list(stream_tokens([*events, (2, None), (None, "eos")], Vocabulary(), 50))
    assert "".join(chunk.text for chunk in chunks) == text
    assert chunks[-1].stop_reason == "eos"
    assert chunks[-1].token_id is None
    assert chunks[0].text == ""
    truncated = list(
        stream_tokens([(0xC3 + BYTE_OFFSET, None), (None, "max_new_tokens")], Vocabulary(), 3)
    )
    assert "".join(c.text for c in truncated) == "�"
    assert truncated[-1].text == "�"


def test_invalid_byte_budgets_and_bpe_expansion() -> None:
    vocabulary = Vocabulary(((0xC3 + BYTE_OFFSET, 0xA9 + BYTE_OFFSET),))
    assert list(stream_tokens([(260, None), (None, "eos")], vocabulary, 2))[0].text == "é"
    with pytest.raises(TokenizerError, match="budget"):
        list(stream_tokens([(260, None), (None, "eos")], vocabulary, 1))
    with pytest.raises(InferenceError, match="budget"):
        list(stream_tokens([(255 + BYTE_OFFSET, None), (None, "eos")], vocabulary, 1))
    with pytest.raises(TokenizerError):
        BPETokenizer().decode([255 + BYTE_OFFSET])


@pytest.mark.parametrize("cache", [False, True])
def test_full_matches_stream_seeded_and_no_grad_leak(cache: bool) -> None:
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            max_sequence_length=8,
        )
    )
    engine = InferenceEngine(
        model,
        BPETokenizer(),
        InferenceConfig(
            strategy="sample",
            max_new_tokens=4,
            use_kv_cache=cache,
        ),
    )
    result = engine.generate("")
    chunks = []
    for chunk in engine.stream(""):
        assert not torch.is_inference_mode_enabled()
        assert torch.is_grad_enabled()
        chunks.append(chunk)
    assert "".join(c.text for c in chunks) == result.text
    assert tuple(c.token_id for c in chunks if c.token_id is not None) == result.token_ids
    assert chunks[-1].stop_reason == result.stop_reason
    assert result.prompt_tokens == 1
    assert result.generated_tokens > 0


@pytest.mark.parametrize("cache", [False, True])
def test_partial_training_mode_rejected(cache: bool) -> None:
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            max_sequence_length=8,
            attention_dropout=0.9,
        )
    )
    engine = InferenceEngine(
        model, BPETokenizer(), InferenceConfig(use_kv_cache=cache, max_new_tokens=4)
    )
    model.blocks[0].train()
    state = torch.get_rng_state().clone()
    with pytest.raises(InferenceError, match="evaluation mode"):
        engine.generate("")
    assert torch.equal(torch.get_rng_state(), state)
    model.eval()
    stream = engine.stream("")
    first = next(stream)
    assert first.token_id is not None
    assert first.token_id != EOS_ID
    model.blocks[0].train()
    with pytest.raises(InferenceError, match="training mode"):
        next(stream)
    assert torch.equal(torch.get_rng_state(), state)
