from dataclasses import replace

import pytest
import torch

from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.data.records import Document
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.vocabulary import Vocabulary
from corvusai.training.configuration import TrainingConfig
from corvusai.training.trainer import Trainer


def fixture() -> tuple[ModelConfig, LanguageModelingDataset, TrainingConfig]:
    model = ModelConfig(
        vocab_size=260,
        num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_sequence_length=8,
    )
    data = LanguageModelingDataset(
        [Document("ababab", (), ""), Document("abab", (), "")],
        BPETokenizer(Vocabulary(()), 260),
        8,
    )
    config = TrainingConfig(
        sequence_length=8,
        batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=40,
        warmup_steps=2,
        learning_rate=0.01,
        min_learning_rate=0.001,
    )
    return model, data, config


def test_training_decreases_loss_and_updates_weights() -> None:
    model_config, data, config = fixture()
    model = CausalTransformer(model_config)
    before = model.token_embedding.weight.detach().clone()
    trainer = Trainer(model, data, config)
    losses = []
    state = trainer.run(on_step=lambda _state, metrics: losses.append(metrics.train_loss))
    assert state.step == 40
    assert state.micro_batches == 80
    assert state.tokens_seen > 80
    assert losses[-1] < losses[0] * 0.8
    assert not torch.equal(before, model.token_embedding.weight)
    assert model.lm_head.weight is model.token_embedding.weight
    print(f"Controlled training loss: {losses[0]:.6f} -> {losses[-1]:.6f}")


def test_token_weighted_accumulation_matches_effective_batch() -> None:
    model_config, data, config = fixture()
    a = Trainer(CausalTransformer(model_config), data, config)
    b = Trainer(
        CausalTransformer(model_config),
        data,
        replace(config, batch_size=2, gradient_accumulation_steps=1),
    )
    a.run(until_step=1)
    b.run(until_step=1)
    for left, right in zip(a.model.parameters(), b.model.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-6)
    assert a.state.tokens_seen == b.state.tokens_seen


def test_nonboundary_resume_cursor_rejected() -> None:
    from corvusai.core.errors import TrainingError
    from corvusai.training.optimizer import create_optimizer
    from corvusai.training.training_state import TrainingState

    model_config, data, config = fixture()
    model = CausalTransformer(model_config)
    with pytest.raises(TrainingError, match="cursor"):
        Trainer(
            model,
            data,
            config,
            optimizer=create_optimizer(model, config),
            state=TrainingState(step=1, epoch=0, offset=0, tokens_seen=4, micro_batches=2),
        )


def test_restored_zero_step_does_not_reseed() -> None:
    import random

    from corvusai.training.optimizer import create_optimizer
    from corvusai.training.training_state import TrainingState

    model_config, data, config = fixture()
    model = CausalTransformer(model_config)
    trainer = Trainer(
        model,
        data,
        config,
        optimizer=create_optimizer(model, config),
        state=TrainingState(),
    )
    before = torch.get_rng_state().clone()
    python_before = random.getstate()
    trainer.run(until_step=0)
    assert torch.equal(torch.get_rng_state(), before)
    assert random.getstate() == python_before
