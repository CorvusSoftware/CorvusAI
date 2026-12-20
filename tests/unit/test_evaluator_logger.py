import json
from pathlib import Path

import pytest
import torch

from corvusai.core.errors import TrainingError
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.data.records import Document
from corvusai.evaluation.evaluator import evaluate
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.vocabulary import Vocabulary
from corvusai.training.trainer import StepMetrics
from corvusai.training.training_logger import TrainingLogger
from corvusai.training.training_state import TrainingState


def test_evaluator_is_read_only_and_token_weighted(tmp_path: Path) -> None:
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            attention_dropout=0.1,
        )
    )
    dataset = LanguageModelingDataset(
        [Document("short", (), ""), Document("longer text", (), "")],
        BPETokenizer(Vocabulary(()), 260),
        16,
    )
    before = [p.detach().clone() for p in model.parameters()]
    model.train()
    rng = torch.get_rng_state().clone()
    metrics = evaluate(model, dataset, 1)
    combined = evaluate(model, dataset, 2)
    assert metrics.loss == pytest.approx(combined.loss, abs=1e-6)
    assert metrics.tokens == 18
    assert model.training
    assert torch.equal(rng, torch.get_rng_state())
    for old, new in zip(before, model.parameters(), strict=True):
        assert torch.equal(old, new)
        assert new.grad is None
    logger = TrainingLogger(tmp_path / "run", {"schema_version": 1})
    logger.log(TrainingState(1, 0, 1, 18, 1), StepMetrics(3.0, 0.5, 0.001, 18), metrics)
    record = json.loads((logger.path / "metrics.jsonl").read_text())
    assert record["validation_loss"] == metrics.loss
    assert record["tokens_seen"] == 18
    with pytest.raises(TrainingError):
        TrainingLogger(logger.path, {})
