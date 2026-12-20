import pytest
import torch

from corvusai.core.errors import TrainingError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.optimizer import create_optimizer
from corvusai.training.scheduler import learning_rate_at


def test_optimizer_groups_share_weights_once() -> None:
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
        )
    )
    config = TrainingConfig()
    optimizer = create_optimizer(model, config)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    assert len({id(p) for p in parameters}) == len(parameters) == len(list(model.parameters()))
    assert all(p.ndim >= 2 for p in optimizer.param_groups[0]["params"])
    assert optimizer.param_groups[1]["weight_decay"] == 0
    before = model.token_embedding.weight.detach().clone()
    model(torch.tensor([[1, 4]])).sum().backward()
    optimizer.step()
    assert not torch.equal(before, model.token_embedding.weight)


def test_schedule_endpoints() -> None:
    config = TrainingConfig(max_steps=10, warmup_steps=2)
    rates = [learning_rate_at(config, i) for i in range(1, 11)]
    assert rates[0] == pytest.approx(config.learning_rate / 2)
    assert rates[1] == pytest.approx(config.learning_rate)
    assert rates[-1] == pytest.approx(config.min_learning_rate)
    assert all(a > b for a, b in zip(rates[1:], rates[2:], strict=False))
    with pytest.raises(TrainingError):
        learning_rate_at(config, 0)


def test_no_warmup_and_single_step() -> None:
    conf = TrainingConfig(max_steps=3, warmup_steps=0)
    assert learning_rate_at(conf, 1) == pytest.approx(conf.learning_rate)
    assert learning_rate_at(conf, 3) == pytest.approx(conf.min_learning_rate)
    one = TrainingConfig(max_steps=1, warmup_steps=0)
    assert learning_rate_at(one, 1) == one.learning_rate
