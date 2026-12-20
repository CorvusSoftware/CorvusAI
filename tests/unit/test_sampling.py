from dataclasses import replace

import pytest
import torch

from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.sampling import sampling_distribution, select_token


def test_temperature_top_k_top_p_and_stable_ties() -> None:
    scores = torch.tensor([100.0, 100.0, 1.0, 100.0, 2.0, 2.0, 0.0])
    config = InferenceConfig(strategy="sample", temperature=1, top_k=2, top_p=1)
    p = sampling_distribution(scores, config)
    torch.testing.assert_close(
        p, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0], dtype=torch.float64)
    )
    p = sampling_distribution(scores, replace(config, top_p=0.5))
    assert p[4].item() == 1
    assert p.count_nonzero().item() == 1
    p = sampling_distribution(scores, replace(config, top_k=0, top_p=1, temperature=0.5))
    assert p.sum().item() == pytest.approx(1)
    assert p[4].item() / p[2].item() == pytest.approx(torch.exp(torch.tensor(2.0)).item())
    assert p[[0, 1, 3]].count_nonzero().item() == 0


def test_seeded_sampling_preserves_process_rng_and_extreme_logits() -> None:
    config = InferenceConfig(strategy="sample", top_k=0, top_p=1)
    scores = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    state = torch.get_rng_state().clone()
    a = torch.Generator(device="cpu").manual_seed(7)
    b = torch.Generator(device="cpu").manual_seed(7)
    assert [select_token(scores, config, a) for _ in range(20)] == [
        select_token(scores, config, b) for _ in range(20)
    ]
    assert torch.equal(state, torch.get_rng_state())
    extreme = torch.tensor([0.0, 0.0, -3e38, 0.0, 3e38, 3e38])
    assert sampling_distribution(extreme, replace(config, temperature=1e-6)).sum() == 1
    with pytest.raises(InferenceError):
        sampling_distribution(torch.tensor([0.0, 0.0, 0.0, 0.0, float("inf")]), config)
