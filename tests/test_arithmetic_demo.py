import ast
from collections import Counter

import pytest

from corvusai.tokenization.bpe import ByteBPE
from examples.arithmetic_demo import matches_operation, tasks


def test_demo_splits_are_deterministic_balanced_and_disjoint():
    splits = tasks()
    assert splits == tasks()
    identifiers = [prompt.split("(", 1)[0] for split in splits for prompt, _, _ in split]
    assert len(identifiers) == len(set(identifiers))
    for split, expected in zip(splits, (24, 6, 8), strict=True):
        assert Counter(symbol for _, symbol, _ in split) == dict.fromkeys("+-*", expected)
    train, validation, _ = splits
    tokenizer = ByteBPE.train(
        [f"{prompt}{symbol} b\n".encode() for prompt, symbol, _ in train], merges=8,
    )
    for prompt, symbol, _ in train + validation:
        assert len(tokenizer.encode(f"{prompt}{symbol} b\n")) > 43


@pytest.mark.parametrize(("suffix", "accepted"), [
    ("+ b", True),
    ("- b", False),
    ("+ 4", False),
    ("+ b; print(a)", False),
    ("+ unknown()", False),
    ("+", False),
])
def test_demo_scores_only_the_expected_binary_operation(suffix, accepted):
    source = f'def example(a, b):\n    """Add the arguments."""\n    return a {suffix}'
    assert matches_operation(source, ast.Add) is accepted
