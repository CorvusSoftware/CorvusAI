import pytest

from corvusai.inference.stopping_criteria import stop_reason


@pytest.mark.parametrize(
    ("last", "prompt", "generated", "reason"),
    [
        (None, 8, 0, "context_limit"),
        (2, 6, 2, "eos"),
        (4, 6, 2, "context_limit"),
        (4, 3, 2, "max_new_tokens"),
        (4, 3, 1, None),
    ],
)
def test_stopping_precedence(last, prompt, generated, reason) -> None:
    assert (
        stop_reason(
            last_token=last,
            prompt_tokens=prompt,
            generated_tokens=generated,
            context_length=8,
            max_new_tokens=2,
        )
        == reason
    )
