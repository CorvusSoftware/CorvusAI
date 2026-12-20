"""Byte vocabulary and ordered BPE merge invariants."""

from dataclasses import dataclass

from corvusai.core.errors import TokenizerError

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
BASE_VOCAB_SIZE = 260
SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<UNK>")


@dataclass(frozen=True, slots=True)
class Vocabulary:
    merges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.merges, tuple):
            raise TokenizerError("Merges must be an immutable tuple")
        seen: set[tuple[int, int]] = set()
        for token_id, pair in enumerate(self.merges, BASE_VOCAB_SIZE):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(
                    type(value) is not int or not BYTE_OFFSET <= value < token_id for value in pair
                )
            ):
                raise TokenizerError("Invalid merge: expected two preceding non-special token IDs")
            if pair in seen:
                raise TokenizerError("Duplicate vocabulary merge")
            seen.add(pair)

    @property
    def size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    def merge_ranks(self) -> dict[tuple[int, int], int]:
        return {pair: token_id for token_id, pair in enumerate(self.merges, BASE_VOCAB_SIZE)}
