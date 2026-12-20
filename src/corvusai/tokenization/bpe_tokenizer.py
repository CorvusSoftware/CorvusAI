"""Encoding and reversible UTF-8 byte-level decoding."""

from collections.abc import Iterable
from dataclasses import dataclass

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.vocabulary import (
    BASE_VOCAB_SIZE,
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    SPECIAL_TOKENS,
    Vocabulary,
)


def byte_tokens(text: str) -> list[int]:
    if not isinstance(text, str):
        raise TokenizerError("Tokenizer input must be text")
    try:
        return [BYTE_OFFSET + value for value in text.encode("utf-8")]
    except UnicodeError as exc:
        raise TokenizerError("Invalid Unicode input") from exc


def merge_pair(tokens: list[int], pair: tuple[int, int], token_id: int) -> list[int]:
    result: list[int] = []
    index = 0
    while index < len(tokens):
        if index + 1 < len(tokens) and tokens[index] == pair[0] and tokens[index + 1] == pair[1]:
            result.append(token_id)
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return result


@dataclass(frozen=True, slots=True)
class BPETokenizer:
    vocabulary: Vocabulary = Vocabulary()
    target_vocab_size: int = 32768

    def __post_init__(self) -> None:
        if (
            not isinstance(self.vocabulary, Vocabulary)
            or type(self.target_vocab_size) is not int
            or self.target_vocab_size < self.vocabulary.size
        ):
            raise TokenizerError("Invalid target vocabulary size")

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        tokens = byte_tokens(text)
        ranks = self.vocabulary.merge_ranks()
        while len(tokens) > 1:
            candidates = (pair for pair in zip(tokens, tokens[1:], strict=False) if pair in ranks)
            selected = min(candidates, key=ranks.__getitem__, default=None)
            if selected is None:
                break
            tokens = merge_pair(tokens, selected, ranks[selected])
        return ([BOS_ID] if add_bos else []) + tokens + ([EOS_ID] if add_eos else [])

    def decode(
        self,
        tokens: Iterable[int],
        *,
        skip_special_tokens: bool = False,
        max_output_bytes: int = 16 * 1024 * 1024,
    ) -> str:
        if type(max_output_bytes) is not int or max_output_bytes < 0:
            raise TokenizerError("Invalid decode byte budget")
        # Saturated lengths reject exponentially expanding merge trees before allocation.
        lengths = [0 if skip_special_tokens else len(value) for value in SPECIAL_TOKENS]
        lengths.extend([1] * (BASE_VOCAB_SIZE - BYTE_OFFSET))
        for left, right in self.vocabulary.merges:
            lengths.append(min(max_output_bytes + 1, lengths[left] + lengths[right]))
        # Keep the vocabulary compact; expand merge trees iteratively only for used tokens.
        output = bytearray()
        for token in tokens:
            if type(token) is not int or not 0 <= token < self.vocabulary.size:
                raise TokenizerError("Unknown token ID")
            if lengths[token] > max_output_bytes - len(output):
                raise TokenizerError("Decode output exceeds byte budget")
            if token < BYTE_OFFSET:
                if not skip_special_tokens:
                    output.extend(SPECIAL_TOKENS[token].encode())
                continue
            stack = [token]
            while stack:
                current = stack.pop()
                if current < BASE_VOCAB_SIZE:
                    output.append(current - BYTE_OFFSET)
                else:
                    left, right = self.vocabulary.merges[current - BASE_VOCAB_SIZE]
                    stack.extend((right, left))
        try:
            return output.decode("utf-8")
        except UnicodeError as exc:
            raise TokenizerError("Token sequence is not valid UTF-8") from exc
