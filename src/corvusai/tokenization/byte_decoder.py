"""Bounded byte expansion shared by strict and incremental UTF-8 decoding."""

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.vocabulary import (
    BASE_VOCAB_SIZE,
    BYTE_OFFSET,
    SPECIAL_TOKENS,
    Vocabulary,
)


class TokenByteDecoder:
    def __init__(
        self,
        vocabulary: Vocabulary,
        *,
        skip_special_tokens: bool,
        max_output_bytes: int,
    ) -> None:
        if type(max_output_bytes) is not int or max_output_bytes < 0:
            raise TokenizerError("Invalid decode byte budget")
        self.vocabulary = vocabulary
        self.skip_special_tokens = skip_special_tokens
        self.remaining = max_output_bytes
        lengths = [0 if skip_special_tokens else len(value) for value in SPECIAL_TOKENS]
        lengths.extend([1] * (BASE_VOCAB_SIZE - BYTE_OFFSET))
        for left, right in vocabulary.merges:
            lengths.append(min(max_output_bytes + 1, lengths[left] + lengths[right]))
        self._lengths = lengths

    def expand(self, token: int) -> bytes:
        if type(token) is not int or not 0 <= token < self.vocabulary.size:
            raise TokenizerError("Unknown token ID")
        size = self._lengths[token]
        if size > self.remaining:
            raise TokenizerError("Decode output exceeds byte budget")
        self.remaining -= size
        if token < BYTE_OFFSET:
            return b"" if self.skip_special_tokens else SPECIAL_TOKENS[token].encode()
        output = bytearray()
        stack = [token]
        while stack:
            current = stack.pop()
            if current < BASE_VOCAB_SIZE:
                output.append(current - BYTE_OFFSET)
            else:
                left, right = self.vocabulary.merges[current - BASE_VOCAB_SIZE]
                stack.extend((right, left))
        return bytes(output)
