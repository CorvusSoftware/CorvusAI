"""Encoding and reversible UTF-8 byte-level decoding."""

from collections.abc import Iterable
from dataclasses import dataclass

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.byte_decoder import TokenByteDecoder
from corvusai.tokenization.vocabulary import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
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
        decoder = TokenByteDecoder(
            self.vocabulary,
            skip_special_tokens=skip_special_tokens,
            max_output_bytes=max_output_bytes,
        )
        output = bytearray()
        for token in tokens:
            output.extend(decoder.expand(token))
        try:
            return output.decode("utf-8")
        except UnicodeError as exc:
            raise TokenizerError("Token sequence is not valid UTF-8") from exc
