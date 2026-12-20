"""Decode generated BPE bytes once, including split or invalid Unicode."""

import codecs
from collections.abc import Iterable, Iterator

from corvusai.core.errors import InferenceError
from corvusai.inference.generation_state import GenerationChunk, StopReason
from corvusai.tokenization.byte_decoder import TokenByteDecoder
from corvusai.tokenization.vocabulary import Vocabulary


def stream_tokens(
    events: Iterable[tuple[int | None, StopReason | None]],
    vocabulary: Vocabulary,
    max_output_bytes: int,
) -> Iterator[GenerationChunk]:
    raw = TokenByteDecoder(
        vocabulary,
        skip_special_tokens=True,
        max_output_bytes=max_output_bytes,
    )
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    emitted = 0

    def decode(data: bytes, *, final: bool) -> str:
        nonlocal emitted
        text = decoder.decode(data, final=final)
        emitted += len(text.encode("utf-8"))
        if emitted > max_output_bytes:
            raise InferenceError("Decoded text exceeds output byte budget")
        return text

    for token, reason in events:
        if token is not None:
            yield GenerationChunk(decode(raw.expand(token), final=False), token)
        if reason is not None:
            yield GenerationChunk(decode(b"", final=True), None, reason)
            return
    raise InferenceError("Generation ended without a stop reason")
