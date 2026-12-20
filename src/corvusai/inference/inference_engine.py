"""Composition of the loaded reference model and its tokenizer."""

from collections.abc import Iterator
from pathlib import Path

from corvusai.checkpoints.model_loader import load_inference_model
from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.generation_state import GenerationChunk, GenerationResult, StopReason
from corvusai.inference.generator import generate_tokens
from corvusai.inference.streaming import stream_tokens
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer


class InferenceEngine:
    def __init__(
        self,
        model: CausalTransformer,
        tokenizer: BPETokenizer,
        config: InferenceConfig,
    ) -> None:
        if model.config.vocab_size != tokenizer.vocabulary.size:
            raise InferenceError("Tokenizer vocabulary size must match model")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.config = config

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        config: InferenceConfig,
    ) -> "InferenceEngine":
        model, tokenizer = load_inference_model(checkpoint_path, tokenizer_path)
        return cls(model, tokenizer, config)

    def _tokens(self, prompt: str) -> tuple[int, Iterator[tuple[int | None, StopReason | None]]]:
        ids = self.tokenizer.encode(prompt, add_bos=True)
        return len(ids), generate_tokens(self.model, ids, self.config)

    def stream(self, prompt: str) -> Iterator[GenerationChunk]:
        _, events = self._tokens(prompt)
        yield from stream_tokens(events, self.tokenizer.vocabulary, self.config.max_output_bytes)

    def generate(self, prompt: str) -> GenerationResult:
        count, events = self._tokens(prompt)
        fragments: list[str] = []
        ids: list[int] = []
        for chunk in stream_tokens(events, self.tokenizer.vocabulary, self.config.max_output_bytes):
            fragments.append(chunk.text)
            if chunk.token_id is not None:
                ids.append(chunk.token_id)
            if chunk.stop_reason is not None:
                return GenerationResult("".join(fragments), tuple(ids), count, chunk.stop_reason)
        raise InferenceError("Generation ended without a stop reason")
