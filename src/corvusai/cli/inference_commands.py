"""Presentation of local text generation through the CLI."""

import sys

from corvusai.inference.configuration import load_inference_config
from corvusai.inference.inference_engine import InferenceEngine


def _write_text(text: str) -> None:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def generate_command(
    config_path: str, checkpoint: str, tokenizer: str, prompt: str, *, stream: bool
) -> None:
    engine = InferenceEngine.from_checkpoint(
        checkpoint, tokenizer, load_inference_config(config_path)
    )
    if stream:
        count = 0
        for chunk in engine.stream(prompt):
            _write_text(chunk.text)
            if chunk.token_id is not None:
                count += 1
            if chunk.stop_reason is not None:
                print(f"Stop: {chunk.stop_reason}; generated tokens: {count}", file=sys.stderr)
    else:
        result = engine.generate(prompt)
        _write_text(result.text)
        print(
            f"Stop: {result.stop_reason}; generated tokens: {result.generated_tokens}",
            file=sys.stderr,
        )
