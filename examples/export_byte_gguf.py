"""Export CorvusBrain's modern, merge-free byte model as a Llama F32 GGUF."""

import argparse
import hashlib
import struct
import sys
from array import array
from pathlib import Path

import torch

from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE

UINT32, FLOAT32, BOOL, STRING, ARRAY = 4, 6, 7, 8, 9


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _encode(kind, value):
    if kind == STRING:
        return _string(value)
    if kind == ARRAY:
        inner_kind, values = value
        return struct.pack("<IQ", inner_kind, len(values)) + b"".join(
            _encode(inner_kind, item) for item in values
        )
    return struct.pack({UINT32: "<I", FLOAT32: "<f", BOOL: "<?"}[kind], value)


def _byte_symbols() -> list[str]:
    # The canonical GPT-2 byte-to-Unicode mapping, in raw byte ID order.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    missing = iter(range(256, 512))
    return [chr(byte if byte in visible else next(missing)) for byte in range(256)]


def _tensors(model):
    yield "token_embd.weight", model.tokens.weight
    yield "output_norm.weight", model.norm.weight
    yield "output.weight", model.head.weight
    for i, block in enumerate(model.blocks):
        for name, layer in (
            ("attn_norm", block.norm1), ("attn_q", block.q), ("attn_k", block.k),
            ("attn_v", block.v), ("attn_output", block.o), ("ffn_norm", block.norm2),
            ("ffn_gate", block.gate), ("ffn_up", block.up), ("ffn_down", block.down),
        ):
            yield f"blk.{i}.{name}.weight", layer.weight


def export(checkpoint: Path, tokenizer: Path, output: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != "corvus-modern-bpe-checkpoint-v1":
        raise ValueError("Expected a modern CorvusBrain checkpoint")
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match checkpoint")
    config = ModernConfig(**state["config"])
    if ByteBPE.load(tokenizer).merges or config.vocab_size != 256:
        raise ValueError("GGUF export requires the 256-token, merge-free byte tokenizer")
    model = ModernCorvusTransformer(config)
    model.load_state_dict(state["model"])
    h = config.width // config.heads
    metadata = [
        ("general.architecture", STRING, "llama"),
        ("general.name", STRING, "CorvusBrain byte demo"),
        ("general.file_type", UINT32, 0),  # F32
        ("llama.context_length", UINT32, config.context_length),
        ("llama.embedding_length", UINT32, config.width),
        ("llama.block_count", UINT32, config.layers),
        ("llama.feed_forward_length", UINT32, 4 * config.width),
        ("llama.attention.head_count", UINT32, config.heads),
        ("llama.attention.head_count_kv", UINT32, config.kv_heads),
        ("llama.attention.layer_norm_rms_epsilon", FLOAT32, model.norm.eps),
        ("llama.rope.dimension_count", UINT32, h),
        ("llama.rope.freq_base", FLOAT32, config.rope_base),
        ("tokenizer.ggml.model", STRING, "gpt2"),
        ("tokenizer.ggml.pre", STRING, "gpt-2"),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, _byte_symbols())),
        ("tokenizer.ggml.merges", ARRAY, (STRING, [])),
        ("tokenizer.ggml.bos_token_id", UINT32, 0),
        ("tokenizer.ggml.eos_token_id", UINT32, 0),
        ("tokenizer.ggml.add_bos_token", BOOL, False),
        ("tokenizer.ggml.add_eos_token", BOOL, False),
    ]
    tensors = list(_tensors(model))
    offset = 0
    with output.open("xb") as file:
        file.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
        for key, kind, value in metadata:
            file.write(_string(key) + struct.pack("<I", kind) + _encode(kind, value))
        for name, weight in tensors:
            shape = tuple(reversed(weight.shape))
            file.write(_string(name) + struct.pack("<I", len(shape)))
            file.write(struct.pack("<" + "Q" * len(shape), *shape))
            file.write(struct.pack("<IQ", 0, offset))  # GGML_TYPE_F32
            offset += (weight.numel() * 4 + 31) // 32 * 32
        file.write(bytes(-file.tell() % 32))
        for _, weight in tensors:
            floats = array("f", weight.detach().flatten().tolist())
            if floats.itemsize != 4:
                raise RuntimeError("Export requires 32-bit native floats")
            if sys.byteorder == "big":
                floats.byteswap()
            data = floats.tobytes()
            file.write(data)
            file.write(bytes(-len(data) % 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
