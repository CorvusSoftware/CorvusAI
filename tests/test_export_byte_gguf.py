import hashlib
import struct
from pathlib import Path

import pytest
import torch

from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE
from examples.arithmetic_demo import chat_prompt, tasks
from examples.export_byte_gguf import export


def make_checkpoint(path: Path, merges: list[tuple[int, int]]) -> tuple[Path, Path]:
    tokenizer = path / "tokenizer.json"
    bpe = ByteBPE(merges)
    bpe.save(tokenizer)
    config = ModernConfig(
        vocab_size=bpe.vocab_size, context_length=32, width=16, heads=2, layers=1, kv_heads=1,
    )
    model = ModernCorvusTransformer(config)
    checkpoint = path / "model.pt"
    torch.save({
        "format": "corvus-modern-bpe-checkpoint-v1",
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "config": vars(config), "model": model.state_dict(),
    }, checkpoint)
    return checkpoint, tokenizer


def test_byte_gguf_has_empty_merge_table_and_wont_overwrite(tmp_path: Path):
    checkpoint, tokenizer = make_checkpoint(tmp_path, [])
    output = tmp_path / "model.gguf"
    export(checkpoint, tokenizer, output)
    data = output.read_bytes()
    magic, version, tensors, _ = struct.unpack_from("<4sIQQ", data)
    assert (magic, version, tensors) == (b"GGUF", 3, 12)
    key = b"tokenizer.ggml.merges"
    offset = data.index(key) + len(key)
    assert struct.unpack_from("<IIQ", data, offset) == (9, 8, 0)
    with pytest.raises(FileExistsError):
        export(checkpoint, tokenizer, output)
    assert output.read_bytes() == data


def test_export_rejects_merges_or_unmatched_tokenizer(tmp_path: Path):
    checkpoint, tokenizer = make_checkpoint(tmp_path, [(97, 98)])
    output = tmp_path / "model.gguf"
    with pytest.raises(ValueError, match="merge-free"):
        export(checkpoint, tokenizer, output)
    ByteBPE().save(tokenizer)
    with pytest.raises(ValueError, match="does not match"):
        export(checkpoint, tokenizer, output)
    assert not output.exists()

def test_single_turn_chat_template_fits_a_byte_demo_window():
    raw = 'def f(a, b):\n    """Add the two arguments."""\n    return a '
    assert chat_prompt(raw) == (
        '<|im_start|>user\ndef f(a, b):\n    """Add the two arguments."""\n    return a'
        '<|im_end|>\n<|im_start|>assistant\n'
    )
    for split in tasks():
        assert all(len(chat_prompt(prompt).encode()) + 12 <= 160 for prompt, _, _ in split)
