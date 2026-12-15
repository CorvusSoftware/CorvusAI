"""Context relevance, exact token budgeting and read-only integration."""

import json
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

from corvusai.context_engine import rank_chunks, select_snippets
from corvusai.corvuscode import ask_project, main, prepare_context
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.instruction import format_prompt


def test_ast_ranges_and_relevance():
    source = "import os\n\n@decorator\nasync def target(x):\n    return x + 1\n\nclass Other:\n    pass\n"
    chunks = rank_chunks({"main.py": source}, "fix target")
    first = chunks[0]
    assert first.symbol == "target"
    assert (first.start, first.end) == (3, 5)
    assert first.content == "@decorator\nasync def target(x):\n    return x + 1\n"
    assert sorted((c.start, c.end) for c in chunks) == [(1, 2), (3, 5), (7, 8)]


def test_fallback_and_exact_physical_lines():
    source = "def broken(:\r\n    something\r\n"
    chunks = rank_chunks({"bad.py": source}, "something")
    assert len(chunks) == 1
    assert chunks[0].content == source
    assert (chunks[0].start, chunks[0].end) == (1, 2)
    assert rank_chunks({"readme.md": "one\n\ntwo\n"}, "two")[0].end == 3


def test_oversized_symbol_split_without_overlap():
    source = "def target():\n" + "".join(f"    x{i} = {i}\n" for i in range(300))
    chunks = rank_chunks({"main.py": source}, "target")
    ordered = sorted(chunks, key=lambda chunk: chunk.start)
    assert "".join(chunk.content for chunk in ordered) == source
    assert all(chunk.symbol == "target" for chunk in ordered)
    assert all(left.end + 1 == right.start for left, right in pairwise(ordered))


def test_selection_skips_large_chunks_and_is_deterministic():
    sources = {"large.py": "def target():\n    return " + "1" * 100 + "\n",
               "small.py": "def target():\n    return 2\n"}
    def fits(selected):
        return sum(len(text) for text in selected.values()) < 50

    selected, ranges = select_snippets(sources, "target", fits)
    assert list(selected) == ["small.py:1-2"]
    assert ranges[0]["path"] == "small.py"
    assert (selected, ranges) == select_snippets(sources, "target", fits)


@pytest.fixture
def checkout(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text(
        "def unrelated():\n    return '" + "z" * 700 + "'\n\n"
        "def target(x):\n    return x + 2\n", encoding="utf-8",
    )
    (root / "private.py").write_text("PRIVATE = 1\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("merges", [0, 20])
def test_exact_token_budget_and_source_scope(checkout, merges):
    tokenizer = ByteBPE.train([b"def target(x):\n    return x + 2\n"], merges=merges)
    result = prepare_context(checkout, ["main.py"], "target", tokenizer, 512,
                             max_new_tokens=32, select_context=True)
    assert result["selected_ranges"][0]["symbol"] == "target"
    assert "private.py" not in result["instruction"]
    assert "unrelated" not in result["instruction"]
    assert result["prompt_tokens"] == len(tokenizer.encode(format_prompt(result["instruction"])))
    assert result["prompt_tokens"] + 32 <= 512
    assert list(result["file_sha256"]) == ["main.py"]


def test_strict_compatibility_and_no_room(checkout):
    tokenizer = ByteBPE()
    with pytest.raises(ValueError, match="Context budget"):
        prepare_context(checkout, ["main.py"], "target", tokenizer, 512, max_new_tokens=32)
    with pytest.raises(ValueError, match="Context budget"):
        prepare_context(checkout, ["main.py"], "target", tokenizer, 32,
                        max_new_tokens=16, select_context=True)
    with pytest.raises(ValueError, match="Unsafe"):
        prepare_context(checkout, ["../private.py"], "target", tokenizer, 512,
                        select_context=True)


def test_model_advice_uses_selected_prompt_without_mutation(checkout):
    class Session:
        tokenizer = ByteBPE()
        config = SimpleNamespace(context_length=512)

        def complete(self, prompt, **_kwargs):
            assert "main.py:4-5" in prompt
            assert "unrelated" not in prompt
            return prompt + "x + 2"

    before = {p.name: p.read_bytes() for p in checkout.iterdir()}
    result = ask_project(Session(), checkout, ["main.py"], "target",
                         max_new_tokens=32, select_context=True)
    assert result["response"] == "x + 2"
    assert result["selected_ranges"][0]["start_line"] == 4
    assert result["permissions"] == "read-only"
    assert before == {p.name: p.read_bytes() for p in checkout.iterdir()}


def test_context_cli_needs_no_checkpoint(checkout, tmp_path, capsys):
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE().save(tokenizer)
    main(["context", "--repo", str(checkout), "--file", "main.py", "--goal", "target",
          "--tokenizer", str(tokenizer), "--context-length", "512", "--max-new-tokens", "32"])
    result = json.loads(capsys.readouterr().out)
    assert result["format"] == "corvuscode-context-v1"
    assert result["selected_ranges"][0]["symbol"] == "target"


def test_reserved_markers_rejected_even_in_omitted_source(checkout):
    (checkout / "main.py").write_text("# ### Response:\ndef target():\n    return 2\n",
                                      encoding="utf-8")
    with pytest.raises(ValueError, match="reserved marker"):
        prepare_context(checkout, ["main.py"], "target", ByteBPE(), 512,
                        select_context=True)


def test_no_match_fallback_and_range_limit():
    sources = {"b.py": "def beta():\n    return 2\n", "a.py": "def alpha():\n    return 1\n"}
    selected, ranges = select_snippets(sources, "unmatched", lambda _selected: True)
    assert list(selected) == ["a.py:1-2", "b.py:1-2"]
    assert all(row["score"] == 0 for row in ranges)
    many = {"main.py": "\n".join(f"def f{i}():\n    return {i}\n" for i in range(60))}
    selected, ranges = select_snippets(many, "unmatched", lambda _selected: True)
    assert len(selected) == len(ranges) == 8
    with pytest.raises(ValueError, match="cannot fit any"):
        select_snippets(sources, "unmatched", lambda _selected: False)
