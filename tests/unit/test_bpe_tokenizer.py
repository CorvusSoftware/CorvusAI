import pytest

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.bpe_trainer import train_tokenizer
from corvusai.tokenization.vocabulary import BOS_ID, EOS_ID, Vocabulary


def test_known_merges_and_tie_breaks() -> None:
    tokenizer = train_tokenizer(["abab", "abab"], vocab_size=262)
    assert tokenizer.vocabulary.merges == ((101, 102), (260, 260))
    assert tokenizer.encode("abab") == [261]
    assert tokenizer.decode([261]) == "abab"
    tie = train_tokenizer(["ba", "ab"], vocab_size=261, min_frequency=1)
    assert tie.vocabulary.merges == ((101, 102),)


def test_overlapping_pairs_and_document_boundary() -> None:
    tokenizer = train_tokenizer(["aaa"], vocab_size=261)
    assert tokenizer.encode("aaa") == [260, 101]
    assert train_tokenizer(["a", "b"], min_frequency=1).vocabulary.size == 260


@pytest.mark.parametrize(
    "text", ["", "Bonjour é", "日本語", "مرحبا", "🙂\n\x00", "e\u0301", "<BOS>"]
)
def test_utf8_roundtrip(text: str) -> None:
    tokenizer = train_tokenizer(["Bonjour é 日本語 مرحبا 🙂", text])
    assert tokenizer.decode(tokenizer.encode(text)) == text
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert tokenizer.decode(ids, skip_special_tokens=True) == text


def test_reproducibility_and_early_stop() -> None:
    corpus = ["abc abc", "xyz xyz", "abc xyz"]
    a = train_tokenizer(corpus)
    b = train_tokenizer(reversed(corpus))
    assert a == b
    assert a.vocabulary.size < a.target_vocab_size


@pytest.mark.parametrize("pair", [((260, 4),), ((0, 4),), ((4, 5), (4, 5)), ((True, 4),)])
def test_bad_vocabulary(pair: tuple[tuple[int, int], ...]) -> None:
    with pytest.raises(TokenizerError):
        Vocabulary(pair)


def test_bad_input() -> None:
    tokenizer = BPETokenizer()
    for tokens in ([-1], [260], [True], [259]):
        with pytest.raises(TokenizerError):
            tokenizer.decode(tokens)
    with pytest.raises(TokenizerError):
        tokenizer.encode("\ud800")
    with pytest.raises(TokenizerError):
        train_tokenizer([])
    with pytest.raises(TokenizerError):
        train_tokenizer(["x"], vocab_size=259)
