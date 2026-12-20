"""Deterministic reference BPE learning from training documents only."""

from collections import Counter
from collections.abc import Iterable

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.bpe_tokenizer import BPETokenizer, byte_tokens, merge_pair
from corvusai.tokenization.vocabulary import BASE_VOCAB_SIZE, Vocabulary


def train_tokenizer(
    training_texts: Iterable[str], *, vocab_size: int = 32768, min_frequency: int = 2
) -> BPETokenizer:
    if type(vocab_size) is not int or vocab_size < BASE_VOCAB_SIZE:
        raise TokenizerError("Vocabulary target must be at least 260")
    if type(min_frequency) is not int or min_frequency < 1:
        raise TokenizerError("Minimum frequency must be a positive integer")
    corpus = [byte_tokens(text) for text in training_texts]
    if not corpus or not any(corpus):
        raise TokenizerError("Tokenizer training requires nonempty text")
    merges: list[tuple[int, int]] = []
    while BASE_VOCAB_SIZE + len(merges) < vocab_size:
        counts: Counter[tuple[int, int]] = Counter()
        for tokens in corpus:
            counts.update(zip(tokens, tokens[1:], strict=False))
        if not counts:
            break
        pair = min(counts, key=lambda candidate: (-counts[candidate], candidate))
        if counts[pair] < min_frequency:
            break
        token_id = BASE_VOCAB_SIZE + len(merges)
        corpus = [merge_pair(tokens, pair, token_id) for tokens in corpus]
        merges.append(pair)
    return BPETokenizer(Vocabulary(tuple(merges)), vocab_size)
