"""Local corpus and tokenizer command implementations."""

from pathlib import Path

from corvusai.data.configuration import load_data_config
from corvusai.data.datasets.corpus_storage import load_corpus_split, prepare_corpus, save_corpus
from corvusai.tokenization.bpe_trainer import train_tokenizer
from corvusai.tokenization.tokenizer_storage import save_tokenizer


def prepare_data_command(config_path: str, output: str) -> None:
    config = load_data_config(config_path)
    splits = prepare_corpus(config)
    save_corpus(splits, output)
    print(f"Train: {len(splits.train)} documents")
    print(f"Validation: {len(splits.validation)} documents")
    print(f"Test: {len(splits.test)} documents")
    print(f"Corpus saved: {Path(output)}")


def train_tokenizer_command(config_path: str, corpus: str, output: str) -> None:
    config = load_data_config(config_path)
    training = load_corpus_split(corpus, "train")
    tokenizer = train_tokenizer(
        (doc.text for doc in training),
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
    )
    save_tokenizer(tokenizer, output)
    print(f"Training documents: {len(training)}")
    print(f"Vocabulary size: {tokenizer.vocabulary.size}")
    print(f"Target vocabulary size: {tokenizer.target_vocab_size}")
    print(f"Tokenizer saved: {Path(output)}")
