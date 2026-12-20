"""Read-only token-weighted evaluation of held-out samples."""

import torch

from corvusai.core.errors import TrainingError
from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.evaluation.metrics import EvaluationMetrics, summarize_loss
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.loss import token_loss


def evaluate(
    model: CausalTransformer,
    dataset: LanguageModelingDataset,
    batch_size: int,
) -> EvaluationMetrics:
    if (
        type(batch_size) is not int
        or batch_size < 1
        or dataset.sequence_length > model.config.max_sequence_length
    ):
        raise TrainingError("Invalid evaluation batch size or sequence length")
    collator = BatchCollator(dataset.sequence_length)
    total = 0.0
    tokens = 0
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(dataset), batch_size):
                batch = collator(
                    [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
                )
                logits = model(batch["input_ids"], batch["attention_mask"])
                loss, count = token_loss(logits, batch["labels"])
                total += float(loss.item())
                tokens += count
        return summarize_loss(total, tokens)
    finally:
        model.train(was_training)
