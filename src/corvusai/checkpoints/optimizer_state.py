"""Named AdamW moment and step serialization without optimizer object deserialization."""

import math
from typing import Any

import torch

from corvusai.checkpoints.checkpoint_metadata import require_fields
from corvusai.core.errors import CheckpointError
from corvusai.models.transformer.causal_transformer import CausalTransformer

_FIELDS = ("step", "exp_avg", "exp_avg_sq")


def _groups(model: CausalTransformer, optimizer: torch.optim.AdamW) -> list[dict[str, Any]]:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    result = []
    covered = []
    for group in optimizer.param_groups:
        try:
            group_names = [names[id(parameter)] for parameter in group["params"]]
        except KeyError as exc:
            raise CheckpointError("Optimizer parameter does not belong to model") from exc
        covered.extend(group_names)
        result.append({"names": group_names, "lr": group["lr"]})
    if len(covered) != len(names) or set(covered) != set(names.values()):
        raise CheckpointError("Optimizer must cover each model parameter exactly once")
    return result


def _validate_tensor(
    value: torch.Tensor, *, shape: torch.Size, dtype: torch.dtype, name: str
) -> None:
    if (
        value.shape != shape
        or value.dtype != dtype
        or value.device.type != "cpu"
        or not torch.isfinite(value).all().item()
    ):
        raise CheckpointError(f"Invalid optimizer tensor {name}")


def _validate_group_rates(groups: list[dict[str, Any]], expected_lr: float) -> None:
    for group in groups:
        rate = group["lr"]
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate != expected_lr:
            raise CheckpointError("Invalid checkpoint optimizer learning rate")


def export_optimizer(
    model: CausalTransformer,
    optimizer: torch.optim.AdamW,
    reference: torch.optim.AdamW,
    step: int,
    expected_lr: float,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    if type(optimizer) is not torch.optim.AdamW:
        raise CheckpointError("Checkpoint requires reference AdamW optimizer")
    groups = _groups(model, optimizer)
    expected = _groups(model, reference)
    _validate_group_rates(groups, expected_lr)
    if [group["names"] for group in groups] != [group["names"] for group in expected]:
        raise CheckpointError("Optimizer parameter grouping differs from reference AdamW")
    for actual, expected_group in zip(optimizer.param_groups, reference.param_groups, strict=True):
        if {k: v for k, v in actual.items() if k not in ("params", "lr")} != {
            k: v for k, v in expected_group.items() if k not in ("params", "lr")
        }:
            raise CheckpointError("Optimizer options differ from reference AdamW configuration")
    tensors: dict[str, torch.Tensor] = {}
    parameters = dict(model.named_parameters())
    expected_state = set(parameters.values()) if step else set()
    if set(optimizer.state) != expected_state:
        raise CheckpointError("Unexpected AdamW state at checkpoint step")
    if step:
        for name, parameter in parameters.items():
            state = optimizer.state[parameter]
            require_fields(state, set(_FIELDS), "AdamW state")
            for field in _FIELDS:
                value = state[field]
                if not isinstance(value, torch.Tensor):
                    raise CheckpointError("AdamW state values must be tensors")
                tensors[f"{name}/{field}"] = value.detach().contiguous()
    _validate_state(tensors, parameters, step)
    return tensors, groups


def _validate_state(
    tensors: dict[str, torch.Tensor],
    parameters: dict[str, torch.nn.Parameter],
    step: int,
) -> None:
    expected = {f"{name}/{field}" for name in parameters for field in _FIELDS} if step else set()
    if set(tensors) != expected:
        raise CheckpointError("Unexpected optimizer tensor names")
    if not step:
        return
    for name, parameter in parameters.items():
        counter = tensors[f"{name}/step"]
        _validate_tensor(counter, shape=torch.Size([]), dtype=torch.float32, name=f"{name}/step")
        if counter.item() != step:
            raise CheckpointError("AdamW step differs from training state")
        for field in ("exp_avg", "exp_avg_sq"):
            value = tensors[f"{name}/{field}"]
            _validate_tensor(
                value, shape=parameter.shape, dtype=parameter.dtype, name=f"{name}/{field}"
            )
            if field == "exp_avg_sq" and (value < 0).any().item():
                raise CheckpointError("AdamW second moment must be nonnegative")


def import_optimizer(
    model: CausalTransformer,
    optimizer: torch.optim.AdamW,
    tensors: dict[str, torch.Tensor],
    groups_value: Any,
    step: int,
    expected_lr: float,
) -> None:
    expected = _groups(model, optimizer)
    if not isinstance(groups_value, list) or len(groups_value) != len(expected):
        raise CheckpointError("Invalid optimizer parameter groups")
    groups = [require_fields(group, {"names", "lr"}, "optimizer group") for group in groups_value]
    if [group["names"] for group in groups] != [group["names"] for group in expected]:
        raise CheckpointError("Optimizer parameter names or order do not match model")
    _validate_group_rates(groups, expected_lr)
    parameters = dict(model.named_parameters())
    _validate_state(tensors, parameters, step)
    for group, saved in zip(optimizer.param_groups, groups, strict=True):
        group["lr"] = saved["lr"]
    if step:
        for name, parameter in parameters.items():
            optimizer.state[parameter] = {
                field: tensors[f"{name}/{field}"].clone() for field in _FIELDS
            }
