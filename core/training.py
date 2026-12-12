from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .data import WindowSet


@dataclass(frozen=True)
class TrainingResult:
    best_state: dict[str, torch.Tensor]
    best_epoch: int
    best_validation_mse: float
    best_validation_mse_by_target: tuple[float, float]
    history: pd.DataFrame
    training_seconds: float


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _condition_balanced_loader(
    windows: WindowSet,
    *,
    batch_size: int,
    steps_per_epoch: int,
    seed: int,
) -> DataLoader:
    counts = {
        int(condition): int(np.sum(windows.condition_ids == condition))
        for condition in np.unique(windows.condition_ids)
    }
    weights = np.array(
        [1.0 / counts[int(condition)] for condition in windows.condition_ids],
        dtype=np.float64,
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=int(batch_size * steps_per_epoch),
        replacement=True,
        generator=generator,
    )
    dataset = TensorDataset(
        torch.from_numpy(windows.x).float(),
        torch.from_numpy(windows.y).float(),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def _evaluation_loader(
    windows: WindowSet,
    *,
    batch_size: int,
    with_targets: bool,
) -> DataLoader:
    tensors: tuple[torch.Tensor, ...]
    if with_targets:
        tensors = (
            torch.from_numpy(windows.x).float(),
            torch.from_numpy(windows.y).float(),
        )
    else:
        tensors = (torch.from_numpy(windows.x).float(),)
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=min(batch_size, len(windows)),
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _optimizer(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    group_lrs: dict[str, float] | None,
) -> torch.optim.Optimizer:
    if not group_lrs:
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    named = list(model.named_parameters())
    assigned: set[int] = set()
    groups: list[dict[str, object]] = []
    for prefix, group_lr in group_lrs.items():
        parameters = [
            parameter
            for name, parameter in named
            if name.startswith(prefix) and parameter.requires_grad
        ]
        if not parameters:
            raise ValueError(f"No optimizer parameters for prefix {prefix!r}")
        groups.append({"params": parameters, "lr": float(group_lr)})
        assigned.update(id(parameter) for parameter in parameters)
    remaining = [
        parameter
        for _, parameter in named
        if parameter.requires_grad and id(parameter) not in assigned
    ]
    if remaining:
        groups.append({"params": remaining, "lr": float(learning_rate)})
    return torch.optim.AdamW(
        groups,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def channel_balanced_mse(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"Prediction {tuple(prediction.shape)} != target {tuple(target.shape)}"
        )
    return ((prediction - target) ** 2).mean(dim=(0, 1)).mean()


@torch.no_grad()
def validation_mse(
    model: nn.Module,
    windows: WindowSet,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    sum_squared = torch.zeros(2, dtype=torch.float64)
    elements = 0
    for batch_x, batch_y in _evaluation_loader(
        windows, batch_size=batch_size, with_targets=True
    ):
        prediction = model(batch_x.to(device, non_blocking=True))
        target = batch_y.to(device, non_blocking=True)
        sum_squared += (
            (prediction - target) ** 2
        ).sum(dim=(0, 1)).detach().cpu().to(torch.float64)
        elements += int(target.shape[0] * target.shape[1])
    return (sum_squared / elements).numpy()


def train_model(
    model: nn.Module,
    *,
    train: WindowSet,
    validation: WindowSet,
    config: dict[str, object],
    model_parameters: dict[str, object],
    group_lrs: dict[str, float] | None,
    seed: int,
    device: torch.device,
) -> TrainingResult:
    training = dict(config["training"])
    set_reproducibility(seed)
    model.to(device)
    optimizer = _optimizer(
        model,
        learning_rate=float(model_parameters["learning_rate"]),
        weight_decay=float(model_parameters["weight_decay"]),
        group_lrs=group_lrs,
    )
    loader = _condition_balanced_loader(
        train,
        batch_size=int(training["train_batch_size"]),
        steps_per_epoch=int(training["steps_per_epoch"]),
        seed=seed,
    )
    epochs = int(training["epochs"])
    patience = int(training["patience"])
    min_delta = float(training["min_delta"])
    gradient_clip = float(training["gradient_clip"])
    eval_batch_size = int(training["eval_batch_size"])
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_value = float("inf")
    best_by_target: tuple[float, float] | None = None
    stale = 0
    rows: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = torch.zeros(2, dtype=torch.float64)
        train_elements = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = channel_balanced_mse(prediction, batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            train_sum += (
                (prediction - batch_y) ** 2
            ).sum(dim=(0, 1)).detach().cpu().to(torch.float64)
            train_elements += int(batch_y.shape[0] * batch_y.shape[1])
            loss.backward()
            if gradient_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        train_by_target = (train_sum / train_elements).numpy()
        validation_by_target = validation_mse(
            model,
            validation,
            batch_size=eval_batch_size,
            device=device,
        )
        validation_value = float(validation_by_target.mean())
        rows.append(
            {
                "epoch": epoch,
                "train_mse_scaled": float(train_by_target.mean()),
                "train_mse_scaled_pitch": float(train_by_target[0]),
                "train_mse_scaled_heave": float(train_by_target[1]),
                "validation_mse_scaled": validation_value,
                "validation_mse_scaled_pitch": float(validation_by_target[0]),
                "validation_mse_scaled_heave": float(validation_by_target[1]),
            }
        )
        if validation_value < best_value - min_delta:
            best_value = validation_value
            best_epoch = epoch
            best_by_target = (
                float(validation_by_target[0]),
                float(validation_by_target[1]),
            )
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"      epoch={epoch:03d} "
                f"train={train_by_target.mean():.6g} "
                f"val={validation_value:.6g} "
                f"P={validation_by_target[0]:.6g} "
                f"H={validation_by_target[1]:.6g}",
                flush=True,
            )
        if stale >= patience:
            break

    if best_state is None or best_by_target is None:
        raise RuntimeError("No valid checkpoint was produced")
    model.load_state_dict(best_state)
    return TrainingResult(
        best_state=best_state,
        best_epoch=best_epoch,
        best_validation_mse=best_value,
        best_validation_mse_by_target=best_by_target,
        history=pd.DataFrame(rows),
        training_seconds=time.perf_counter() - started,
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    windows: WindowSet,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    for (batch_x,) in _evaluation_loader(
        windows, batch_size=batch_size, with_targets=False
    ):
        outputs.append(
            model(batch_x.to(device, non_blocking=True)).cpu().numpy()
        )
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def predict_with_optional_fusion_weights(
    model: nn.Module,
    windows: WindowSet,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predict once and retain Fixed/Gate weights when the model exposes them."""
    model.eval()
    outputs: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    has_components = callable(getattr(model, "forward_components", None))
    for (batch_x,) in _evaluation_loader(
        windows, batch_size=batch_size, with_targets=False
    ):
        batch_x = batch_x.to(device, non_blocking=True)
        if has_components:
            output, _, _, weight = model.forward_components(batch_x)
            weights.append(weight.cpu().numpy())
        else:
            output = model(batch_x)
        outputs.append(output.cpu().numpy())
    prediction = np.concatenate(outputs, axis=0)
    fusion_weights = (
        np.concatenate(weights, axis=0) if weights else None
    )
    return prediction, fusion_weights
