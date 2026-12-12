# Copyright (c) 2026 Hui Zuo. Licensed under the MIT License (see LICENSE).
#
# InceptionBlockV1, fft_periods and TimesBlock are adapted from the TimesNet
# implementation in Time-Series-Library
# (https://github.com/thuml/Time-Series-Library),
# Copyright (c) 2021 THUML @ Tsinghua University, MIT License.
# See THIRD_PARTY_NOTICES.md for the full license text.

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


HISTORICAL_ALIASES = {"timesnet_tcn": "timesnet_tcn_gate"}


def canonical_model_name(name: str) -> str:
    return HISTORICAL_ALIASES.get(name, name)


def _as_sequence(
    x: torch.Tensor, context_length: int, input_size: int
) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected [B,L,C], received {tuple(x.shape)}")
    if x.shape[1:] != (context_length, input_size):
        raise ValueError(
            f"Expected [B,{context_length},{input_size}], received {tuple(x.shape)}"
        )
    return x


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        for module in (self.conv1.conv, self.conv2.conv):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        output = self.dropout(self.activation(self.conv1(x)))
        output = self.dropout(self.activation(self.conv2(output)))
        return self.activation(output + residual)


class TCNForecaster(nn.Module):
    def __init__(
        self,
        context_length: int,
        horizon: int,
        input_size: int,
        channels: int = 32,
        levels: int = 4,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_length = int(context_length)
        self.horizon = int(horizon)
        self.input_size = int(input_size)
        blocks: list[nn.Module] = []
        width = input_size
        for level in range(levels):
            blocks.append(
                TemporalResidualBlock(
                    width,
                    channels,
                    kernel_size=kernel_size,
                    dilation=2**level,
                    dropout=dropout,
                )
            )
            width = channels
        self.tcn = nn.Sequential(*blocks)
        self.feature_to_signal = nn.Conv1d(channels, input_size, kernel_size=1)
        self.temporal_projection = nn.Linear(context_length, horizon)
        nn.init.normal_(self.feature_to_signal.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.feature_to_signal.bias)
        nn.init.normal_(self.temporal_projection.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.temporal_projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = _as_sequence(x, self.context_length, self.input_size)
        encoded = self.tcn(sequence.transpose(1, 2))
        signal = self.feature_to_signal(encoded)
        return self.temporal_projection(signal).transpose(1, 2)


class FixedSinusoidalPositionEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int) -> None:
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(1, max_length, d_model)
        encoding[0, :, 0::2] = torch.sin(position * div_term)
        odd_width = encoding[0, :, 1::2].shape[-1]
        encoding[0, :, 1::2] = torch.cos(position * div_term[:odd_width])
        self.register_buffer("encoding", encoding, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoding[:, : x.shape[1]].to(dtype=x.dtype, device=x.device)


class ValuePositionEmbedding(nn.Module):
    def __init__(
        self,
        input_size: int,
        d_model: int,
        max_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.value_embedding = nn.Conv1d(
            input_size,
            d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.position = FixedSinusoidalPositionEncoding(d_model, max_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = self.value_embedding(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(values + self.position(values))


# Adapted from Time-Series-Library (THUML, MIT License); see THIRD_PARTY_NOTICES.md.
class InceptionBlockV1(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_kernels: int) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * index + 1,
                    padding=index,
                )
                for index in range(num_kernels)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [kernel(x) for kernel in self.kernels], dim=-1
        ).mean(dim=-1)


def fft_periods(
    x: torch.Tensor, top_k: int
) -> tuple[list[int], torch.Tensor]:
    spectrum = torch.fft.rfft(x, dim=1)
    mean_amplitude = spectrum.abs().mean(dim=0).mean(dim=-1)
    non_dc = mean_amplitude[1:]
    k = min(int(top_k), int(non_dc.numel()))
    if k <= 0:
        raise ValueError("Sequence is too short for FFT period extraction")
    indices = torch.topk(non_dc, k=k).indices + 1
    periods_tensor = torch.div(
        x.shape[1], indices, rounding_mode="floor"
    ).clamp_min(1)
    periods = [
        int(value) for value in periods_tensor.detach().cpu().tolist()
    ]
    weights = spectrum.abs().mean(dim=-1)[:, indices]
    return periods, weights


class TimesBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        top_k: int,
        num_kernels: int,
    ) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.conv = nn.Sequential(
            InceptionBlockV1(d_model, d_ff, num_kernels),
            nn.GELU(),
            InceptionBlockV1(d_ff, d_model, num_kernels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        periods, period_weights = fft_periods(x, self.top_k)
        outputs: list[torch.Tensor] = []
        for period in periods:
            padded_length = math.ceil(length / period) * period
            if padded_length > length:
                padding = torch.zeros(
                    batch,
                    padded_length - length,
                    channels,
                    dtype=x.dtype,
                    device=x.device,
                )
                current = torch.cat([x, padding], dim=1)
            else:
                current = x
            current = current.reshape(
                batch, padded_length // period, period, channels
            )
            current = current.permute(0, 3, 1, 2).contiguous()
            current = self.conv(current)
            current = current.permute(0, 2, 3, 1).reshape(
                batch, padded_length, channels
            )
            outputs.append(current[:, :length])
        stacked = torch.stack(outputs, dim=-1)
        weights = F.softmax(period_weights, dim=1)
        aggregate = torch.sum(
            stacked * weights[:, None, None, :], dim=-1
        )
        return x + aggregate


class TimesNetForecaster(nn.Module):
    def __init__(
        self,
        context_length: int,
        horizon: int,
        input_size: int,
        d_model: int = 16,
        d_ff: int = 32,
        layers: int = 2,
        top_k: int = 5,
        num_kernels: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_length = int(context_length)
        self.horizon = int(horizon)
        self.input_size = int(input_size)
        self.embedding = ValuePositionEmbedding(
            input_size, d_model, context_length, dropout
        )
        self.temporal_extension = nn.Linear(
            context_length, context_length + horizon
        )
        self.blocks = nn.ModuleList(
            [
                TimesBlock(d_model, d_ff, top_k, num_kernels)
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(layers)]
        )
        self.output_projection = nn.Linear(d_model, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = _as_sequence(x, self.context_length, self.input_size)
        mean = sequence.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(
            sequence.var(dim=1, keepdim=True, unbiased=False) + 1.0e-5
        ).detach()
        normalized = (sequence - mean) / stdev
        embedded = self.embedding(normalized)
        full = self.temporal_extension(
            embedded.transpose(1, 2)
        ).transpose(1, 2)
        for block, norm in zip(self.blocks, self.norms):
            full = norm(block(full))
        future = self.output_projection(full[:, -self.horizon :, :])
        return future * stdev + mean


class FixedTimesNetTCN(nn.Module):
    """Parameter-free 0.5/0.5 fusion used as the gate ablation."""

    def __init__(
        self,
        timesnet_branch: TimesNetForecaster,
        tcn_branch: TCNForecaster,
    ) -> None:
        super().__init__()
        self.timesnet_branch = timesnet_branch
        self.tcn_branch = tcn_branch

    def forward_components(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        timesnet_output = self.timesnet_branch(x)
        tcn_output = self.tcn_branch(x)
        weight = torch.full_like(timesnet_output, 0.5)
        fused = weight * timesnet_output + (1.0 - weight) * tcn_output
        return fused, timesnet_output, tcn_output, weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x)[0]


class AdaptiveTimesNetTCN(nn.Module):
    """Sample-, target- and horizon-wise gated fusion."""

    def __init__(
        self,
        *,
        timesnet_branch: TimesNetForecaster,
        tcn_branch: TCNForecaster,
        context_length: int,
        horizon: int,
        input_size: int,
        gate_hidden: int,
        gate_dropout: float,
    ) -> None:
        super().__init__()
        self.context_length = int(context_length)
        self.horizon = int(horizon)
        self.input_size = int(input_size)
        self.timesnet_branch = timesnet_branch
        self.tcn_branch = tcn_branch
        gate_input = 2 * horizon * input_size + 4 * input_size
        self.gate = nn.Sequential(
            nn.Linear(gate_input, gate_hidden),
            nn.ReLU(),
            nn.Dropout(gate_dropout),
            nn.Linear(gate_hidden, horizon * input_size),
        )
        final_layer = self.gate[-1]
        assert isinstance(final_layer, nn.Linear)
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def _history_stats(self, x: torch.Tensor) -> torch.Tensor:
        sequence = _as_sequence(x, self.context_length, self.input_size)
        mean = sequence.mean(dim=1)
        std = sequence.std(dim=1, unbiased=False)
        last = sequence[:, -1, :]
        width = min(8, sequence.shape[1] // 2)
        recent = sequence[:, -width:, :].mean(dim=1)
        previous = sequence[:, -2 * width : -width, :].mean(dim=1)
        return torch.cat([last, mean, std, recent - previous], dim=1)

    def forward_components(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        timesnet_output = self.timesnet_branch(x)
        tcn_output = self.tcn_branch(x)
        gate_input = torch.cat(
            [
                timesnet_output.flatten(1),
                tcn_output.flatten(1),
                self._history_stats(x),
            ],
            dim=1,
        )
        weight = torch.sigmoid(self.gate(gate_input)).reshape(
            -1, self.horizon, self.input_size
        )
        fused = weight * timesnet_output + (1.0 - weight) * tcn_output
        return fused, timesnet_output, tcn_output, weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x)[0]


def _hybrid_branches(
    context_length: int,
    horizon: int,
    parameters: dict[str, Any],
) -> tuple[TimesNetForecaster, TCNForecaster]:
    timesnet = TimesNetForecaster(
        context_length,
        horizon,
        2,
        d_model=int(parameters.pop("d_model")),
        d_ff=int(parameters.pop("d_ff")),
        layers=int(parameters.pop("layers")),
        top_k=int(parameters.pop("top_k")),
        num_kernels=int(parameters.pop("num_kernels")),
        dropout=float(parameters.pop("timesnet_dropout")),
    )
    tcn = TCNForecaster(
        context_length,
        horizon,
        2,
        channels=int(parameters.pop("tcn_channels")),
        levels=int(parameters.pop("tcn_levels")),
        kernel_size=int(parameters.pop("tcn_kernel_size")),
        dropout=float(parameters.pop("tcn_dropout")),
    )
    return timesnet, tcn


def build_model(
    model_name: str,
    *,
    context_length: int,
    horizon: int,
    model_parameters: dict[str, Any],
) -> nn.Module:
    name = canonical_model_name(model_name)
    parameters = dict(model_parameters)
    for key in (
        "learning_rate",
        "weight_decay",
        "timesnet_learning_rate",
        "tcn_learning_rate",
        "gate_learning_rate",
    ):
        parameters.pop(key, None)
    if name == "tcn":
        return TCNForecaster(
            context_length, horizon, 2, **parameters
        )
    if name == "timesnet":
        return TimesNetForecaster(
            context_length, horizon, 2, **parameters
        )
    if name in {"timesnet_tcn_fixed", "timesnet_tcn_gate"}:
        timesnet, tcn = _hybrid_branches(
            context_length, horizon, parameters
        )
        if name == "timesnet_tcn_fixed":
            if parameters:
                raise ValueError(f"Unused fixed-fusion parameters: {sorted(parameters)}")
            return FixedTimesNetTCN(timesnet, tcn)
        gate_hidden = int(parameters.pop("gate_hidden"))
        gate_dropout = float(parameters.pop("gate_dropout"))
        if parameters:
            raise ValueError(f"Unused gated-fusion parameters: {sorted(parameters)}")
        return AdaptiveTimesNetTCN(
            timesnet_branch=timesnet,
            tcn_branch=tcn,
            context_length=context_length,
            horizon=horizon,
            input_size=2,
            gate_hidden=gate_hidden,
            gate_dropout=gate_dropout,
        )
    raise KeyError(f"Unknown model: {model_name}")


def optimizer_group_lrs(
    model_name: str,
    parameters: dict[str, Any],
) -> dict[str, float] | None:
    name = canonical_model_name(model_name)
    if name not in {"timesnet_tcn_fixed", "timesnet_tcn_gate"}:
        return None
    result = {
        "timesnet_branch": float(parameters["timesnet_learning_rate"]),
        "tcn_branch": float(parameters["tcn_learning_rate"]),
    }
    if name == "timesnet_tcn_gate":
        result["gate"] = float(parameters["gate_learning_rate"])
    return result


def parameter_count(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return int(total), int(trainable)
