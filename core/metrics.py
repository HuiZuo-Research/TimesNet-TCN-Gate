from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import CHANNELS, ChannelScaler, ConditionData, WindowSet


def reference_standard_deviation(
    condition: ConditionData,
    start: int,
    end: int,
) -> np.ndarray:
    values = condition.values[start:end].astype(np.float64, copy=False)
    result = values.std(axis=0, ddof=0)
    if np.any(result <= 1.0e-12) or not np.all(np.isfinite(result)):
        raise ValueError("Invalid fixed evaluation NRMSE denominator")
    return result


def regression_metrics(
    true: np.ndarray,
    prediction: np.ndarray,
    *,
    reference_std: float,
) -> dict[str, float]:
    true_values = np.asarray(true, dtype=np.float64).reshape(-1)
    predicted_values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    error = predicted_values - true_values
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    denominator = float(
        np.sum((true_values - true_values.mean()) ** 2)
    )
    r2 = (
        float("nan")
        if denominator <= 1.0e-12
        else float(1.0 - np.sum(error**2) / denominator)
    )
    true_centered = true_values - true_values.mean()
    prediction_centered = predicted_values - predicted_values.mean()
    correlation_denominator = float(
        np.sqrt(
            np.sum(true_centered**2)
            * np.sum(prediction_centered**2)
        )
    )
    correlation = (
        float("nan")
        if correlation_denominator <= 1.0e-12
        else float(
            np.sum(true_centered * prediction_centered)
            / correlation_denominator
        )
    )
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "nrmse": float(rmse / reference_std),
        "r2": r2,
        "correlation": correlation,
    }


def build_metric_table(
    *,
    windows: WindowSet,
    prediction_scaled: np.ndarray,
    scaler: ChannelScaler,
    reference_std: np.ndarray,
    lead_ranges: list[dict[str, Any]],
) -> pd.DataFrame:
    if prediction_scaled.shape != windows.y.shape:
        raise ValueError(
            f"Prediction {prediction_scaled.shape} != truth {windows.y.shape}"
        )
    true = scaler.inverse_transform(windows.y)
    prediction = scaler.inverse_transform(prediction_scaled)
    last_observation = scaler.inverse_transform(
        windows.x[:, -1, :]
    )
    persistence = np.repeat(
        last_observation[:, None, :],
        windows.y.shape[1],
        axis=1,
    )
    rows: list[dict[str, Any]] = []
    for channel_index, target in enumerate(CHANNELS):
        for lead_range in lead_ranges:
            start = int(lead_range["start"]) - 1
            stop = int(lead_range["end"])
            model_metrics = regression_metrics(
                true[:, start:stop, channel_index],
                prediction[:, start:stop, channel_index],
                reference_std=float(reference_std[channel_index]),
            )
            persistence_metrics = regression_metrics(
                true[:, start:stop, channel_index],
                persistence[:, start:stop, channel_index],
                reference_std=float(reference_std[channel_index]),
            )
            persistence_rmse = persistence_metrics["rmse"]
            skill = (
                float("nan")
                if persistence_rmse <= 1.0e-12
                else float(
                    100.0
                    * (1.0 - model_metrics["rmse"] / persistence_rmse)
                )
            )
            rows.append(
                {
                    "target": target,
                    "lead_range": str(lead_range["name"]),
                    "lead_start": start + 1,
                    "lead_end": stop,
                    **model_metrics,
                    "reference_std": float(reference_std[channel_index]),
                    "persistence_rmse": persistence_rmse,
                    "persistence_mae": persistence_metrics["mae"],
                    "persistence_nrmse": persistence_metrics["nrmse"],
                    "persistence_r2": persistence_metrics["r2"],
                    "rmse_skill_vs_persistence_pct": skill,
                    "n_forecast_origins": len(windows),
                    "forecast_instances": int(
                        len(windows) * (stop - start)
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_summary(metric_table: pd.DataFrame) -> dict[str, float]:
    full = metric_table[metric_table["lead_range"] == "1:80"].set_index(
        "target"
    )
    if set(full.index) != set(CHANNELS):
        raise ValueError("Full-range Pitch/Heave metrics are missing")
    pitch_nrmse = float(full.loc["pitch", "nrmse"])
    heave_nrmse = float(full.loc["heave", "nrmse"])
    return {
        "pitch_mse": float(full.loc["pitch", "mse"]),
        "heave_mse": float(full.loc["heave", "mse"]),
        "pitch_nrmse": pitch_nrmse,
        "heave_nrmse": heave_nrmse,
        "macro_nrmse": float((pitch_nrmse + heave_nrmse) / 2.0),
        "pitch_rmse": float(full.loc["pitch", "rmse"]),
        "heave_rmse": float(full.loc["heave", "rmse"]),
        "pitch_mae": float(full.loc["pitch", "mae"]),
        "heave_mae": float(full.loc["heave", "mae"]),
        "pitch_r2": float(full.loc["pitch", "r2"]),
        "heave_r2": float(full.loc["heave", "r2"]),
        "pitch_correlation": float(full.loc["pitch", "correlation"]),
        "heave_correlation": float(full.loc["heave", "correlation"]),
        "pitch_skill_pct": float(
            full.loc["pitch", "rmse_skill_vs_persistence_pct"]
        ),
        "heave_skill_pct": float(
            full.loc["heave", "rmse_skill_vs_persistence_pct"]
        ),
    }


def predictions_long_table(
    *,
    windows: WindowSet,
    prediction_scaled: np.ndarray,
    scaler: ChannelScaler,
    condition: ConditionData,
) -> pd.DataFrame:
    true = scaler.inverse_transform(windows.y)
    prediction = scaler.inverse_transform(prediction_scaled)
    persistence = np.repeat(
        scaler.inverse_transform(windows.x[:, -1, :])[:, None, :],
        windows.y.shape[1],
        axis=1,
    )
    n_windows, horizon, channels = true.shape
    indices = np.repeat(
        windows.target_indices[:, :, None], channels, axis=2
    ).reshape(-1)
    return pd.DataFrame(
        {
            "condition": np.repeat(
                windows.condition_ids, horizon * channels
            ),
            "window_id": np.repeat(
                np.arange(n_windows), horizon * channels
            ),
            "forecast_origin_index": np.repeat(
                windows.origins, horizon * channels
            ),
            "lead": np.tile(
                np.repeat(np.arange(1, horizon + 1), channels),
                n_windows,
            ),
            "target": np.tile(CHANNELS, n_windows * horizon),
            "target_index": indices,
            "target_time_s": condition.time_s[indices],
            "true": true.reshape(-1),
            "prediction": prediction.reshape(-1),
            "persistence": persistence.reshape(-1),
        }
    )
