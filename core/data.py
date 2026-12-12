from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import DevelopmentFold, Interval, data_file_path, final_intervals


CHANNELS = ("pitch", "heave")


@dataclass(frozen=True)
class ConditionData:
    condition: int
    time_s: np.ndarray
    values: np.ndarray
    source_path: Path


@dataclass(frozen=True)
class ChannelScaler:
    mean: np.ndarray
    std: np.ndarray
    fit_conditions: tuple[int, ...]
    fit_interval: Interval | None
    fit_intervals: tuple[tuple[int, Interval], ...]

    @classmethod
    def fit(
        cls,
        conditions: dict[int, ConditionData],
        condition_ids: tuple[int, ...],
        interval: Interval,
    ) -> "ChannelScaler":
        return cls.fit_slices(
            conditions,
            tuple((condition, interval) for condition in condition_ids),
        )

    @classmethod
    def fit_slices(
        cls,
        conditions: dict[int, ConditionData],
        slices: tuple[tuple[int, Interval], ...],
    ) -> "ChannelScaler":
        if not slices:
            raise ValueError("Scaler requires at least one allowed data slice")
        pooled = np.concatenate(
            [
                conditions[condition].values[interval.start : interval.end]
                for condition, interval in slices
            ],
            axis=0,
        ).astype(np.float64, copy=False)
        mean = pooled.mean(axis=0)
        std = pooled.std(axis=0, ddof=0)
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError("Scaler contains non-finite statistics")
        if np.any(std <= 1.0e-12):
            raise ValueError("Cannot scale a near-constant channel")
        return cls(
            mean=mean,
            std=std,
            fit_conditions=tuple(condition for condition, _ in slices),
            fit_interval=(
                slices[0][1]
                if all(interval == slices[0][1] for _, interval in slices)
                else None
            ),
            fit_intervals=tuple(slices),
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict[str, object]:
        return {
            "mean": dict(zip(CHANNELS, self.mean.tolist())),
            "std": dict(zip(CHANNELS, self.std.tolist())),
            "fit_conditions": list(self.fit_conditions),
            "fit_interval": (
                None if self.fit_interval is None else self.fit_interval.to_dict()
            ),
            "fit_intervals": {
                f"C{condition}": interval.to_dict()
                for condition, interval in self.fit_intervals
            },
        }


@dataclass(frozen=True)
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    origins: np.ndarray
    target_indices: np.ndarray
    condition_ids: np.ndarray

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def subset_evenly(self, maximum: int) -> "WindowSet":
        if maximum <= 0 or len(self) <= maximum:
            return self
        selected = np.unique(
            np.linspace(0, len(self) - 1, maximum, dtype=np.int64)
        )
        return WindowSet(
            x=self.x[selected],
            y=self.y[selected],
            origins=self.origins[selected],
            target_indices=self.target_indices[selected],
            condition_ids=self.condition_ids[selected],
        )


@dataclass(frozen=True)
class DataBundle:
    scaler: ChannelScaler
    train: WindowSet
    validation: WindowSet
    evaluation: WindowSet | None
    train_conditions: tuple[int, ...]
    validation_conditions: tuple[int, ...]
    evaluation_condition: int | None
    train_interval: Interval
    validation_interval: Interval
    evaluation_interval: Interval | None
    train_intervals_by_condition: tuple[tuple[int, Interval], ...] = ()
    validation_intervals_by_condition: tuple[tuple[int, Interval], ...] = ()
    target_budget_observations: int | None = None

    def protocol_record(self) -> dict[str, object]:
        return {
            "train_conditions": list(self.train_conditions),
            "validation_conditions": list(self.validation_conditions),
            "evaluation_condition": self.evaluation_condition,
            "train_interval": self.train_interval.to_dict(),
            "validation_interval": self.validation_interval.to_dict(),
            "evaluation_interval": (
                None
                if self.evaluation_interval is None
                else self.evaluation_interval.to_dict()
            ),
            "scaler": self.scaler.to_dict(),
            "train_intervals_by_condition": {
                f"C{condition}": interval.to_dict()
                for condition, interval in self.train_intervals_by_condition
            },
            "validation_intervals_by_condition": {
                f"C{condition}": interval.to_dict()
                for condition, interval in self.validation_intervals_by_condition
            },
            "target_budget_observations": self.target_budget_observations,
            "window_counts": {
                "train": len(self.train),
                "validation": len(self.validation),
                "evaluation": (
                    0 if self.evaluation is None else len(self.evaluation)
                ),
            },
        }


def load_conditions(config: dict[str, object]) -> dict[int, ConditionData]:
    source = data_file_path(config)
    if not source.is_file():
        raise FileNotFoundError(f"Data file not found: {source}")
    frame = pd.read_excel(source, sheet_name=str(config["sheet_name"]))
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    columns = dict(config["columns"])
    required = [columns["time"], columns["pitch"], columns["heave"]]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(
            f"Missing data columns {missing}; available={list(frame.columns)}"
        )

    condition_ids = tuple(int(value) for value in config["conditions"])
    samples = int(config["samples_per_condition"])
    expected_rows = samples * len(condition_ids)
    if len(frame) < expected_rows:
        raise ValueError(f"Expected at least {expected_rows} rows, found {len(frame)}")

    result: dict[int, ConditionData] = {}
    expected_dt = float(config["sampling_interval_seconds"])
    for position, condition in enumerate(condition_ids):
        start = position * samples
        stop = start + samples
        section = frame.iloc[start:stop]
        time_s = pd.to_numeric(
            section[columns["time"]], errors="raise"
        ).to_numpy(dtype=np.float64)
        values = np.column_stack(
            [
                pd.to_numeric(
                    section[columns["pitch"]], errors="raise"
                ).to_numpy(dtype=np.float64),
                pd.to_numeric(
                    section[columns["heave"]], errors="raise"
                ).to_numpy(dtype=np.float64),
            ]
        )
        if values.shape != (samples, 2):
            raise RuntimeError(f"C{condition}: unexpected shape {values.shape}")
        if not np.all(np.isfinite(time_s)) or not np.all(np.isfinite(values)):
            raise ValueError(f"C{condition}: non-finite values")
        differences = np.diff(time_s)
        if np.any(differences <= 0):
            raise ValueError(f"C{condition}: time must be strictly increasing")
        if not np.allclose(differences, expected_dt, rtol=1e-5, atol=1e-8):
            error = float(np.max(np.abs(differences - expected_dt)))
            raise ValueError(
                f"C{condition}: sampling interval mismatch, max error={error:.6g}"
            )
        result[condition] = ConditionData(
            condition=condition,
            time_s=time_s,
            values=values,
            source_path=source,
        )
    return result


def make_windows(
    condition: ConditionData,
    scaler: ChannelScaler,
    *,
    context_length: int,
    prediction_length: int,
    target_interval: Interval,
) -> WindowSet:
    scaled = scaler.transform(condition.values).astype(np.float32)
    first_start = max(0, target_interval.start - context_length)
    last_start = target_interval.end - context_length - prediction_length
    if last_start < first_start:
        raise ValueError(
            f"C{condition.condition}: no windows for {target_interval.to_dict()}"
        )
    starts = np.arange(first_start, last_start + 1, dtype=np.int64)
    x = np.stack(
        [scaled[start : start + context_length] for start in starts]
    ).astype(np.float32, copy=False)
    y = np.stack(
        [
            scaled[
                start + context_length :
                start + context_length + prediction_length
            ]
            for start in starts
        ]
    ).astype(np.float32, copy=False)
    origins = starts + context_length
    target_indices = origins[:, None] + np.arange(
        prediction_length, dtype=np.int64
    )[None, :]
    if np.any(target_indices[:, 0] < target_interval.start):
        raise AssertionError("A target begins before its declared interval")
    if np.any(target_indices[:, -1] >= target_interval.end):
        raise AssertionError("A target crosses its declared interval")
    if np.any(origins <= starts):
        raise AssertionError("Forecast origins must be after all input samples")
    return WindowSet(
        x=x,
        y=y,
        origins=origins,
        target_indices=target_indices,
        condition_ids=np.full(len(starts), condition.condition, dtype=np.int16),
    )


def concatenate(parts: Iterable[WindowSet]) -> WindowSet:
    values = list(parts)
    if not values:
        raise ValueError("Cannot concatenate an empty window collection")
    return WindowSet(
        x=np.concatenate([item.x for item in values], axis=0),
        y=np.concatenate([item.y for item in values], axis=0),
        origins=np.concatenate([item.origins for item in values], axis=0),
        target_indices=np.concatenate(
            [item.target_indices for item in values], axis=0
        ),
        condition_ids=np.concatenate(
            [item.condition_ids for item in values], axis=0
        ),
    )


def build_e1_fold_bundle(
    conditions: dict[int, ConditionData],
    config: dict[str, object],
    fold: DevelopmentFold,
) -> DataBundle:
    scaler = ChannelScaler.fit(conditions, (4,), fold.train)
    context = int(config["context_length"])
    horizon = int(config["prediction_length"])
    train = make_windows(
        conditions[4],
        scaler,
        context_length=context,
        prediction_length=horizon,
        target_interval=fold.train,
    )
    validation = make_windows(
        conditions[4],
        scaler,
        context_length=context,
        prediction_length=horizon,
        target_interval=fold.validation,
    )
    return DataBundle(
        scaler=scaler,
        train=train,
        validation=validation,
        evaluation=None,
        train_conditions=(4,),
        validation_conditions=(4,),
        evaluation_condition=None,
        train_interval=fold.train,
        validation_interval=fold.validation,
        evaluation_interval=None,
        train_intervals_by_condition=((4, fold.train),),
        validation_intervals_by_condition=((4, fold.validation),),
    )


def scenario_conditions(scenario: str) -> tuple[int, ...]:
    normalized = scenario.lower()
    if normalized == "local":
        return (4,)
    if normalized == "global":
        return (1, 2, 3, 4)
    if normalized == "cross":
        return (1, 2, 3)
    raise KeyError(f"Unknown scenario: {scenario}")


def build_final_bundle(
    conditions: dict[int, ConditionData],
    config: dict[str, object],
    scenario: str,
) -> DataBundle:
    train_interval, validation_interval, test_interval = final_intervals(config)
    train_conditions = scenario_conditions(scenario)
    scaler = ChannelScaler.fit(conditions, train_conditions, train_interval)
    context = int(config["context_length"])
    horizon = int(config["prediction_length"])
    train = concatenate(
        make_windows(
            conditions[condition],
            scaler,
            context_length=context,
            prediction_length=horizon,
            target_interval=train_interval,
        )
        for condition in train_conditions
    )
    validation = concatenate(
        make_windows(
            conditions[condition],
            scaler,
            context_length=context,
            prediction_length=horizon,
            target_interval=validation_interval,
        )
        for condition in train_conditions
    )
    evaluation = make_windows(
        conditions[4],
        scaler,
        context_length=context,
        prediction_length=horizon,
        target_interval=test_interval,
    )
    bundle = DataBundle(
        scaler=scaler,
        train=train,
        validation=validation,
        evaluation=evaluation,
        train_conditions=train_conditions,
        validation_conditions=train_conditions,
        evaluation_condition=4,
        train_interval=train_interval,
        validation_interval=validation_interval,
        evaluation_interval=test_interval,
        train_intervals_by_condition=tuple(
            (condition, train_interval) for condition in train_conditions
        ),
        validation_intervals_by_condition=tuple(
            (condition, validation_interval) for condition in train_conditions
        ),
    )
    assert_scenario_boundary(scenario, bundle)
    return bundle


def assert_scenario_boundary(scenario: str, bundle: DataBundle) -> None:
    if scenario.lower() == "cross":
        forbidden = 4
        if forbidden in bundle.train_conditions:
            raise AssertionError("Cross training contains C4")
        if forbidden in bundle.validation_conditions:
            raise AssertionError("Cross early stopping contains C4")
        if forbidden in bundle.scaler.fit_conditions:
            raise AssertionError("Cross scaler contains C4")
        observed_train = set(np.unique(bundle.train.condition_ids).tolist())
        observed_validation = set(
            np.unique(bundle.validation.condition_ids).tolist()
        )
        if forbidden in observed_train or forbidden in observed_validation:
            raise AssertionError("Cross windows contain C4 before evaluation")
    if bundle.evaluation is None or bundle.evaluation_condition != 4:
        raise AssertionError("Every final scenario must evaluate C4")
    if set(np.unique(bundle.evaluation.condition_ids).tolist()) != {4}:
        raise AssertionError("Final evaluation windows are not exclusively C4")


def build_target_budget_bundle(
    conditions: dict[int, ConditionData],
    config: dict[str, object],
    target_budget: int,
) -> DataBundle:
    protocol = dict(config["target_budget_protocol"])
    budgets = tuple(int(value) for value in protocol["budgets"])
    if target_budget not in budgets:
        raise ValueError(f"Unknown E4 target budget: {target_budget}")
    source_conditions = tuple(int(value) for value in protocol["source_conditions"])
    target_condition = int(protocol["target_condition"])
    source_train = Interval.from_value(protocol["source_train"])
    source_validation = Interval.from_value(
        protocol["source_validation_targets"]
    )
    test_interval = Interval.from_value(protocol["test_targets"])
    context = int(config["context_length"])
    horizon = int(config["prediction_length"])

    train_slices: list[tuple[int, Interval]] = [
        (condition, source_train) for condition in source_conditions
    ]
    if target_budget > 0:
        target_prefix = Interval(0, target_budget)
        train_slices.append((target_condition, target_prefix))
    scaler = ChannelScaler.fit_slices(conditions, tuple(train_slices))
    train = concatenate(
        make_windows(
            conditions[condition],
            scaler,
            context_length=context,
            prediction_length=horizon,
            target_interval=interval,
        )
        for condition, interval in train_slices
    )
    validation = concatenate(
        make_windows(
            conditions[condition],
            scaler,
            context_length=context,
            prediction_length=horizon,
            target_interval=source_validation,
        )
        for condition in source_conditions
    )
    evaluation = make_windows(
        conditions[target_condition],
        scaler,
        context_length=context,
        prediction_length=horizon,
        target_interval=test_interval,
    )
    bundle = DataBundle(
        scaler=scaler,
        train=train,
        validation=validation,
        evaluation=evaluation,
        train_conditions=tuple(condition for condition, _ in train_slices),
        validation_conditions=source_conditions,
        evaluation_condition=target_condition,
        train_interval=source_train,
        validation_interval=source_validation,
        evaluation_interval=test_interval,
        train_intervals_by_condition=tuple(train_slices),
        validation_intervals_by_condition=tuple(
            (condition, source_validation) for condition in source_conditions
        ),
        target_budget_observations=target_budget,
    )
    assert_target_budget_boundary(bundle, target_condition, target_budget)
    return bundle


def assert_target_budget_boundary(
    bundle: DataBundle,
    target_condition: int,
    target_budget: int,
) -> None:
    if target_condition in bundle.validation_conditions:
        raise AssertionError("E4 early stopping must never use C4")
    target_scaler_slices = [
        interval
        for condition, interval in bundle.scaler.fit_intervals
        if condition == target_condition
    ]
    if target_budget == 0:
        if target_condition in bundle.train_conditions or target_scaler_slices:
            raise AssertionError("E4 B=0 must be identical to Cross fitting")
    else:
        expected = Interval(0, target_budget)
        if target_scaler_slices != [expected]:
            raise AssertionError("E4 scaler used C4 outside the allowed prefix")
        observed = bundle.train.condition_ids == target_condition
        expected_windows = target_budget - (
            bundle.train.x.shape[1] + bundle.train.y.shape[1]
        ) + 1
        if int(observed.sum()) != expected_windows:
            raise AssertionError("Unexpected number of C4 budget windows")
        if np.any(bundle.train.target_indices[observed, -1] >= target_budget):
            raise AssertionError("E4 training targets cross the C4 budget endpoint")
    if bundle.evaluation is None or set(
        np.unique(bundle.evaluation.condition_ids).tolist()
    ) != {target_condition}:
        raise AssertionError("E4 must evaluate only the fixed C4 block")
