from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Interval:
    start: int
    end: int

    @classmethod
    def from_value(cls, value):
        return cls(*value)

    def to_dict(self):
        return {"start": self.start, "end": self.end}

@dataclass(frozen=True)
class DevelopmentFold:
    name: str
    train: Interval
    validation: Interval

    @classmethod
    def from_dict(cls, data):
        return cls(data["name"], Interval.from_value(data["train"]), Interval.from_value(data["validation_targets"]))

def final_intervals(config):
    data = config["final_protocol"]
    return tuple(Interval.from_value(data[k]) for k in ("train","validation_targets","test_targets"))

def data_file_path(config):
    return ROOT / config["data_file"]

