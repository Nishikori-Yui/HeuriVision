from importlib.metadata import entry_points
from typing import Any, Protocol


class Benchmark(Protocol):
    description: str
    metrics: set[str]

    def samples(
        self, dataset: dict, split: str, seed: int
    ) -> tuple[list[Any], Any]: ...
    def score(self, predictions: list, labels: Any) -> dict[str, float]: ...
    def baseline(self) -> str: ...


class Synthetic:
    description = "Input is an integer. Return an integer. Score is the fraction of matching outputs."
    metrics = {"score"}

    def samples(self, dataset, split, seed):
        size = dataset.get("size", 8)
        if type(size) is not int or not 1 <= size <= 1000:
            raise ValueError("Synthetic size must be 1..1000")
        offsets = {"dev": 0, "selection": 10000, "test": 20000}
        if split not in offsets:
            raise ValueError("Unknown benchmark split")
        start = seed + offsets[split]
        values = list(range(start, start + size))
        return values, values.copy()

    def score(self, predictions, labels):
        if any(type(v) is not int for v in predictions):
            raise ValueError("Expected integers")
        return {
            "score": sum(a == b for a, b in zip(predictions, labels, strict=True))
            / len(labels)
        }

    def baseline(self):
        return "def predict(x): return 0"


def registry():
    return {
        **{p.name: p.load() for p in entry_points(group="heurivision.benchmarks")},
        "synthetic": Synthetic,
    }
