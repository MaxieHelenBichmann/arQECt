"""Analysis."""

from typing import Protocol

class MetricExtractor(Protocol):
    def analyze(self) -> dict[str, object]:
        ...
