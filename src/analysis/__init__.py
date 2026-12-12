"""Analysis."""

from typing import Any, Protocol


class MetricExtractor(Protocol):
    def analyze(self) -> dict[str, Any]: ...
