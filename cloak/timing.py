import statistics
import time
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager


class StageTimer:
    """Rolling per-stage durations and frame rate over the last `window` samples."""

    def __init__(self, window: int = 60) -> None:
        self._window = window
        self._stages: dict[str, deque[float]] = {}
        self._frame_times: deque[float] = deque(maxlen=window)

    @contextmanager
    def stage(self, name: str) -> Generator[None]:
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000
        self._stages.setdefault(name, deque(maxlen=self._window)).append(elapsed_ms)

    def frame_done(self) -> None:
        self._frame_times.append(time.perf_counter())

    def medians_ms(self) -> dict[str, float]:
        return {name: statistics.median(samples) for name, samples in self._stages.items()}

    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        return (len(self._frame_times) - 1) / (self._frame_times[-1] - self._frame_times[0])
