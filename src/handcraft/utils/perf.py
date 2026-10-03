"""Latency and throughput measurement.

masterplan §16.9: measure, never invent. These are the numbers that go in the README.

End-to-end latency is decomposed rather than measured as one blob, because a bad
aggregate tells you nothing about which stage to fix:

    capture age -> inference -> features -> recognition -> action -> send
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Stopwatch:
    """Named stage timers for one pipeline tick."""

    stages: dict[str, float] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter)

    def mark(self, name: str) -> float:
        t = time.perf_counter()
        self.stages[name] = (t - self._t0) * 1000.0
        self._t0 = t
        return self.stages[name]

    def add(self, name: str, ms: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + ms

    @property
    def total_ms(self) -> float:
        return sum(self.stages.values())


class Stats:
    """Rolling distribution. Keeps a bounded window so memory cannot grow."""

    __slots__ = ("_values", "_maxlen", "_lock")

    def __init__(self, maxlen: int = 4096) -> None:
        self._values: deque[float] = deque(maxlen=maxlen)
        self._maxlen = maxlen
        self._lock = threading.Lock()

    def add(self, value: float) -> None:
        with self._lock:
            self._values.append(float(value))

    def extend(self, values) -> None:
        with self._lock:
            for v in values:
                self._values.append(float(v))

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    def __len__(self) -> int:
        return len(self._values)

    @property
    def values(self) -> list[float]:
        with self._lock:
            return list(self._values)

    def quantile(self, q: float) -> float:
        vals = self.values
        if not vals:
            return 0.0
        return float(np.percentile(vals, q))

    def summary(self) -> dict[str, float]:
        vals = self.values
        if not vals:
            return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "n": len(vals),
            "mean": statistics.fmean(vals),
            "p50": self.quantile(50),
            "p95": self.quantile(95),
            "p99": self.quantile(99),
            "max": max(vals),
        }


class Metrics:
    """All pipeline counters in one object, safe to read from the overlay thread."""

    STAGES = ("capture_age", "inference", "features", "recognition", "action", "send")

    def __init__(self, window: int = 4096) -> None:
        self.latency = {name: Stats(window) for name in self.STAGES}
        self.total = Stats(window)
        self.capture_fps = Stats(window // 8 or 64)
        self.track_fps = Stats(window // 8 or 64)
        self.counters: dict[str, int] = {}
        self._lock = threading.Lock()
        self._last_capture_t: float = 0.0
        self._last_track_t: float = 0.0
        self._last_tick_t: float = 0.0

    def record_tick(self, sw: Stopwatch, capture_t: float | None = None) -> None:
        for name, ms in sw.stages.items():
            if name in self.latency:
                self.latency[name].add(ms)
        self.total.add(sw.total_ms)

        t = time.perf_counter()
        if capture_t is not None and self._last_capture_t:
            self.capture_fps.add(1.0 / max(t - self._last_capture_t, 1e-6))
        self._last_capture_t = t
        if self._last_track_t:
            self.track_fps.add(1.0 / max(t - self._last_track_t, 1e-6))
        self._last_track_t = t
        self._last_tick_t = t

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def reset(self) -> None:
        for s in self.latency.values():
            s.clear()
        self.total.clear()
        self.capture_fps.clear()
        self.track_fps.clear()
        with self._lock:
            self.counters.clear()

    def report(self) -> dict[str, Any]:
        return {
            "latency_ms": {name: s.summary() for name, s in self.latency.items()},
            "end_to_end_ms": self.total.summary(),
            "capture_fps": self.capture_fps.summary(),
            "track_fps": self.track_fps.summary(),
            "counters": dict(self.counters),
        }

    def render(self, width: int = 44) -> str:
        """Compact multi-line summary for the overlay and for logs."""
        e2e = self.total.summary()
        lines = [
            f"capture {self.capture_fps.quantile(50):5.1f} fps   "
            f"track {self.track_fps.quantile(50):5.1f} fps",
            f"latency p50 {e2e['p50']:6.1f} ms   p95 {e2e['p95']:6.1f} ms   "
            f"n {int(e2e['n'])}",
        ]
        for name in self.STAGES:
            s = self.latency[name].summary()
            if s["n"]:
                lines.append(f"  {name:<12} {s['p50']:6.1f} / {s['p95']:6.1f} ms")
        if self.counters:
            top = sorted(self.counters.items(), key=lambda kv: -kv[1])[:6]
            lines.append("  " + "  ".join(f"{k}={v}" for k, v in top))
        return "\n".join(lines)


def process_metrics() -> dict[str, float]:
    """CPU and RSS. Imported lazily so the module works without psutil."""
    try:
        import psutil
    except ImportError:
        return {}
    p = psutil.Process()
    with p.oneshot():
        return {
            "cpu_percent": p.cpu_percent(interval=None),
            "rss_mb": p.memory_info().rss / 1e6,
            "threads": p.num_threads(),
        }
