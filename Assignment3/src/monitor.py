"""
Module 7 — Runtime Monitoring
Tracks per-module latency, FPS, CPU and memory usage.

Usage
-----
    mon = RuntimeMonitor()
    with mon.measure("detection"):
        detections = detector.detect(frame)
    with mon.measure("alignment"):
        crops = aligner.align_all(frame, detections)

    stats = mon.stats()          # dict with means, p95s, fps
    mon.print_summary()          # human-readable table
    mon.save(path)               # JSON export for report
"""
from __future__ import annotations

import json
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil


class RuntimeMonitor:
    """
    Accumulates per-module timing + system resource usage.

    Parameters
    ----------
    window : int
        Rolling window size for FPS and latency smoothing.
    """

    def __init__(self, window: int = 60):
        self._window = window
        self._modules: dict[str, deque[float]] = {}   # module → deque of ms values
        self._frame_times: deque[float] = deque(maxlen=window)
        self._proc = psutil.Process()
        self._t_frame_start: float | None = None

    # ------------------------------------------------------------------
    # Context manager for per-module timing

    @contextmanager
    def measure(self, module: str):
        """Time a code block and record under module name."""
        t0 = time.perf_counter()
        yield
        ms = (time.perf_counter() - t0) * 1000
        if module not in self._modules:
            self._modules[module] = deque(maxlen=self._window)
        self._modules[module].append(ms)

    # ------------------------------------------------------------------
    # Frame-level timing

    def frame_start(self) -> None:
        self._t_frame_start = time.perf_counter()

    def frame_end(self) -> None:
        if self._t_frame_start is not None:
            self._frame_times.append(time.perf_counter() - self._t_frame_start)

    # ------------------------------------------------------------------
    # Stats

    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        return 1.0 / (sum(self._frame_times) / len(self._frame_times))

    def latency_ms(self) -> float:
        """End-to-end frame latency = sum of all module means."""
        return sum(
            np.mean(v) for v in self._modules.values() if v
        )

    def cpu_percent(self) -> float:
        return self._proc.cpu_percent(interval=None)

    def memory_mb(self) -> float:
        return self._proc.memory_info().rss / 1024 / 1024

    def stats(self) -> dict:
        out: dict = {
            "fps": round(self.fps(), 1),
            "latency_ms": round(self.latency_ms(), 1),
            "cpu_percent": round(self.cpu_percent(), 1),
            "memory_mb": round(self.memory_mb(), 1),
            "modules": {},
        }
        for name, vals in self._modules.items():
            if not vals:
                continue
            arr = np.array(vals)
            out["modules"][name] = {
                "mean_ms":  round(float(arr.mean()), 1),
                "p50_ms":   round(float(np.percentile(arr, 50)), 1),
                "p95_ms":   round(float(np.percentile(arr, 95)), 1),
                "max_ms":   round(float(arr.max()), 1),
                "n_frames": len(vals),
            }
        return out

    def print_summary(self) -> None:
        s = self.stats()
        print("\n--- Runtime Monitor ---")
        print(f"  FPS:      {s['fps']:.1f}")
        print(f"  Latency:  {s['latency_ms']:.1f} ms  (sum of modules)")
        print(f"  CPU:      {s['cpu_percent']:.1f} %")
        print(f"  Memory:   {s['memory_mb']:.1f} MB")
        print(f"  {'Module':<14} {'mean':>7} {'p50':>7} {'p95':>7} {'max':>7}")
        print(f"  {'-'*46}")
        for name, m in s["modules"].items():
            print(f"  {name:<14} {m['mean_ms']:>6.1f}ms {m['p50_ms']:>6.1f}ms "
                  f"{m['p95_ms']:>6.1f}ms {m['max_ms']:>6.1f}ms")
        print("-----------------------\n")

    def save(self, path: str | Path) -> None:
        """Save stats to JSON (for report)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.stats(), indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Overlay line for the live window

    def overlay_lines(self) -> list[str]:
        """Short lines to draw on the OpenCV frame."""
        s = self.stats()
        lines = [
            f"FPS: {s['fps']:.1f}  Latency: {s['latency_ms']:.0f}ms",
            f"CPU: {s['cpu_percent']:.0f}%  RAM: {s['memory_mb']:.0f}MB",
        ]
        for name, m in s["modules"].items():
            lines.append(f"  {name}: {m['mean_ms']:.1f}ms")
        return lines
