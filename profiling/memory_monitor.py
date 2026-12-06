"""Sample process resident memory during inference."""

import threading
from time import perf_counter_ns

import psutil


class MemoryMonitor:
    """Background RSS sampler for the current process."""

    def __init__(self, interval_ms: int = 10):
        if type(interval_ms) is not int or interval_ms <= 0:
            raise ValueError(
                "Sampling interval must be a positive integer."
            )

        self.interval_ms = interval_ms
        self.process = psutil.Process()
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start_ns = None
        self._error = None

    def _sample(self):
        rss = self.process.memory_info().rss

        self.samples.append(
            {
                "elapsed_ms": (
                    perf_counter_ns() - self._start_ns
                ) / 1_000_000,
                "rss_bytes": rss,
            }
        )

    def _run(self):
        try:
            while not self._stop.wait(
                self.interval_ms / 1000
            ):
                self._sample()
        except Exception as exc:
            self._error = str(exc)

    def start(self):
        if self._thread is not None:
            raise RuntimeError(
                "Memory monitor already started."
            )

        self.samples = []
        self._error = None
        self._stop.clear()
        self._start_ns = perf_counter_ns()

        self._sample()

        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self._thread.start()
        return self

    def stop(self):
        if self._thread is None:
            raise RuntimeError(
                "Memory monitor has not started."
            )

        self._stop.set()
        self._thread.join()
        self._thread = None

        self._sample()

        if self._error is not None:
            raise RuntimeError(
                f"Memory sampling failed: {self._error}"
            )

        return self.summary()

    def summary(self):
        if not self.samples:
            raise RuntimeError(
                "No memory samples available."
            )

        values = [
            sample["rss_bytes"]
            for sample in self.samples
        ]

        initial = values[0]
        final = values[-1]
        peak = max(values)

        return {
            "measurement_method": "sampled_process_rss",
            "sampling_interval_ms": self.interval_ms,
            "sample_count": len(values),
            "initial_rss_bytes": initial,
            "final_rss_bytes": final,
            "sampled_peak_rss_bytes": peak,
            "sampled_peak_rss_mib": peak / (1024 ** 2),
            "sampled_peak_delta_bytes": peak - initial,
            "final_delta_bytes": final - initial,
            "samples": list(self.samples),
        }

    def __enter__(self):
        return self.start()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.stop()
        return False
