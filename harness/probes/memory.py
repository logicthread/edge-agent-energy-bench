"""Peak resident memory of a process, sampled with `ps` (works on macOS and Linux).
Informational only for now: with mmap'd GGUFs RSS is not the D-033 footprint metric."""
from __future__ import annotations

import subprocess
import threading
import time


class RssSampler:
    def __init__(self, pid: int, interval: float = 0.5):
        self.pid, self.interval = pid, interval
        self.peak_kb = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True)
                v = int(out.stdout.strip() or 0)
                self.peak_kb = max(self.peak_kb, v)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def start(self):
        self._t.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._t.join(timeout=2)
        return round(self.peak_kb / 1024 / 1024, 3)  # GiB
