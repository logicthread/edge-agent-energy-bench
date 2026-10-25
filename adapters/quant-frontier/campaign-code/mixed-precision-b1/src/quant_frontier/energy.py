"""NVML cumulative counters; absent counters never become zero-joule results."""

from __future__ import annotations

import os
import threading
import time


class NullEnergyProbe:
    def __init__(self, reason):
        self.info = {"source": None, "domain": "gpu_device", "available": False, "reason": reason}

    def read_joules(self):
        return None

    def other_pids(self):
        return []

    def memory_bytes(self):
        return None

    def temperature(self):
        return None

    def close(self):
        pass


class NvmlEnergyProbe:
    def __init__(self, uuid):
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.info = {
            "source": "nvmlDeviceGetTotalEnergyConsumption",
            "domain": "gpu_device",
            "unit": "J",
            "counter_unit": "mJ",
            "available": True,
            "uuid": uuid,
            "validated_against_external_meter": False,
        }
        try:
            self.read_joules()
        except pynvml.NVMLError as exc:
            self.info.update(available=False, reason=str(exc))

    def read_joules(self):
        if not self.info["available"]:
            return None
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0

    def other_pids(self):
        try:
            return sorted(
                p.pid
                for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                if p.pid != os.getpid()
            )
        except self.nv.NVMLError as exc:
            self.info["process_isolation_check"] = str(exc)
            return None

    def memory_bytes(self):
        try:
            values = [
                p.usedGpuMemory
                for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                if p.pid == os.getpid() and p.usedGpuMemory is not None and p.usedGpuMemory < 2**63
            ]
            return max(values, default=0)
        except self.nv.NVMLError:
            return None

    def temperature(self):
        try:
            return self.nv.nvmlDeviceGetTemperature(self.handle, self.nv.NVML_TEMPERATURE_GPU)
        except self.nv.NVMLError:
            return None

    def close(self):
        self.nv.nvmlShutdown()


def make_probe(uuid):
    try:
        return NvmlEnergyProbe(uuid)
    except (ImportError, RuntimeError, OSError) as exc:
        return NullEnergyProbe(str(exc))
    except Exception as exc:
        # NVML's typed errors are optional imports; expose the exact failure.
        return NullEnergyProbe(f"{type(exc).__name__}: {exc}")


class MemoryMonitor:
    """NVML sampled peak complements the framework allocator's exact peak."""

    def __init__(self, probe, interval=0.05):
        self.probe = probe
        self.interval = interval
        self.peak = None
        self.observed_other_pids = set()
        self.isolation_known = True
        self.phase = "initialization"
        self.phase_peaks = {}
        self.samples = []
        self._phase_lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stopped.is_set():
            with self._phase_lock:
                phase = self.phase
            epoch = time.time()
            sample = self.probe.memory_bytes()
            other_pids = self.probe.other_pids()
            if other_pids is None:
                self.isolation_known = False
            else:
                self.observed_other_pids.update(other_pids)
            if sample is not None:
                self.peak = max(sample, self.peak or 0)
                self.phase_peaks[phase] = max(sample, self.phase_peaks.get(phase, 0))
            self.samples.append(
                {
                    "epoch": epoch,
                    "finished_epoch": time.time(),
                    "phase": phase,
                    "memory_bytes": sample,
                    "other_pids": other_pids,
                }
            )
            self.stopped.wait(self.interval)

    def set_phase(self, name):
        with self._phase_lock:
            self.phase = name

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=2)
        return self.peak


def idle_power(probe, seconds, deadline):
    deadline.check()
    start = probe.read_joules()
    t0 = time.perf_counter()
    time.sleep(min(seconds, deadline.remaining))
    elapsed = time.perf_counter() - t0
    end = probe.read_joules()
    deadline.check()
    if start is None or end is None or end < start or elapsed <= 0:
        return None
    return (end - start) / elapsed
