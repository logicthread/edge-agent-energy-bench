"""NVIDIA energy/thermal probe for the RTX side of Phase 1 (D-088); stdlib only (ctypes -> libnvidia-ml).

The M4 runs wrap each run in `calib run` (IOReport + SMC PSTR). On Linux + NVIDIA this module plays the same
role: `run` samples NVML for an idle baseline, then runs the command and keeps sampling until it exits, writing
one JSON line per sample. Energy comes from the board's cumulative energy counter
(nvmlDeviceGetTotalEnergyConsumption, mJ; Volta and newer), not from integrating power readings. CPU package
energy is added from RAPL (powercap) when it is readable; otherwise it is recorded as unavailable.

Boundary: GPU board energy (+ CPU package if RAPL is readable). DRAM/rest-of-system is not measured. This is not
the M4 boundary (SoC + DRAM via PSTR), so cross-device energy is compared only as labelled (D-088).

usage: python3 -m harness.phase1.nvprobe run --out trace.jsonl [--idle 20] [--interval 0.1] -- "<shell command>"
       python3 -m harness.phase1.nvprobe selftest
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import subprocess
import sys
import time

GPU_INDEX = int(os.environ.get("PHASE1_GPU", "0"))
# clocks event reasons that mean the GPU is being held back (power cap, HW slowdown, SW/HW thermal, power brake)
THROTTLE_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80


class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class NVML:
    def __init__(self, index: int = GPU_INDEX):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._ok(self.lib.nvmlInit_v2(), "nvmlInit_v2")
        self.h = ctypes.c_void_p()
        self._ok(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.h)), "GetHandleByIndex")
        self.index = index
        fn = getattr(self.lib, "nvmlDeviceGetCurrentClocksEventReasons", None)
        self._reasons_fn = fn or self.lib.nvmlDeviceGetCurrentClocksThrottleReasons

    @staticmethod
    def _ok(rc, what):
        if rc != 0:
            raise RuntimeError(f"NVML {what} failed rc={rc}")

    def _u(self, fn, *args, ctype=ctypes.c_uint):
        v = ctype()
        rc = fn(self.h, *args, ctypes.byref(v))
        return v.value if rc == 0 else None

    def _s(self, fn, n=96, with_handle=True):
        buf = ctypes.create_string_buffer(n)
        rc = fn(self.h, buf, n) if with_handle else fn(buf, n)
        return buf.value.decode() if rc == 0 else None

    def sample(self) -> dict:
        mem = _Mem()
        mem_ok = self.lib.nvmlDeviceGetMemoryInfo(self.h, ctypes.byref(mem)) == 0
        return {"t": time.time(),
                "e_mj": self._u(self.lib.nvmlDeviceGetTotalEnergyConsumption, ctype=ctypes.c_ulonglong),
                "p_mw": self._u(self.lib.nvmlDeviceGetPowerUsage),
                "temp_c": self._u(self.lib.nvmlDeviceGetTemperature, 0),
                "sm_mhz": self._u(self.lib.nvmlDeviceGetClockInfo, 1),
                "mem_mhz": self._u(self.lib.nvmlDeviceGetClockInfo, 2),
                "mem_used": mem.used if mem_ok else None,
                "reasons": self._u(self._reasons_fn, ctype=ctypes.c_ulonglong),
                "cpu_uj": rapl_uj()}

    def info(self) -> dict:
        return {"index": self.index, "name": self._s(self.lib.nvmlDeviceGetName),
                "uuid": self._s(self.lib.nvmlDeviceGetUUID),
                "driver": self._s(self.lib.nvmlSystemGetDriverVersion, with_handle=False),
                "power_limit_mw": self._u(self.lib.nvmlDeviceGetPowerManagementLimit)}


def rapl_uj():
    """Sum of CPU package energy counters (µJ) if readable (often root-only), else None."""
    tot, seen = 0, False
    for d in glob.glob("/sys/class/powercap/intel-rapl:[0-9]") + glob.glob("/sys/class/powercap/amd-rapl:[0-9]"):
        try:
            tot += int(open(os.path.join(d, "energy_uj")).read())
            seen = True
        except OSError:
            return None
    return tot if seen else None


def rapl_range_uj():
    try:
        return sum(int(open(os.path.join(d, "max_energy_range_uj")).read())
                   for d in glob.glob("/sys/class/powercap/intel-rapl:[0-9]") + glob.glob("/sys/class/powercap/amd-rapl:[0-9]"))
    except OSError:
        return None


def therm() -> dict:
    """Same keys the runner logs on the M4 (`tmax`), plus GPU clocks and throttle state."""
    try:
        s = NVML().sample()
    except Exception as e:  # noqa: BLE001
        return {"raw": f"nvml unavailable: {e}"}
    return {"tmax": s["temp_c"], "sm_mhz": s["sm_mhz"], "power_w": (s["p_mw"] or 0) / 1e3,
            "throttled": bool((s["reasons"] or 0) & THROTTLE_MASK), "reasons": s["reasons"]}


def gpu_info() -> dict:
    try:
        n = NVML()
        mem = _Mem()
        n.lib.nvmlDeviceGetMemoryInfo(n.h, ctypes.byref(mem))
        i = n.info()
        i["mem_total"] = mem.total
        return i
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def proc_gpu_mem(pid) -> int | None:
    """Device memory held by one process (bytes), from nvidia-smi."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                          f"--id={GPU_INDEX}"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p, m = [x.strip() for x in line.split(",")[:2]]
        if p == str(pid) and m.isdigit():
            return int(m) << 20
    return None


# ------------------------------------------------------------------------------------------------ trace
def run(out: str, cmd: str, idle_s: float = 20.0, interval: float = 0.1) -> int:
    n = NVML()
    with open(out, "w") as f:
        f.write(json.dumps({"phase": "meta", "gpu": gpu_info(), "rapl_range_uj": rapl_range_uj(), "cmd": cmd,
                            "idle_s": idle_s, "interval_s": interval}) + "\n")
        t_end = time.time() + idle_s
        while time.time() < t_end:
            f.write(json.dumps({"phase": "idle", **n.sample()}) + "\n")
            time.sleep(interval)
        f.flush()
        p = subprocess.Popen(cmd, shell=True)
        while p.poll() is None:
            f.write(json.dumps({"phase": "run", **n.sample()}) + "\n")
            time.sleep(interval)
        f.write(json.dumps({"phase": "run", **n.sample()}) + "\n")
        f.write(json.dumps({"phase": "end", "rc": p.returncode, "t": time.time()}) + "\n")
    return p.returncode


def load_trace(path: str) -> dict | None:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    meta = next((r for r in rows if r.get("phase") == "meta"), {})
    idle = [r for r in rows if r.get("phase") == "idle" and r.get("e_mj") is not None]
    ts = [r for r in rows if r.get("phase") in ("idle", "run") and r.get("e_mj") is not None]
    if len(ts) < 2:
        return None
    rng, off, prev = meta.get("rapl_range_uj"), 0, None  # unwrap the CPU counter once, here
    for r in ts:
        if r.get("cpu_uj") is not None:
            if prev is not None and r["cpu_uj"] < prev and rng:
                off += rng
            prev = r["cpu_uj"]
            r["cpu_uj"] += off
    idle_w = ((idle[-1]["e_mj"] - idle[0]["e_mj"]) / 1e3 / (idle[-1]["t"] - idle[0]["t"])) if len(idle) > 1 else None
    return {"ts": ts, "idle_w": idle_w, "meta": meta, "rapl_range_uj": meta.get("rapl_range_uj")}


def _at(ts, t, key):
    """Counter value at time t, linearly interpolated between samples (counters are cumulative)."""
    if t <= ts[0]["t"]:
        return ts[0][key]
    for a, b in zip(ts, ts[1:]):
        if a["t"] <= t <= b["t"]:
            va, vb = a[key], b[key]
            if va is None or vb is None:
                return None
            return va + (vb - va) * (t - a["t"]) / max(b["t"] - a["t"], 1e-9)
    return ts[-1][key]


def integrate(tr: dict, t0: float, t1: float, floor_w: float | None) -> dict:
    """Energy over [t0, t1]. Keys mirror tools/energy_calib/campaign_report.integrate where they mean the same thing
    (E_pstr = raw boundary energy, cE_pstr = above the idle floor); GPU-only here, CPU from RAPL when readable."""
    ts = tr["ts"]
    e_gpu = (_at(ts, t1, "e_mj") - _at(ts, t0, "e_mj")) / 1e3
    c0, c1 = _at(ts, t0, "cpu_uj"), _at(ts, t1, "cpu_uj")
    e_cpu = (c1 - c0) / 1e6 if c0 is not None and c1 is not None else None
    inside = [s for s in ts if t0 <= s["t"] <= t1] or [min(ts, key=lambda s: abs(s["t"] - (t0 + t1) / 2))]
    temps = [s["temp_c"] for s in inside if s.get("temp_c") is not None]
    return {"E_pstr": e_gpu, "cE_pstr": e_gpu - (floor_w or 0) * (t1 - t0), "dE_gpu": e_gpu, "dE_dram": None,
            "E_cpu_rapl": e_cpu, "tmax": max(temps) if temps else float("nan"),
            "therm_frac": sum(bool((s.get("reasons") or 0) & THROTTLE_MASK) for s in inside) / len(inside)}


def selftest():
    n = NVML()
    a = n.sample()
    time.sleep(1.0)
    b = n.sample()
    print(json.dumps({"gpu": gpu_info(), "energy_counter_ok": a["e_mj"] is not None and b["e_mj"] >= a["e_mj"],
                      "idle_w_from_counter": round((b["e_mj"] - a["e_mj"]) / 1e3 / (b["t"] - a["t"]), 2) if a["e_mj"] is not None else None,
                      "power_w_reading": (b["p_mw"] or 0) / 1e3, "temp_c": b["temp_c"], "rapl_cpu_readable": b["cpu_uj"] is not None},
                     indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif sys.argv[1:2] == ["run"]:
        a = sys.argv[2:]
        sep = a.index("--")
        opts = dict(zip(a[:sep:2], a[1:sep:2]))
        sys.exit(run(opts["--out"], " ".join(a[sep + 1:]), float(opts.get("--idle", 20)), float(opts.get("--interval", 0.1))))
    else:
        sys.exit(__doc__)
