from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import numpy as np

from .config import TRACE_HZ


class PyNVML:
    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.n = pynvml

    def handle(self, index):
        return self.n.nvmlDeviceGetHandleByIndex(index)

    def energy_mj(self, h) -> float:
        return float(self.n.nvmlDeviceGetTotalEnergyConsumption(h))

    def power_mw(self, h) -> float:
        return float(self.n.nvmlDeviceGetPowerUsage(h))

    def info(self, h) -> dict:
        n = self.n
        name = n.nvmlDeviceGetName(h)
        return {"name": name.decode() if isinstance(name, bytes) else name,
                "driver": (lambda d: d.decode() if isinstance(d, bytes) else d)(n.nvmlSystemGetDriverVersion()),
                "power_limit_w": n.nvmlDeviceGetPowerManagementLimit(h) / 1000,
                "processes": len(n.nvmlDeviceGetComputeRunningProcesses(h)),
                "pids": [int(x.pid) for x in n.nvmlDeviceGetComputeRunningProcesses(h)]}


class MockNVML:

    def __init__(self, idle_w=60.0, busy_w=300.0):
        self.idle_w, self.busy_w = idle_w, busy_w
        self._busy = False
        self._t0 = time.perf_counter()
        self._e = 0.0
        self._last = self._t0
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._busy

    @busy.setter
    def busy(self, value: bool):
        self._advance()
        self._busy = value

    def _advance(self):
        with self._lock:
            now = time.perf_counter()
            self._e += (self.busy_w if self._busy else self.idle_w) * (now - self._last) * 1000.0
            self._last = now

    def handle(self, index):
        return index

    def energy_mj(self, h) -> float:
        self._advance()
        return self._e

    def power_mw(self, h) -> float:
        self._advance()
        return (self.busy_w if self._busy else self.idle_w) * 1000.0

    def info(self, h) -> dict:
        return {"name": "mock", "driver": "mock", "power_limit_w": 400.0, "processes": 0, "pids": []}


class EnergyMeter:
    def __init__(self, gpu_index: int = 0, backend=None, hz: int = TRACE_HZ):
        self.b = backend or PyNVML()
        self.h = self.b.handle(gpu_index)
        self.hz = hz

    def info(self) -> dict:
        return self.b.info(self.h)

    @contextmanager
    def measure(self):
        trace, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                trace.append((time.perf_counter(), self.b.power_mw(self.h) / 1000.0))
                stop.wait(1.0 / self.hz)

        class Box:
            result: dict = {}

        box = Box()
        e0, t0 = self.b.energy_mj(self.h), time.perf_counter()
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        try:
            yield box
        finally:
            stop.set()
            th.join()
            e1, t1 = self.b.energy_mj(self.h), time.perf_counter()
            trace.append((t1, self.b.power_mw(self.h) / 1000.0))
            box.result = summarize(e0, e1, t0, t1, trace)


def integrate(trace) -> float:
    if len(trace) < 2:
        return 0.0
    t = np.array([x[0] for x in trace])
    p = np.array([x[1] for x in trace])
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(t)))


def summarize(e0, e1, t0, t1, trace) -> dict:
    p = np.array([x[1] for x in trace]) if trace else np.array([np.nan])
    return {"seconds": t1 - t0, "joules_counter": (e1 - e0) / 1000.0, "joules_trace": integrate(trace),
            "mean_w": float(np.nanmean(p)), "max_w": float(np.nanmax(p)), "samples": len(trace)}


def idle_power(meter: EnergyMeter, seconds: float) -> dict:
    with meter.measure() as m:
        time.sleep(seconds)
    r = m.result
    return {**r, "idle_w": r["joules_counter"] / r["seconds"]}
